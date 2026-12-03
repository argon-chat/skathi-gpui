use super::*;
use std::mem::ManuallyDrop;

pub(super) fn buffer_size(request: [u32; 2], held: [u32; 2]) -> [u32; 2] {
    if request[0] <= held[0] && request[1] <= held[1] {
        return held;
    }
    request.map(|side| side.next_multiple_of(128))
}

/// The transform a composition swap chain needs so that a `source` smaller
/// than its `buffer` is shown at one pixel per pixel rather than stretched
/// over the buffer's extent (see `Renderer::fit_source`).
pub(super) fn source_transform(source: [u32; 2], buffer: [u32; 2]) -> DXGI_MATRIX_3X2_F {
    DXGI_MATRIX_3X2_F {
        _11: source[0] as f32 / buffer[0].max(1) as f32,
        _22: source[1] as f32 / buffer[1].max(1) as f32,
        ..Default::default()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Scratch {
    Layer(usize),
    Snapshot,
    Underlaid,
    Blur(usize),
    Linear(usize),
    Hdr,
}

#[derive(Default)]
pub(super) struct ResizeHeaps {
    // Exact-sized texture views keep normalized shader coordinates and blur edge clamping
    // unchanged. Only the backing memory has spare capacity during the resize loop.
    slots: HashMap<Scratch, (ID3D12Heap, u64)>,
}

impl ResizeHeaps {
    pub(super) fn target(
        heaps: Option<&mut Self>,
        slot: Scratch,
        gpu: &Device,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Result<Arc<Target>> {
        if let Some(heaps) = heaps {
            if let Ok(target) = heaps.placed(slot, gpu, format, width, height) {
                return Ok(target);
            }
            heaps.slots.remove(&slot);
        }
        Target::new_in(gpu, format, width, height, 1)
    }

    fn placed(
        &mut self,
        slot: Scratch,
        gpu: &Device,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Result<Arc<Target>> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let info = unsafe { gpu.device.GetResourceAllocationInfo(0, &[desc]) };
        ensure!(
            info.SizeInBytes != u64::MAX && info.Alignment > 0,
            "invalid render target allocation"
        );
        let heap = match self.slots.get(&slot) {
            Some((heap, capacity)) if *capacity >= info.SizeInBytes => heap,
            _ => {
                let step = (info.SizeInBytes / 8).clamp(256 * 1024, 4 * 1024 * 1024);
                let capacity = info
                    .SizeInBytes
                    .checked_add(step)
                    .context("render target too large")?
                    .next_multiple_of(info.Alignment);
                let mut heap = None;
                unsafe {
                    gpu.device.CreateHeap(
                        &D3D12_HEAP_DESC {
                            SizeInBytes: capacity,
                            Properties: D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                CreationNodeMask: 1,
                                VisibleNodeMask: 1,
                                ..Default::default()
                            },
                            Alignment: info.Alignment,
                            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
                        },
                        &mut heap,
                    )?;
                }
                let heap = heap.context("D3D12 scratch heap unavailable")?;
                &self
                    .slots
                    .entry(slot)
                    .insert_entry((heap, capacity))
                    .into_mut()
                    .0
            }
        };
        let mut resource = None;
        unsafe {
            gpu.device.CreatePlacedResource(
                heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut resource,
            )?;
        }
        let mut target = Target::from_resource_in(
            gpu,
            resource.context("D3D12 placed target unavailable")?,
            format,
            width,
            height,
            1,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )?;
        target.heap = Some(heap.clone());
        target.state = Mutex::new(None);
        Ok(Arc::new(target))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[::core::prelude::v1::test]
    fn a_reserved_buffer_is_scaled_back_to_its_source() {
        let reserved = source_transform([1080, 718], [1536, 1024]);
        assert_eq!((reserved._11, reserved._22), (1080. / 1536., 718. / 1024.));
        assert_eq!(
            (reserved._12, reserved._21, reserved._31, reserved._32),
            (0., 0., 0., 0.)
        );
        let exact = source_transform([210, 143], [210, 143]);
        assert_eq!((exact._11, exact._22), (1., 1.));
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly"]
    fn a_failed_placement_releases_the_heap_and_falls_back_to_a_committed_target() -> Result<()> {
        let gpu = Device::new()?;
        let mut buffer_heap = None;
        let capacity = 1 << 20;
        unsafe {
            gpu.device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: capacity,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        CreationNodeMask: 1,
                        VisibleNodeMask: 1,
                        ..Default::default()
                    },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    ..Default::default()
                },
                &mut buffer_heap,
            )?;
        }
        let mut heaps = ResizeHeaps::default();
        let slot = Scratch::Snapshot;
        heaps
            .slots
            .insert(slot, (buffer_heap.context("buffer heap")?, capacity));
        let target = ResizeHeaps::target(Some(&mut heaps), slot, &gpu, FORMAT, 64, 64)?;
        assert!(target.heap.is_none());
        assert!(!heaps.slots.contains_key(&slot));
        Ok(())
    }
}

pub(super) fn activate(list: &ID3D12GraphicsCommandList, target: &Target) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: ManuallyDrop::new(None),
                pResourceAfter: ManuallyDrop::new(Some(target.resource.clone())),
            }),
        },
    };
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        ManuallyDrop::drop(&mut (*barrier.Anonymous.Aliasing).pResourceAfter);
        // A placed render target must be initialized before partial writes. Clear the
        // whole resource so shaders reading outside the current clip also start at zero.
        list.ClearRenderTargetView(target.rtv(), &[0.0; 4], None);
    }
}
