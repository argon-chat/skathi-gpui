mod live_resize;
use live_resize::{ResizeHeaps, Scratch};

use super::{
    DirectXDevices,
    atlas::{Atlas, AtlasTexture},
    device::{CommandStats, Device, KeepAlive, TextureLocation, transition},
    pipelines::{
        HISTORY_FORMAT, Pipelines, ROOT_BATCH, ROOT_CLIP_SEGMENTS, ROOT_EFFECT_TEXTURES,
        ROOT_GLOBALS, ROOT_INSTANCES, ROOT_PATH_CURVES, ROOT_PATH_PAINTS, ROOT_TEXT_BACKGROUNDS,
        ROOT_TEXTURES, TABLE_TEXTURES,
    },
};
use crate::directx_renderer::{FontInfo, hdr_light_limit, shader_resources::ShaderModule};
use anyhow::{Context, Result, ensure};
use gpui::*;
use std::{
    any::Any,
    collections::{HashMap, HashSet},
    mem::size_of_val,
    ptr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::{CloseHandle, HANDLE, HWND, RECT, WAIT_OBJECT_0},
        Graphics::{
            Direct3D::*,
            Direct3D12::*,
            DirectComposition::*,
            Dxgi::{Common::*, *},
        },
        System::Threading::WaitForSingleObject,
    },
    core::Interface,
};

const FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
/// vue-native: an HDR window's swap chain and the target its scene draws into.
const HDR_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const SWAP_CHAIN_FLAGS: DXGI_SWAP_CHAIN_FLAG = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
/// Presents that may queue ahead of the compositor. DXGI's default is three,
/// which lets input latency grow by two frames whenever the GPU falls behind.
const FRAME_LATENCY: u32 = 2;
/// A frame waits this long for queue room before presenting anyway.
const FRAME_LATENCY_TIMEOUT_MS: u32 = 100;
const BUFFERS: usize = 3;
const SHADER_READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);
const MAX_UPLOAD_BYTES: usize = 256 * 1024 * 1024;
const MAX_UPLOAD_POOL_BYTES: u64 = 256 * 1024 * 1024;
const MIN_UPLOAD_CAPACITY: u64 = 256 * 1024;
/// Drawn frames a slot's upload buffer may stay four times too large.
const UPLOAD_SHRINK_FRAMES: u32 = 240;
const MAX_LAYER_DEPTH: usize = 8;
const DESCRIPTORS_PER_PAGE: u32 = 256;
const MAX_CACHED_DESCRIPTOR_PAGES: usize = 16;
const _: () = assert!(std::mem::size_of::<GlobalParams>() == 48);
const _: () = assert!(std::mem::offset_of!(GlobalParams, is_bgr) == 32);
type Retained = Arc<Mutex<Vec<KeepAlive>>>;

/// One persistently mapped upload-heap buffer that a frame slot sub-allocates
/// linearly: one committed resource per slot instead of one per array, no
/// Map/Unmap per frame, and no reallocation when the scene's mix of primitive
/// kinds changes.
struct UploadBuffer {
    resource: ID3D12Resource,
    address: u64,
    mapped: *mut u8,
    capacity: u64,
}
// The mapping belongs to `resource`, which is only written by the renderer
// thread that owns the pool, and only after the slot's fence completed.
unsafe impl Send for UploadBuffer {}
impl UploadBuffer {
    fn new(gpu: &Device, capacity: u64) -> Result<Self> {
        let resource = gpu.create_buffer(
            capacity,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut mapped = ptr::null_mut();
        unsafe {
            resource.Map(
                0,
                Some(&D3D12_RANGE { Begin: 0, End: 0 }),
                Some(&mut mapped),
            )?;
        }
        ensure!(!mapped.is_null(), "D3D12 upload buffer mapped to null");
        Ok(Self {
            address: unsafe { resource.GetGPUVirtualAddress() },
            resource,
            mapped: mapped.cast(),
            capacity,
        })
    }
}

#[derive(Default)]
struct UploadPool {
    buffer: Option<UploadBuffer>,
    cursor: u64,
    /// Whether this frame's `Retained` already holds `buffer`.
    retained: bool,
    /// Consecutive frames that used under a quarter of `buffer`, and the most
    /// any of them used: the size a shrunk buffer is recreated at.
    sparse_frames: u32,
    sparse_peak: u64,
    capacity_hint: u64,
    // Descriptor writes share the frame slot's upload-buffer fence guard.
    descriptor_pages: Vec<ID3D12DescriptorHeap>,
}
impl UploadPool {
    fn begin(&mut self, completed: u64, reusable_after: u64) -> Result<()> {
        ensure!(
            completed >= reusable_after,
            "D3D12 uploads cannot be reused before fence {reusable_after} completes"
        );
        self.cursor = 0;
        self.retained = false;
        Ok(())
    }

    /// Copies `data` into the slot's buffer and returns its GPU address. An
    /// empty array gets 256 zero bytes, a valid binding for any root view.
    fn write(&mut self, gpu: &Device, retained: &Retained, data: &[u8]) -> Result<u64> {
        ensure!(
            data.len() <= MAX_UPLOAD_BYTES,
            "D3D12 scene upload exceeds {MAX_UPLOAD_BYTES} bytes"
        );
        // 256 bytes: constant-buffer placement, and more than any root view needs.
        let size = (data.len().max(1) as u64 + 255) & !255;
        let fits = self
            .buffer
            .as_ref()
            .is_some_and(|buffer| self.cursor + size <= buffer.capacity);
        if !fits {
            // Whatever this frame already wrote stays alive in `retained`
            // until its fence; later writes continue in a larger buffer.
            let capacity = (self.cursor + size)
                .max(self.buffer.as_ref().map_or(0, |buffer| buffer.capacity * 2))
                .max(self.capacity_hint)
                .max(MIN_UPLOAD_CAPACITY)
                .checked_next_power_of_two()
                .context("D3D12 upload capacity overflow")?;
            ensure!(
                capacity <= MAX_UPLOAD_POOL_BYTES,
                "D3D12 frame upload pool exceeds {MAX_UPLOAD_POOL_BYTES} committed bytes"
            );
            self.buffer = Some(UploadBuffer::new(gpu, capacity)?);
            self.cursor = 0;
            self.retained = false;
            self.sparse_frames = 0;
        }
        let buffer = self
            .buffer
            .as_ref()
            .context("D3D12 upload buffer missing")?;
        if !self.retained {
            retain(retained, buffer.resource.clone());
            self.retained = true;
        }
        let offset = self.cursor;
        unsafe {
            let destination = buffer.mapped.add(offset as usize);
            if data.is_empty() {
                ptr::write_bytes(destination, 0, 256);
            } else {
                ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len());
            }
        }
        self.cursor += size;
        Ok(buffer.address + offset)
    }

    /// Releases a buffer that stayed four times larger than its frames need
    /// for a while; the next frame recreates it at twice the recent peak.
    fn finish(&mut self) {
        let Some(buffer) = &self.buffer else { return };
        if buffer.capacity <= MIN_UPLOAD_CAPACITY || self.cursor * 4 >= buffer.capacity {
            self.sparse_frames = 0;
            self.sparse_peak = 0;
            return;
        }
        self.sparse_peak = self.sparse_peak.max(self.cursor);
        self.sparse_frames += 1;
        if self.sparse_frames >= UPLOAD_SHRINK_FRAMES {
            self.capacity_hint = (self.sparse_peak * 2).max(MIN_UPLOAD_CAPACITY);
            self.buffer = None;
            self.sparse_frames = 0;
            self.sparse_peak = 0;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RenderWork {
    descriptor_pages_created: u64,
    descriptor_pages_reused: u64,
}
impl RenderWork {
    fn add(&mut self, other: Self) {
        self.descriptor_pages_created += other.descriptor_pages_created;
        self.descriptor_pages_reused += other.descriptor_pages_reused;
    }
}

#[derive(Clone, Copy, Default)]
struct CpuStage {
    total: Duration,
    maximum: Duration,
}
impl CpuStage {
    fn add(&mut self, duration: Duration) {
        self.total = self.total.saturating_add(duration);
        self.maximum = self.maximum.max(duration);
    }
}

struct RendererTimings {
    started: Instant,
    frames: u64,
    fence_waits: u64,
    skipped_gpu_busy: u64,
    skipped_present_busy: u64,
    stages: [CpuStage; 9],
    last_render: [Duration; 5],
    work: RenderWork,
    commands: CommandStats,
}
impl RendererTimings {
    fn from_environment() -> Option<Self> {
        std::env::var_os("SK_DX12_TIMINGS")
            .filter(|value| value.to_str() == Some("1"))
            .map(|_| Self {
                started: Instant::now(),
                frames: 0,
                fence_waits: 0,
                skipped_gpu_busy: 0,
                skipped_present_busy: 0,
                stages: [CpuStage::default(); 9],
                last_render: [Duration::ZERO; 5],
                work: RenderWork::default(),
                commands: CommandStats::default(),
            })
    }

    fn frame(
        &mut self,
        fence: Duration,
        render: Duration,
        present: Duration,
        total: Duration,
        waited: bool,
        present_busy: bool,
    ) {
        self.frames += 1;
        self.fence_waits += u64::from(waited);
        self.skipped_present_busy += u64::from(present_busy);
        for (stage, duration) in self.stages.iter_mut().zip([
            fence,
            render,
            present,
            total,
            self.last_render[0],
            self.last_render[1],
            self.last_render[2],
            self.last_render[3],
            self.last_render[4],
        ]) {
            stage.add(duration);
        }
        self.emit_if_due();
    }

    fn emit_if_due(&mut self) {
        let elapsed = self.started.elapsed();
        if elapsed < Duration::from_secs(2) {
            return;
        }
        let names = [
            "fence",
            "render",
            "present",
            "draw",
            "prepare",
            "upload",
            "atlas",
            "record",
            "submit_other",
        ];
        let mut stages = String::new();
        for (name, stage) in names.into_iter().zip(self.stages) {
            use std::fmt::Write as _;
            // Writing to a String has no I/O failure; retain diagnostics if the
            // formatting contract ever changes to a fallible destination.
            if let Err(error) = write!(
                stages,
                " {name}_avg_ms={:.3} {name}_max_ms={:.3}",
                stage.total.as_secs_f64() * 1000. / self.frames.max(1) as f64,
                stage.maximum.as_secs_f64() * 1000.
            ) {
                log::error!("Formatting native D3D12 timings failed: {error}");
                return;
            }
        }
        log::info!(
            "[DX12 timings] frames={} window_ms={:.1} fps={:.1} fence_waits={} skipped_gpu_busy={} skipped_present_busy={}{}",
            self.frames,
            elapsed.as_secs_f64() * 1000.,
            self.frames as f64 / elapsed.as_secs_f64(),
            self.fence_waits,
            self.skipped_gpu_busy,
            self.skipped_present_busy,
            stages,
        );
        log::info!(
            "[DX12 work] descriptor_pages_created={} descriptor_pages_reused={} command_pairs_created_total={} command_pairs_reused_total={}",
            self.work.descriptor_pages_created,
            self.work.descriptor_pages_reused,
            self.commands.created,
            self.commands.reused,
        );
        self.work = RenderWork::default();
        self.started = Instant::now();
        self.frames = 0;
        self.fence_waits = 0;
        self.skipped_gpu_busy = 0;
        self.skipped_present_busy = 0;
        self.stages = [CpuStage::default(); 9];
    }
}

#[repr(C)]
struct GlobalParams {
    gamma_ratios: [f32; 4],
    viewport_size: [f32; 2],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    /// vue-native: nonzero for a half-float (HDR) frame; see `clamp_premultiplied`.
    extended_range: u32,
    padding: [u32; 2],
}

struct Target {
    resource: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    // The target stays in the submission's retained resources until its fence passes.
    heap: Option<ID3D12Heap>,
    // None until the new placed resource's aliasing barrier and clear have been recorded.
    state: Mutex<Option<D3D12_RESOURCE_STATES>>,
}
impl Target {
    fn from_resource_in(
        device: &Device,
        resource: ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        samples: u32,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<Self> {
        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            device
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })?
        };
        let descriptor = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: if samples == 1 {
                D3D12_RTV_DIMENSION_TEXTURE2D
            } else {
                D3D12_RTV_DIMENSION_TEXTURE2DMS
            },
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_RTV {
                    MipSlice: 0,
                    PlaneSlice: 0,
                },
            },
        };
        unsafe {
            device.device.CreateRenderTargetView(
                &resource,
                Some(&descriptor),
                rtv_heap.GetCPUDescriptorHandleForHeapStart(),
            );
        }
        Ok(Self {
            resource,
            rtv_heap,
            format,
            width,
            height,
            heap: None,
            state: Mutex::new(Some(state)),
        })
    }
    fn new_in(
        device: &Device,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Result<Arc<Self>> {
        let resource = device.create_texture_multisampled(
            width,
            height,
            format,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
            samples,
        )?;
        Self::from_resource_in(
            device,
            resource,
            format,
            width,
            height,
            samples,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .map(Arc::new)
    }
    fn rtv(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() }
    }
    fn to(
        self: &Arc<Self>,
        list: &ID3D12GraphicsCommandList,
        state: D3D12_RESOURCE_STATES,
        changes: &mut StateChanges,
    ) {
        let mut old = self.state.lock().unwrap_or_else(|error| error.into_inner());
        changes
            .original
            .entry(Arc::as_ptr(self) as usize)
            .or_insert_with(|| (self.clone(), *old));
        let before = old.unwrap_or_else(|| {
            live_resize::activate(list, self);
            D3D12_RESOURCE_STATE_RENDER_TARGET
        });
        transition(list, &self.resource, before, state);
        *old = Some(state);
    }
    fn sampled(&self) -> AtlasTexture {
        AtlasTexture {
            resource: self.resource.clone(),
            format: self.format,
            width: self.width,
            height: self.height,
        }
    }
}
struct StateChanges {
    original: HashMap<usize, (Arc<Target>, Option<D3D12_RESOURCE_STATES>)>,
    committed: bool,
}
impl StateChanges {
    fn new() -> Self {
        Self {
            original: HashMap::new(),
            committed: false,
        }
    }
    fn commit(&mut self) {
        self.committed = true;
    }
}
impl Drop for StateChanges {
    fn drop(&mut self) {
        if !self.committed {
            for (target, state) in self.original.values() {
                *target
                    .state
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) = *state;
            }
        }
    }
}
/// The window's composition tree:
///
/// ```text
/// root
/// ├─ underlay   (vue-native: empty; a host adds visuals drawn UNDER the app)
/// └─ visual     (the swap chain, premultiplied alpha)
/// ```
///
/// vue-native: `underlay` is where an `<iframe>`'s webview is composited
/// (crates/vn-webview). The app paints transparent over the iframe's box, so
/// the webview shows through there and everything the app paints later in
/// paint order — a menu, a tooltip — stays above it.
struct Composition {
    device: IDCompositionDevice,
    _target: IDCompositionTarget,
    _root: IDCompositionVisual,
    underlay: IDCompositionVisual,
    _visual: IDCompositionVisual,
}
impl Composition {
    fn new(hwnd: HWND, swap_chain: &IDXGISwapChain3) -> Result<Self> {
        let device: IDCompositionDevice =
            unsafe { DCompositionCreateDevice(None::<&IDXGIDevice>)? };
        let target = unsafe { device.CreateTargetForHwnd(hwnd, false)? };
        let root = unsafe { device.CreateVisual()? };
        let underlay = unsafe { device.CreateVisual()? };
        let visual = unsafe { device.CreateVisual()? };
        unsafe {
            visual.SetContent(swap_chain)?;
            root.AddVisual(&underlay, false, None::<&IDCompositionVisual>)?;
            root.AddVisual(&visual, true, &underlay)?;
            target.SetRoot(&root)?;
            device.Commit()?;
        }
        Ok(Self {
            device,
            _target: target,
            _root: root,
            underlay,
            _visual: visual,
        })
    }
}

/// The swap chain's frame-latency semaphore: signalled once per retired
/// present, so each present must consume exactly one wait.
struct FrameLatency(HANDLE);
impl FrameLatency {
    fn new(swap_chain: &IDXGISwapChain3) -> Result<Self> {
        unsafe {
            swap_chain.SetMaximumFrameLatency(FRAME_LATENCY)?;
            let handle = swap_chain.GetFrameLatencyWaitableObject();
            ensure!(
                !handle.is_invalid(),
                "D3D12 swap chain has no latency waitable"
            );
            Ok(Self(handle))
        }
    }
    fn wait(&self, timeout_ms: u32) -> bool {
        unsafe { WaitForSingleObject(self.0, timeout_ms) == WAIT_OBJECT_0 }
    }
}
impl Drop for FrameLatency {
    fn drop(&mut self) {
        if let Err(error) = unsafe { CloseHandle(self.0) } {
            log::error!("D3D12 frame latency handle close failed: {error}");
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        if self.swap_chain.is_some() {
            crate::present_feedback::forget(self.hwnd);
        }
    }
}

struct Renderer {
    hwnd: HWND,
    gpu: Arc<Device>,
    atlas: Arc<Atlas>,
    pipelines: Arc<parking_lot::Mutex<Pipelines>>,
    swap_chain: Option<IDXGISwapChain3>,
    latency: Option<FrameLatency>,
    /// A latency wait succeeded and no present has consumed it yet.
    latency_ready: bool,
    disable_direct_composition: bool,
    composition: Option<Composition>,
    back_buffers: Vec<Arc<Target>>,
    fences: [u64; BUFFERS],
    resize_heaps: Option<ResizeHeaps>,
    width: u32,
    height: u32,
    skip_draws: bool,
    present_no_wait: bool,
    layers: Vec<Arc<Target>>,
    snapshot: Option<Arc<Target>>,
    /// vue-native: the snapshot with the underlay sources under it, while the scene has some.
    underlaid: Option<Arc<Target>>,
    blur: Vec<Arc<Target>>,
    /// vue-native: half-float linear light for `BackdropEncoding::Linear`: the
    /// snapshot's copy, then its pyramid.
    linear: Vec<Arc<Target>>,
    idle_frames: ScratchIdle,
    timings: Option<RendererTimings>,
    uploads: [UploadPool; BUFFERS],
    uploads_failed: bool,
    /// vue-native: the `[SkHistory]` states.
    histories: VnEffectHistories<Arc<Target>>,
    /// The images of `--shading` effects, bound at t3..t6.
    effect_textures: EffectTextureCache<AtlasTexture>,
    /// vue-native: the snapshots captures keep (`Scene::vn_captures`), by id.
    /// They outlive a resize; a device loss drops them with the renderer.
    vn_snapshots: HashMap<u64, VnSnapshot>,
    /// vue-native: the swap chain's format, and the scene targets'.
    format: DXGI_FORMAT,
    /// vue-native: the HDR output drawn now, and the one `Window::set_hdr_output`
    /// asked for, applied at the next draw.
    hdr: Option<HdrOutput>,
    hdr_wanted: Option<HdrOutput>,
    /// vue-native: `Window::vn_set_live_headroom`, which the HDR output pass bounds the scene by.
    live_headroom: Option<f32>,
    /// vue-native: an HDR window's scene, before it is linearised into the swap chain.
    hdr_scene: Option<Arc<Target>>,
    vn_commit: VnCommit,
}

/// vue-native: a host's changes to the composition tree, committed with the
/// next present so they reach the screen in the frame that carries them.
#[derive(Default)]
struct VnCommit {
    after_present: bool,
    done: bool,
}

/// vue-native: a capture's pixels, kept across frames until no frame has
/// captured or painted it for a few renders.
struct VnSnapshot {
    target: Arc<Target>,
    idle: u32,
}

/// vue-native: one frame's effect quads as uploaded: the scene's own, then one
/// per `Scene::vn_effect_draws` entry, then the history steps. Empty when the
/// scene has no effect layer.
#[derive(Default)]
struct VnEffectFrame {
    quads: Vec<EffectQuad>,
    histories: Vec<Option<DrawHistory>>,
}

struct DrawHistory {
    read: Arc<Target>,
    /// The texture this frame's step writes and the step's quad.
    step: Option<(Arc<Target>, u32)>,
    fresh: bool,
}

impl Renderer {
    /// vue-native: the composition device and the container drawn under the
    /// app's surface, each as an owned COM pointer (the caller releases them).
    /// `None` without DirectComposition. A lost device rebuilds the tree, so
    /// the pair changes: a host compares the pointers and re-attaches.
    pub(crate) fn vn_composition_underlay(&self) -> Option<(usize, usize)> {
        let composition = self.composition.as_ref()?;
        Some((
            composition.device.clone().into_raw() as usize,
            composition.underlay.clone().into_raw() as usize,
        ))
    }

    pub(crate) fn vn_composition_commit(&mut self, after_present: bool) {
        if after_present {
            self.vn_commit.after_present = true;
        } else {
            self.vn_commit_now();
        }
    }

    fn vn_commit_now(&mut self) {
        self.vn_commit.after_present = false;
        let Some(composition) = &self.composition else {
            return;
        };
        match unsafe { composition.device.Commit() } {
            Ok(()) => self.vn_commit.done = true,
            Err(error) => log::error!("committing the composition device failed: {error}"),
        }
    }

    pub(crate) fn vn_take_committed(&mut self) -> bool {
        std::mem::take(&mut self.vn_commit.done)
    }

    pub(crate) fn new(
        hwnd: HWND,
        devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let gpu = devices.gpu.clone();
        let descriptor = DXGI_SWAP_CHAIN_DESC1 {
            Width: 1,
            Height: 1,
            Format: FORMAT,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS as u32,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
            AlphaMode: if disable_direct_composition {
                DXGI_ALPHA_MODE_IGNORE
            } else {
                DXGI_ALPHA_MODE_PREMULTIPLIED
            },
            Flags: SWAP_CHAIN_FLAGS.0 as u32,
        };
        let swap_chain: IDXGISwapChain3 = unsafe {
            if disable_direct_composition {
                gpu.dxgi_factory
                    .CreateSwapChainForHwnd(&gpu.queue, hwnd, &descriptor, None, None)?
                    .cast()?
            } else {
                gpu.dxgi_factory
                    .CreateSwapChainForComposition(&gpu.queue, &descriptor, None)?
                    .cast()?
            }
        };
        unsafe {
            gpu.dxgi_factory
                .MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)?;
        }
        let latency = FrameLatency::new(&swap_chain)?;
        let composition = if disable_direct_composition {
            None
        } else {
            Some(Composition::new(hwnd, &swap_chain)?)
        };
        let pipelines = devices.pipelines.clone();
        pipelines.lock().prewarm(FORMAT);
        let atlas = Arc::new(Atlas::new(gpu.clone()));
        let back_buffers = Self::buffers(&gpu, &swap_chain, 1, 1, FORMAT)?;
        Ok(Self {
            hwnd,
            gpu,
            atlas,
            pipelines,
            swap_chain: Some(swap_chain),
            latency: Some(latency),
            latency_ready: false,
            disable_direct_composition,
            composition,
            back_buffers,
            fences: [0; BUFFERS],
            resize_heaps: None,
            width: 1,
            height: 1,
            skip_draws: false,
            present_no_wait: false,
            layers: Vec::new(),
            snapshot: None,
            underlaid: None,
            blur: Vec::new(),
            linear: Vec::new(),
            idle_frames: ScratchIdle::default(),
            timings: RendererTimings::from_environment(),
            uploads: std::array::from_fn(|_| UploadPool::default()),
            uploads_failed: false,
            histories: VnEffectHistories::default(),
            effect_textures: EffectTextureCache::default(),
            vn_snapshots: HashMap::new(),
            format: FORMAT,
            hdr: None,
            hdr_wanted: None,
            live_headroom: None,
            hdr_scene: None,
            vn_commit: VnCommit::default(),
        })
    }
    fn buffers(
        gpu: &Device,
        swap_chain: &IDXGISwapChain3,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<Vec<Arc<Target>>> {
        (0..BUFFERS)
            .map(|index| {
                let resource: ID3D12Resource = unsafe { swap_chain.GetBuffer(index as u32)? };
                Target::from_resource_in(
                    gpu,
                    resource,
                    format,
                    width,
                    height,
                    1,
                    D3D12_RESOURCE_STATE_PRESENT,
                )
                .map(Arc::new)
            })
            .collect()
    }
    /// vue-native: `Window::set_hdr_output`; the swap chain changes at the next draw.
    pub(crate) fn set_hdr_output(&mut self, output: Option<HdrOutput>) -> bool {
        self.hdr_wanted = output;
        true
    }
    /// vue-native: `Window::vn_set_live_headroom`, applied at the next draw.
    pub(crate) fn vn_set_live_headroom(&mut self, headroom: Option<f32>) {
        self.live_headroom = headroom;
    }
    /// vue-native: puts the swap chain in the format and colour space
    /// `hdr_wanted` asks for. A failed switch to HDR stays standard.
    fn apply_hdr_output(&mut self) -> Result<()> {
        match (self.hdr_wanted, self.hdr) {
            (Some(wanted), Some(_)) => {
                self.hdr = Some(wanted);
                return Ok(());
            }
            (None, None) => return Ok(()),
            _ => {}
        }
        if let Err(error) = self.switch_swap_chain(self.hdr_wanted) {
            log::error!("switching the window's HDR output failed: {error:#}");
            self.hdr_wanted = None;
            self.switch_swap_chain(None)?;
        }
        Ok(())
    }
    fn switch_swap_chain(&mut self, output: Option<HdrOutput>) -> Result<()> {
        let (format, color_space) = match output {
            Some(_) => (HDR_FORMAT, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709),
            None => (FORMAT, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709),
        };
        if let Some(swap_chain) = self.swap_chain.clone() {
            self.gpu.wait_idle()?;
            self.back_buffers.clear();
            unsafe {
                swap_chain
                    .ResizeBuffers(
                        BUFFERS as u32,
                        self.width,
                        self.height,
                        format,
                        SWAP_CHAIN_FLAGS,
                    )
                    .context("Changing the D3D12 swap chain's format")?;
                swap_chain
                    .SetColorSpace1(color_space)
                    .context("Setting the D3D12 swap chain's colour space")?;
            }
            self.back_buffers =
                Self::buffers(&self.gpu, &swap_chain, self.width, self.height, format)?;
            self.fences = [0; BUFFERS];
        }
        self.format = format;
        self.hdr = output;
        // Every scratch target and snapshot had the old format.
        self.layers.clear();
        self.snapshot = None;
        self.underlaid = None;
        self.blur.clear();
        self.linear.clear();
        self.vn_snapshots.clear();
        self.hdr_scene = None;
        if output.is_some() {
            self.pipelines.lock().prewarm(HDR_FORMAT);
        }
        Ok(())
    }
    pub(crate) fn set_present_no_wait(&mut self, enabled: bool) {
        self.present_no_wait = enabled;
        if !enabled && self.resize_heaps.take().is_some() {
            self.clear_scratch();
        }
    }
    pub(crate) fn mark_drawable(&mut self) {
        self.skip_draws = false;
    }
    pub(crate) fn get_font_info() -> &'static FontInfo {
        crate::directx_renderer::DirectXRenderer::get_font_info()
    }
    pub(crate) fn handle_device_lost(&mut self, devices: &DirectXDevices) -> Result<()> {
        self.skip_draws = true;
        if unsafe { self.gpu.device.GetDeviceRemovedReason() }.is_ok() {
            self.gpu.wait_idle()?;
        }
        // An HWND can own only one flip-model swap chain. Release the old
        // visual and chain before creating its replacement, including retries.
        crate::present_feedback::forget(self.hwnd);
        self.composition.take();
        self.back_buffers.clear();
        self.latency.take();
        self.swap_chain.take();
        self.clear_scratch();
        self.resize_heaps = None;
        self.effect_textures.clear();
        let mut replacement = crate::try_to_recover_from_device_lost(|| {
            let mut replacement = Self::new(self.hwnd, devices, self.disable_direct_composition)?;
            replacement.resize(size(
                DevicePixels(self.width as i32),
                DevicePixels(self.height as i32),
            ))?;
            Ok(replacement)
        })?;
        self.atlas.handle_device_lost(devices.gpu.clone());
        replacement.atlas = self.atlas.clone();
        replacement.skip_draws = true;
        replacement.present_no_wait = self.present_no_wait;
        replacement.hdr_wanted = self.hdr_wanted;
        replacement.live_headroom = self.live_headroom;
        *self = replacement;
        Ok(())
    }
    pub(crate) fn resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        let width = new_size.width.0.max(1) as u32;
        let height = new_size.height.0.max(1) as u32;
        let held = self.back_buffers.first().map(|t| [t.width, t.height]);
        let requested = [width, height];
        if requested == [self.width, self.height]
            && (self.present_no_wait || held == Some(requested))
        {
            return Ok(());
        }
        let capacity = if self.present_no_wait {
            self.resize_heaps.get_or_insert_with(Default::default);
            live_resize::buffer_size(requested, held.unwrap_or(requested))
        } else {
            requested
        };
        let swap_chain = self
            .swap_chain
            .clone()
            .context("D3D12 swap chain unavailable during recovery")?;
        if capacity != requested {
            let reserved =
                held == Some(capacity) || self.resize_buffers(&swap_chain, capacity).is_ok();
            if !reserved
                || self
                    .set_source_size(&swap_chain, requested, capacity)
                    .is_err()
            {
                self.resize_buffers(&swap_chain, requested)?;
            }
        } else if held != Some(requested) {
            self.resize_buffers(&swap_chain, requested)?;
        } else if self
            .set_source_size(&swap_chain, requested, requested)
            .is_err()
        {
            self.resize_buffers(&swap_chain, requested)?;
        }
        self.width = width;
        self.height = height;
        self.clear_scratch();
        Ok(())
    }

    fn resize_buffers(&mut self, chain: &IDXGISwapChain3, [width, height]: [u32; 2]) -> Result<()> {
        self.gpu.wait_idle()?;
        self.back_buffers.clear();
        unsafe {
            chain.ResizeBuffers(BUFFERS as u32, width, height, self.format, SWAP_CHAIN_FLAGS)?;
        }
        // ResizeBuffers makes the whole buffer the source again; a scale set
        // for a smaller source during a live resize must go with it.
        self.fit_source(chain, [width, height], [width, height])?;
        self.back_buffers = Self::buffers(&self.gpu, chain, width, height, self.format)?;
        // The GPU is idle, so every slot's uploads are complete. Their buffers
        // do not depend on the window size; keep them so that live resize does
        // not recreate committed upload buffers on every step.
        self.fences = [0; BUFFERS];
        Ok(())
    }

    /// Shows the top-left `source` of `buffer`-sized back buffers at its own size.
    fn set_source_size(
        &self,
        chain: &IDXGISwapChain3,
        source: [u32; 2],
        buffer: [u32; 2],
    ) -> Result<()> {
        unsafe { chain.SetSourceSize(source[0], source[1]) }?;
        self.fit_source(chain, source, buffer)
    }

    /// A composition swap chain stretches its source rectangle over the whole
    /// back buffer before DirectComposition places it (`DXGI_SCALING_STRETCH`
    /// is the only scaling a composition chain takes), so a source smaller
    /// than the buffer would be shown magnified by buffer / source. The
    /// inverse scale keeps it at one pixel per pixel. An HWND chain stretches
    /// the source over the client area instead, which already matches it.
    fn fit_source(
        &self,
        chain: &IDXGISwapChain3,
        source: [u32; 2],
        buffer: [u32; 2],
    ) -> Result<()> {
        if self.composition.is_none() {
            return Ok(());
        }
        let matrix = live_resize::source_transform(source, buffer);
        unsafe { chain.SetMatrixTransform(&matrix) }?;
        Ok(())
    }

    fn clear_scratch(&mut self) {
        self.layers.clear();
        self.snapshot = None;
        self.underlaid = None;
        self.blur.clear();
        self.linear.clear();
        self.hdr_scene = None;
    }
    pub(crate) fn draw(
        &mut self,
        scene: &Scene,
        appearance: WindowBackgroundAppearance,
    ) -> Result<bool> {
        if self.skip_draws || self.uploads_failed {
            return Ok(false);
        }
        if !self.present_no_wait
            && self
                .back_buffers
                .first()
                .is_some_and(|target| (target.width, target.height) != (self.width, self.height))
        {
            self.resize(size(
                DevicePixels(self.width as i32),
                DevicePixels(self.height as i32),
            ))?;
        }
        self.apply_hdr_output()?;
        let _profile = crate::profiling::span(self.hwnd.0 as usize, "native", "D3D12 draw");
        let started = self.timings.as_ref().map(|_| Instant::now());
        if !self.latency_ready {
            if let Some(latency) = &self.latency {
                let _wait =
                    crate::profiling::span(self.hwnd.0 as usize, "wait", "D3D12 frame latency");
                let timeout = if self.present_no_wait {
                    0
                } else {
                    FRAME_LATENCY_TIMEOUT_MS
                };
                self.latency_ready = latency.wait(timeout);
                if !self.latency_ready && self.present_no_wait {
                    if let Some(timings) = self.timings.as_mut() {
                        timings.skipped_gpu_busy += 1;
                        timings.emit_if_due();
                    }
                    return Ok(false);
                }
                // On timeout (an occluded or stalled compositor) present anyway,
                // as before; the queue then holds one frame more until it drains.
            }
        }
        let index = unsafe {
            self.swap_chain
                .as_ref()
                .context("D3D12 swap chain missing")?
                .GetCurrentBackBufferIndex()
        } as usize;
        let fence = *self
            .fences
            .get(index)
            .context("D3D12 swap-chain index is out of range")?;
        let waited = self.gpu.completed_value() < fence;
        let fence_started = started.map(|_| Instant::now());
        if waited {
            if self.present_no_wait {
                if let Some(timings) = self.timings.as_mut() {
                    timings.skipped_gpu_busy += 1;
                    timings.emit_if_due();
                }
                return Ok(false);
            }
            let _wait =
                crate::profiling::span(self.hwnd.0 as usize, "wait", "D3D12 backbuffer fence");
            self.gpu.wait_for(fence)?;
        }
        let fence_time = fence_started
            .map(|started| started.elapsed())
            .unwrap_or_default();
        let target = self
            .back_buffers
            .get(index)
            .context("D3D12 back buffer missing")?
            .clone();
        let render_started = started.map(|_| Instant::now());
        let mut uploads = std::mem::take(
            self.uploads
                .get_mut(index)
                .context("D3D12 back buffer upload pool missing")?,
        );
        uploads.begin(self.gpu.completed_value(), fence)?;
        let rendered = self.render(scene, appearance, target, true, &mut uploads);
        uploads.finish();
        *self
            .uploads
            .get_mut(index)
            .context("D3D12 back buffer upload pool missing")? = uploads;
        let completed = match rendered {
            Ok(completed) => completed,
            Err(error) => {
                // Execute may have succeeded even if its completion Signal failed.
                // Never map that generation again using the preceding frame's fence.
                //
                // An error raised before Execute (an effect that does not
                // compile, layers nested too deep, a missing atlas page) left
                // nothing for the GPU to read: the slot's uploads are reusable
                // under its previous fence, and the next scene may well draw.
                if self.gpu.submission_failed() {
                    self.skip_draws = true;
                    self.uploads_failed = true;
                }
                return Err(error);
            }
        };
        let render_time = render_started
            .map(|started| started.elapsed())
            .unwrap_or_default();
        self.fences[index] = completed;
        let flags = if self.present_no_wait {
            DXGI_PRESENT_DO_NOT_WAIT
        } else {
            DXGI_PRESENT(0)
        };
        let present_started = started.map(|_| Instant::now());
        let result = {
            let _present = crate::profiling::span(self.hwnd.0 as usize, "wait", "D3D12 Present");
            unsafe {
                self.swap_chain
                    .as_ref()
                    .context("D3D12 swap chain missing")?
                    .Present(0, flags)
            }
        };
        let present_busy = self.present_no_wait && result == DXGI_ERROR_WAS_STILL_DRAWING;
        if !present_busy {
            self.latency_ready = false;
        }
        if let (Some(started), Some(present_started), Some(timings)) =
            (started, present_started, self.timings.as_mut())
        {
            timings.commands = self.gpu.command_stats();
            timings.frame(
                fence_time,
                render_time,
                present_started.elapsed(),
                started.elapsed(),
                waited,
                present_busy,
            );
        }
        if present_busy {
            return Ok(false);
        }
        result.ok().context("Presenting native D3D12 swap chain")?;
        if result.0 == 0 {
            scene.vn_submit_underlays();
        }
        if self.vn_commit.after_present {
            self.vn_commit_now();
        }
        if let Some(swap_chain) = &self.swap_chain {
            let (fence, _) = self.gpu.completion_point();
            crate::present_feedback::presented(self.hwnd, swap_chain, Some((&fence, completed)));
        }
        Ok(result.0 == 0)
    }
    fn render(
        &mut self,
        scene: &Scene,
        appearance: WindowBackgroundAppearance,
        target: Arc<Target>,
        present: bool,
        uploads: &mut UploadPool,
    ) -> Result<u64> {
        let shared = self.pipelines.clone();
        let mut pipelines = shared.lock();
        pipelines.warm_app_effects();
        let profile_target = self.hwnd.0 as usize;
        let prepare_profile =
            crate::profiling::span(profile_target, "native", "D3D12 prepare pipelines");
        let prepare_started = self.timings.as_ref().map(|_| Instant::now());
        // Scratch targets are window-sized; recreating one is a committed
        // allocation plus page zeroing. Keep them through short gaps (a
        // chevron scrolling out, a tooltip closing) and release them once
        // a run of drawn frames no longer needs them.
        let mut depth = layer_depth(scene, 0, 0)?;
        for capture in &scene.vn_captures {
            depth = depth.max(layer_depth(scene, capture.group as usize, 1)?);
        }
        trim_scratch(&mut self.layers, depth, &mut self.idle_frames.layers);
        self.vn_age_snapshots(scene);
        let needs_backdrop = Self::prepare_pipelines(scene, self.format, &mut pipelines)?;
        // An HDR window draws its scene into a half-float target of its own and
        // linearises that into the swap chain (`HDR_OUTPUT_HLSL`).
        let output = match self.hdr {
            Some(hdr) if present && target.format == HDR_FORMAT => {
                let pipeline = pipelines.hdr_output(HDR_FORMAT)?;
                let fits = self
                    .hdr_scene
                    .as_ref()
                    .is_some_and(|scene| scene.width == self.width && scene.height == self.height);
                if !fits {
                    self.hdr_scene = Some(ResizeHeaps::target(
                        self.resize_heaps.as_mut(),
                        Scratch::Hdr,
                        &self.gpu,
                        HDR_FORMAT,
                        self.width,
                        self.height,
                    )?);
                }
                let scene_target = self.hdr_scene.clone().context("HDR scene target missing")?;
                let light_limit = hdr_light_limit(self.live_headroom, hdr.content_headroom);
                Some((
                    target.clone(),
                    scene_target,
                    pipeline,
                    hdr.sdr_white,
                    light_limit,
                ))
            }
            _ => None,
        };
        let target = match &output {
            Some((_, scene_target, ..)) => scene_target.clone(),
            None => target,
        };
        let backdrop_levels = if needs_backdrop {
            scene
                .backdrop_blur_rects
                .iter()
                .map(BackdropBlurRect::effective_kernel_levels)
                .chain(
                    scene
                        .effect_quads
                        .iter()
                        .chain(scene.vn_effect_draws.iter().map(|draw| &draw.quad))
                        .map(EffectQuad::effective_kernel_levels),
                )
                .max()
                .unwrap_or(0) as usize
        } else {
            0
        };
        let effects = self.prepare_vn_effects(scene, &mut pipelines)?;
        // The snapshot counts as one more level below the pyramid.
        let mut held = usize::from(self.snapshot.is_some()) + self.blur.len();
        let needed = if needs_backdrop {
            backdrop_levels + 1
        } else {
            0
        };
        trim_scratch_count(&mut held, needed, &mut self.idle_frames.backdrop);
        if held == 0 {
            self.snapshot = None;
        }
        if held == 0 || scene.vn_underlays.is_empty() {
            self.underlaid = None;
        }
        self.blur.truncate(held.saturating_sub(1));
        let linear_levels = if needs_backdrop {
            scene
                .effect_quads
                .iter()
                .chain(scene.vn_effect_draws.iter().map(|draw| &draw.quad))
                .filter(|quad| quad.backdrop_encoding() == BackdropEncoding::Linear)
                .map(EffectQuad::effective_kernel_levels)
                .max()
                .unwrap_or(0) as usize
        } else {
            0
        };
        // The linear copy is held with the pyramid, and only for a blur.
        let needed = if linear_levels > 0 {
            linear_levels + 1
        } else {
            0
        };
        trim_scratch(&mut self.linear, needed, &mut self.idle_frames.linear);
        let prepare_time = prepare_started
            .map(|started| started.elapsed())
            .unwrap_or_default();
        drop(prepare_profile);
        let upload_profile = crate::profiling::span(profile_target, "native", "D3D12 upload scene");
        let upload_started = prepare_started.map(|_| Instant::now());
        let retained: Retained = Arc::new(Mutex::new(Vec::new()));
        let gpu = self.gpu.clone();
        let font = Self::get_font_info();
        let globals = upload(
            &gpu,
            &retained,
            uploads,
            &[GlobalParams {
                gamma_ratios: font.gamma_ratios,
                viewport_size: [self.width as f32, self.height as f32],
                grayscale_enhanced_contrast: font.grayscale_enhanced_contrast,
                subpixel_enhanced_contrast: font.subpixel_enhanced_contrast,
                is_bgr: font.is_bgr as u32,
                extended_range: u32::from(self.format == HDR_FORMAT),
                padding: [0; 2],
            }],
        )?;
        let effect_quads = if effects.quads.is_empty() {
            &scene.effect_quads
        } else {
            &effects.quads
        };
        let data = SceneBuffers::new(&gpu, &retained, uploads, scene, effect_quads)?;
        let upload_time = upload_started
            .map(|started| started.elapsed())
            .unwrap_or_default();
        drop(upload_profile);
        let atlas_profile =
            crate::profiling::span(profile_target, "native", "D3D12 snapshot atlas");
        let atlas_started = prepare_started.map(|_| Instant::now());
        let descriptors = Descriptors::new(gpu.clone(), retained.clone());
        self.effect_textures.begin_frame();
        let cache = &mut self.effect_textures;
        let effect_textures: Vec<[Option<AtlasTexture>; EFFECT_TEXTURE_SLOTS]> = scene
            .effect_texture_sets
            .iter()
            .map(|set| {
                std::array::from_fn(|slot| {
                    let texture = set[slot].as_ref()?;
                    cache
                        .get(texture, |width, height, texels| {
                            upload_effect_texture(&gpu, width, height, texels)
                        })
                        .cloned()
                })
            })
            .collect();
        // Atlas insertion takes the atlas lock before submitting uploads. Snapshot it
        // before submit takes the queue lock so rendering cannot reverse that order.
        let mut textures = HashMap::new();
        // Sprites arrive in runs that share a page; look up each run once.
        let mut previous = None;
        for texture_id in scene
            .monochrome_sprites
            .iter()
            .map(|sprite| sprite.tile.texture_id)
            .chain(
                scene
                    .subpixel_sprites
                    .iter()
                    .map(|sprite| sprite.tile.texture_id),
            )
            .chain(
                scene
                    .polychrome_sprites
                    .iter()
                    .map(|sprite| sprite.tile.texture_id),
            )
            .chain(
                scene
                    .vn_underlays
                    .iter()
                    .filter(|underlay| needs_backdrop && underlay.has_picture())
                    .map(|underlay| underlay.tile.texture_id),
            )
        {
            if previous.replace(texture_id) == Some(texture_id) {
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(entry) = textures.entry(texture_id) {
                let texture = self.atlas.get_texture(texture_id)?.with_context(|| {
                    format!("D3D12 scene references missing atlas texture {texture_id:?}")
                })?;
                entry.insert(texture);
            }
        }
        let atlas_time = atlas_started
            .map(|started| started.elapsed())
            .unwrap_or_default();
        drop(atlas_profile);
        let _submit_profile =
            crate::profiling::span(profile_target, "native", "D3D12 submit commands");
        let mut changes = StateChanges::new();
        let submit_started = prepare_started.map(|_| Instant::now());
        let mut record_time = Duration::ZERO;
        let mut work = RenderWork::default();
        let result = gpu.submit(vec![retained.clone() as KeepAlive], |list| {
            let _record_profile =
                crate::profiling::span(profile_target, "native", "D3D12 record commands");
            let record_started = submit_started.map(|_| Instant::now());
            let mut encoding = Encoding {
                gpu: &gpu,
                list,
                pipelines: &mut pipelines,
                textures: &textures,
                effect_textures: &effect_textures,
                changes: &mut changes,
                scene,
                data,
                globals,
                retained,
                descriptors,
                work: &mut work,
                uploads,
                target: target.clone(),
                root: target.clone(),
                format: self.format,
                width: self.width,
                height: self.height,
                layers: &mut self.layers,
                resize_heaps: self.resize_heaps.as_mut(),
                snapshot: &mut self.snapshot,
                underlaid: &mut self.underlaid,
                blur: &mut self.blur,
                linear: &mut self.linear,
                bound: BoundState::default(),
                clip: full_rect(self.width, self.height),
                reads_backdrop: needs_backdrop,
                effects: &effects,
                vn_snapshots: &mut self.vn_snapshots,
            };
            encoding.captures()?;
            encoding.bind_target(&target)?;
            let clear = if appearance == WindowBackgroundAppearance::Opaque {
                [1.0; 4]
            } else {
                [0.0; 4]
            };
            unsafe {
                let viewport = [full_rect(self.width, self.height)];
                let padded = (target.width, target.height) != (self.width, self.height);
                list.ClearRenderTargetView(target.rtv(), &clear, padded.then_some(&viewport));
            }
            encoding.group(0, 0)?;
            let target = match &output {
                Some((output, scene_target, pipeline, sdr_white, light_limit)) => {
                    encoding.hdr_output(
                        output,
                        scene_target,
                        pipeline,
                        *sdr_white,
                        *light_limit,
                    )?;
                    output
                }
                None => &target,
            };
            if present {
                target.to(list, D3D12_RESOURCE_STATE_PRESENT, encoding.changes);
            }
            record_time = record_started
                .map(|started| started.elapsed())
                .unwrap_or_default();
            Ok(())
        });
        let submit_time = submit_started
            .map(|started| started.elapsed())
            .unwrap_or_default();
        self.histories.finish_frame();
        if result.is_ok() {
            changes.commit();
            if let Some(timings) = self.timings.as_mut() {
                timings.work.add(work);
                timings.last_render = [
                    prepare_time,
                    upload_time,
                    atlas_time,
                    record_time,
                    submit_time.saturating_sub(record_time),
                ];
            }
        }
        result
    }
    fn prepare_pipelines(
        scene: &Scene,
        format: DXGI_FORMAT,
        pipelines: &mut Pipelines,
    ) -> Result<bool> {
        ensure!(
            scene.surfaces.is_empty(),
            "Native PaintSurface carries no Windows pixel source; use atlas GPU images"
        );
        // Compile before acquiring the submission mutex: an uncached shader
        // must not block concurrent atlas uploads behind the queue lock.
        for (needed, module, samples) in [
            (!scene.shadows.is_empty(), ShaderModule::Shadow, 1),
            (!scene.quads.is_empty(), ShaderModule::Quad, 1),
            (!scene.underlines.is_empty(), ShaderModule::Underline, 1),
            (
                !scene.monochrome_sprites.is_empty(),
                ShaderModule::MonochromeSprite,
                1,
            ),
            (
                !scene.subpixel_sprites.is_empty(),
                ShaderModule::SubpixelSprite,
                1,
            ),
            (
                !scene.polychrome_sprites.is_empty(),
                ShaderModule::PolychromeSprite,
                1,
            ),
            (!scene.paths.is_empty(), ShaderModule::PathTile, 1),
            (!scene.vn_layers.is_empty(), ShaderModule::VnLayer, 1),
            (!scene.vn_underlays.is_empty(), ShaderModule::VnUnderlay, 1),
            (
                !scene.backdrop_blur_rects.is_empty(),
                ShaderModule::BlurRect,
                1,
            ),
        ] {
            if needed {
                pipelines.pipeline(module, format, samples)?;
            }
        }
        if scene
            .vn_layers
            .iter()
            .any(|layer| layer.flags & vn_layer_flags::PLUS_LIGHTER != 0)
        {
            pipelines.vn_plus_lighter(format)?;
        }
        let mut needs_backdrop = !scene.backdrop_blur_rects.is_empty();
        let mut effects = HashSet::new();
        let layer_quads = scene.vn_effect_draws.iter().map(|draw| &draw.quad);
        for effect in scene.effect_quads.iter().chain(layer_quads) {
            if effects.insert(effect.effect_id)
                && let Some((_, backdrop)) = pipelines.effect(effect.effect_id, format, 1)?
            {
                needs_backdrop |= backdrop;
            }
        }
        if !scene.vn_effect_draws.is_empty() {
            pipelines.effect(effect_id::CONTENT, format, 1)?;
        }
        if needs_backdrop {
            pipelines.pipeline(ShaderModule::BlurDownsample, format, 1)?;
            pipelines.pipeline(ShaderModule::BlurUpsample, format, 1)?;
            let layer_quads = scene.vn_effect_draws.iter().map(|draw| &draw.quad);
            if scene
                .effect_quads
                .iter()
                .chain(layer_quads)
                .any(|quad| BackdropRequest::layer(quad).linear_blur())
            {
                for module in [
                    ShaderModule::BackdropLinear,
                    ShaderModule::BlurDownsample,
                    ShaderModule::BlurUpsample,
                ] {
                    pipelines.pipeline(module, HDR_FORMAT, 1)?;
                }
            }
        }
        Ok(needs_backdrop)
    }
    /// The frame's effect layer quads and history steps ([`VnEffectFrame`]),
    /// after [`Self::prepare_pipelines`].
    fn prepare_vn_effects(
        &mut self,
        scene: &Scene,
        pipelines: &mut Pipelines,
    ) -> Result<VnEffectFrame> {
        let mut frame = VnEffectFrame::default();
        if scene.vn_effect_draws.is_empty() {
            return Ok(frame);
        }
        let first_step = scene.effect_quads.len() + scene.vn_effect_draws.len();
        frame.quads.reserve(first_step);
        frame.quads.extend_from_slice(&scene.effect_quads);
        let mut steps = Vec::new();
        for draw in &scene.vn_effect_draws {
            let mut quad = draw.quad;
            let history = if quad.has_history() && pipelines.history(quad.effect_id)?.is_some() {
                let gpu = &self.gpu;
                self.histories.prepare(
                    draw.history,
                    quad.history_size(),
                    quad.time,
                    |width, height| {
                        Target::new_in(gpu, HISTORY_FORMAT, width, height, 1)
                            .inspect_err(|error| {
                                log::error!("Creating a D3D12 effect history failed: {error:#}")
                            })
                            .ok()
                    },
                )
            } else {
                None
            };
            if history.is_none() {
                quad.flags &= !EFFECT_FLAG_HISTORY;
            }
            frame.quads.push(quad);
            frame.histories.push(history.map(|history| DrawHistory {
                read: history.read,
                step: history.write.map(|write| {
                    steps.push(quad.history_pass());
                    (write, (first_step + steps.len() - 1) as u32)
                }),
                fresh: history.fresh,
            }));
        }
        frame.quads.extend(steps);
        Ok(frame)
    }
    /// vue-native: a snapshot no render captured or painted for a few renders
    /// is freed.
    fn vn_age_snapshots(&mut self, scene: &Scene) {
        const IDLE_RENDERS: u32 = 4;
        if self.vn_snapshots.is_empty() {
            return;
        }
        for layer in &scene.vn_layers {
            if let Some(snapshot) = layer
                .snapshot_id()
                .and_then(|id| self.vn_snapshots.get_mut(&id))
            {
                snapshot.idle = 0;
            }
        }
        for capture in &scene.vn_captures {
            if let Some(snapshot) = self.vn_snapshots.get_mut(&capture.info.id) {
                snapshot.idle = 0;
            }
        }
        for snapshot in self.vn_snapshots.values_mut() {
            snapshot.idle += 1;
        }
        self.vn_snapshots
            .retain(|_, snapshot| snapshot.idle <= IDLE_RENDERS);
    }
    pub(crate) fn render_to_image(
        &mut self,
        scene: &Scene,
        appearance: WindowBackgroundAppearance,
    ) -> Result<image::RgbaImage> {
        ensure!(
            !self.skip_draws && !self.uploads_failed,
            "D3D12 capture unavailable until its renderer device generation recovers"
        );
        let _profile =
            crate::profiling::span(self.hwnd.0 as usize, "native", "D3D12 frame capture");
        let target = Target::new_in(&self.gpu, self.format, self.width, self.height, 1)?;
        let mut uploads = UploadPool::default();
        uploads.begin(self.gpu.completed_value(), 0)?;
        self.render(scene, appearance, target.clone(), false, &mut uploads)?;
        uploads.finish();
        self.capture_target(target)
    }
    fn capture_target(&self, target: Arc<Target>) -> Result<image::RgbaImage> {
        let format = target.format;
        let pixels = self.read_target(target)?;
        if format == HDR_FORMAT {
            // An HDR scene target holds what an 8-bit one would, sRGB-encoded,
            // plus values above 1.0, which an 8-bit image clips.
            let pixels = pixels
                .chunks_exact(2)
                .map(|half| {
                    let value = half_to_f32(u16::from_le_bytes([half[0], half[1]]));
                    (value.clamp(0.0, 1.0) * 255.0).round() as u8
                })
                .collect();
            return image::RgbaImage::from_raw(self.width, self.height, pixels)
                .context("Invalid D3D12 capture dimensions");
        }
        let mut pixels = pixels;
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        image::RgbaImage::from_raw(self.width, self.height, pixels)
            .context("Invalid D3D12 capture dimensions")
    }
    /// The target's texels, rows packed.
    fn read_target(&self, target: Arc<Target>) -> Result<Vec<u8>> {
        let bytes_per_pixel: u64 = if target.format == HDR_FORMAT { 8 } else { 4 };
        let row_pitch = (u64::from(self.width) * bytes_per_pixel + 255) & !255;
        let length = row_pitch
            .checked_mul(u64::from(self.height))
            .context("D3D12 capture size overflow")?;
        let readback = self.gpu.create_buffer(
            length,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let resource = readback.clone();
        let mut changes = StateChanges::new();
        let fence = self.gpu.submit(
            vec![
                target.clone() as KeepAlive,
                Arc::new(readback.clone()) as KeepAlive,
            ],
            |list| {
                target.to(list, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut changes);
                let source = TextureLocation::subresource(&target.resource, 0);
                let destination = TextureLocation::placed(
                    &resource,
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: target.format,
                            Width: self.width,
                            Height: self.height,
                            Depth: 1,
                            RowPitch: row_pitch as u32,
                        },
                    },
                );
                let viewport = D3D12_BOX {
                    left: 0,
                    top: 0,
                    front: 0,
                    right: self.width,
                    bottom: self.height,
                    back: 1,
                };
                unsafe {
                    list.CopyTextureRegion(
                        destination.raw(),
                        0,
                        0,
                        0,
                        source.raw(),
                        Some(&viewport),
                    );
                }
                Ok(())
            },
        )?;
        changes.commit();
        self.gpu.wait_for(fence)?;
        let mut mapped = ptr::null_mut();
        unsafe {
            readback.Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: length as usize,
                }),
                Some(&mut mapped),
            )?;
        }
        let row_bytes = self.width as usize * bytes_per_pixel as usize;
        let mut pixels = vec![0u8; row_bytes * self.height as usize];
        for row in 0..self.height as usize {
            unsafe {
                ptr::copy_nonoverlapping(
                    (mapped as *const u8).add(row * row_pitch as usize),
                    pixels.as_mut_ptr().add(row * row_bytes),
                    row_bytes,
                );
            }
        }
        unsafe {
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        Ok(pixels)
    }
    pub(crate) fn gpu_specs(&self) -> Result<GpuSpecs> {
        let description = unsafe { self.gpu.adapter.GetDesc1()? };
        let driver = match description.VendorId {
            0x10de => "NVIDIA Corporation",
            0x1002 => "AMD Corporation",
            0x8086 => "Intel Corporation",
            _ => "Unknown Vendor",
        };
        let version = unsafe { self.gpu.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .ok()
            .map(|version| {
                format!(
                    "{}.{}.{}.{}",
                    (version >> 48) & 65535,
                    (version >> 32) & 65535,
                    (version >> 16) & 65535,
                    version & 65535
                )
            })
            .unwrap_or_else(|| "Unknown Driver".into());
        Ok(GpuSpecs {
            is_software_emulated: description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
            device_name: String::from_utf16_lossy(&description.Description)
                .trim_end_matches('\0')
                .into(),
            driver_name: driver.into(),
            driver_info: version,
        })
    }
}

/// Drawn frames a full-window scratch target may sit unused before release.
const SCRATCH_RELEASE_FRAMES: u32 = 90;

#[derive(Default)]
struct ScratchIdle {
    layers: u32,
    backdrop: u32,
    linear: u32,
}

fn trim_scratch<T>(scratch: &mut Vec<T>, needed: usize, idle: &mut u32) {
    let mut held = scratch.len();
    trim_scratch_count(&mut held, needed, idle);
    scratch.truncate(held);
}
/// Lowers `held` to `needed` once more is held than needed for
/// [`SCRATCH_RELEASE_FRAMES`] consecutive drawn frames.
fn trim_scratch_count(held: &mut usize, needed: usize, idle: &mut u32) {
    if needed >= *held {
        *idle = 0;
        return;
    }
    *idle += 1;
    if *idle >= SCRATCH_RELEASE_FRAMES {
        *held = needed;
        *idle = 0;
    }
}

fn full_rect(width: u32, height: u32) -> RECT {
    RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    }
}
fn intersect(a: RECT, b: RECT) -> RECT {
    RECT {
        left: a.left.max(b.left),
        top: a.top.max(b.top),
        right: a.right.min(b.right),
        bottom: a.bottom.min(b.bottom),
    }
}
fn is_empty(rect: &RECT) -> bool {
    rect.left >= rect.right || rect.top >= rect.bottom
}
/// Whole device pixels covering `bounds`, grown by `margin` on every side.
fn round_out(bounds: &Bounds<ScaledPixels>, margin: i32) -> RECT {
    let clamp = |value: f32| value.clamp(i32::MIN as f32 / 2., i32::MAX as f32 / 2.) as i32;
    RECT {
        left: clamp(bounds.origin.x.0.floor()).saturating_sub(margin),
        top: clamp(bounds.origin.y.0.floor()).saturating_sub(margin),
        right: clamp((bounds.origin.x.0 + bounds.size.width.0).ceil()).saturating_add(margin),
        bottom: clamp((bounds.origin.y.0 + bounds.size.height.0).ceil()).saturating_add(margin),
    }
}
/// `rect` in a pyramid level `2^level` times smaller, rounded out by a texel.
fn scale_down(rect: RECT, level: usize) -> RECT {
    let divisor = 1i32 << level;
    RECT {
        left: rect.left.div_euclid(divisor) - 1,
        top: rect.top.div_euclid(divisor) - 1,
        right: (rect.right + divisor - 1).div_euclid(divisor) + 1,
        bottom: (rect.bottom + divisor - 1).div_euclid(divisor) + 1,
    }
}
fn rect_of(bounds: Bounds<DevicePixels>) -> RECT {
    RECT {
        left: bounds.origin.x.0,
        top: bounds.origin.y.0,
        right: bounds.origin.x.0.saturating_add(bounds.size.width.0),
        bottom: bounds.origin.y.0.saturating_add(bounds.size.height.0),
    }
}

fn layer_depth(scene: &Scene, group: usize, depth: usize) -> Result<usize> {
    ensure!(
        depth <= MAX_LAYER_DEPTH,
        "D3D12 isolated layer nesting exceeds {MAX_LAYER_DEPTH}"
    );
    ensure!(
        group < scene.vn_group_count(),
        "D3D12 isolated layer group is out of range"
    );
    let mut required = depth;
    for batch in scene.vn_batches(group) {
        if let VnBatch::Layers(range) = batch {
            for index in range {
                let layer = scene
                    .vn_layers
                    .get(index)
                    .context("D3D12 layer index is out of range")?;
                // An effect layer that does not read its content draws no group.
                if layer.group == 0 || layer.snapshot_id().is_some() {
                    continue;
                }
                required = required.max(layer_depth(scene, layer.group as usize, depth + 1)?);
                if layer.fill_rule >> 1 != 0 {
                    required =
                        required.max(layer_depth(scene, layer.group as usize + 1, depth + 2)?);
                }
            }
        }
    }
    Ok(required)
}

fn retain<T: Any + Send + Sync>(retained: &Retained, value: T) {
    retained
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push(Arc::new(value));
}
/// A GPU virtual address inside a frame slot's upload buffer.
type GpuAddress = u64;

fn upload<T>(
    gpu: &Device,
    retained: &Retained,
    uploads: &mut UploadPool,
    data: &[T],
) -> Result<GpuAddress> {
    let bytes =
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };
    uploads.write(gpu, retained, bytes)
}
fn upload_or_dummy<T>(
    gpu: &Device,
    retained: &Retained,
    dummy: GpuAddress,
    uploads: &mut UploadPool,
    data: &[T],
) -> Result<GpuAddress> {
    if data.is_empty() {
        Ok(dummy)
    } else {
        upload(gpu, retained, uploads, data)
    }
}

struct SceneBuffers {
    dummy: GpuAddress,
    shadows: GpuAddress,
    quads: GpuAddress,
    blur_rects: GpuAddress,
    effects: GpuAddress,
    underlines: GpuAddress,
    mono: GpuAddress,
    subpixel: GpuAddress,
    poly: GpuAddress,
    layers: GpuAddress,
    clips: GpuAddress,
    text_backgrounds: GpuAddress,
    underlays: GpuAddress,
}
impl SceneBuffers {
    fn new(
        gpu: &Device,
        retained: &Retained,
        uploads: &mut UploadPool,
        scene: &Scene,
        effect_quads: &[EffectQuad],
    ) -> Result<Self> {
        let dummy = upload(gpu, retained, uploads, &[0u32; 64])?;
        Ok(Self {
            dummy,
            shadows: upload_or_dummy(gpu, retained, dummy, uploads, &scene.shadows)?,
            quads: upload_or_dummy(gpu, retained, dummy, uploads, &scene.quads)?,
            blur_rects: upload_or_dummy(gpu, retained, dummy, uploads, &scene.backdrop_blur_rects)?,
            effects: upload_or_dummy(gpu, retained, dummy, uploads, effect_quads)?,
            underlines: upload_or_dummy(gpu, retained, dummy, uploads, &scene.underlines)?,
            mono: upload_or_dummy(gpu, retained, dummy, uploads, &scene.monochrome_sprites)?,
            subpixel: upload_or_dummy(gpu, retained, dummy, uploads, &scene.subpixel_sprites)?,
            poly: upload_or_dummy(gpu, retained, dummy, uploads, &scene.polychrome_sprites)?,
            layers: upload_or_dummy(gpu, retained, dummy, uploads, &scene.vn_layers)?,
            clips: upload_or_dummy(gpu, retained, dummy, uploads, &scene.vn_clip_segments)?,
            text_backgrounds: upload_or_dummy(
                gpu,
                retained,
                dummy,
                uploads,
                &scene.vn_text_backgrounds,
            )?,
            underlays: upload_or_dummy(gpu, retained, dummy, uploads, &scene.vn_underlays)?,
        })
    }
}
/// The most views one descriptor table holds: [`TABLE_TEXTURES`] or an
/// effect's images.
const MAX_TABLE: usize = if TABLE_TEXTURES > EFFECT_TEXTURE_SLOTS {
    TABLE_TEXTURES
} else {
    EFFECT_TEXTURE_SLOTS
};
struct Descriptors {
    gpu: Arc<Device>,
    retained: Retained,
    heap: Option<ID3D12DescriptorHeap>,
    used: u32,
    next_page: usize,
    stride: u32,
    // Tables already written to the current page, keyed by the raw resource
    // pointers (0 for a null view). A view only names a resource; its pixels
    // are read when the GPU executes, so one table serves every batch that
    // samples the same textures. Cleared with the page that holds them.
    tables: HashMap<(usize, [usize; MAX_TABLE]), D3D12_GPU_DESCRIPTOR_HANDLE>,
}
impl Descriptors {
    fn new(gpu: Arc<Device>, retained: Retained) -> Self {
        Self {
            stride: gpu.srv_descriptor_stride,
            gpu,
            retained,
            heap: None,
            used: DESCRIPTORS_PER_PAGE,
            next_page: 0,
            tables: HashMap::new(),
        }
    }
    /// Returns the table for these textures (t0, t2, t7, t8) and whether the
    /// bound heap changed, which invalidates the descriptor table bound before it.
    fn textures(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        textures: [Option<&AtlasTexture>; TABLE_TEXTURES],
        uploads: &mut UploadPool,
        work: &mut RenderWork,
    ) -> Result<(D3D12_GPU_DESCRIPTOR_HANDLE, bool)> {
        self.table(list, &textures, uploads, work)
    }

    /// Like [`Self::textures`], for up to [`MAX_TABLE`] views.
    fn table(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        textures: &[Option<&AtlasTexture>],
        uploads: &mut UploadPool,
        work: &mut RenderWork,
    ) -> Result<(D3D12_GPU_DESCRIPTOR_HANDLE, bool)> {
        let mut resources = [0; MAX_TABLE];
        for (resource, texture) in resources.iter_mut().zip(textures) {
            *resource = texture.map_or(0, |texture| texture.resource.as_raw() as usize);
        }
        let key = (textures.len(), resources);
        if let Some(table) = self.tables.get(&key) {
            return Ok((*table, false));
        }
        let count = textures.len() as u32;
        let heap_changed = self.reserve(list, count, uploads, work)?;
        self.write_table(key, textures, heap_changed)
    }

    /// Starts a new page unless `count` more descriptors fit in this one, and
    /// says whether it did.
    fn reserve(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        count: u32,
        uploads: &mut UploadPool,
        work: &mut RenderWork,
    ) -> Result<bool> {
        let mut heap_changed = false;
        if self.used + count > DESCRIPTORS_PER_PAGE {
            let heap = if let Some(heap) = uploads.descriptor_pages.get(self.next_page) {
                work.descriptor_pages_reused += 1;
                heap.clone()
            } else {
                let heap: ID3D12DescriptorHeap = unsafe {
                    self.gpu
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: DESCRIPTORS_PER_PAGE,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })?
                };
                if self.next_page < MAX_CACHED_DESCRIPTOR_PAGES {
                    uploads.descriptor_pages.push(heap.clone());
                }
                work.descriptor_pages_created += 1;
                heap
            };
            self.next_page += 1;
            retain(&self.retained, heap.clone());
            unsafe { list.SetDescriptorHeaps(&[Some(heap.clone())]) };
            self.heap = Some(heap);
            self.used = 0;
            self.tables.clear();
            heap_changed = true;
        }
        Ok(heap_changed)
    }

    fn write_table(
        &mut self,
        key: (usize, [usize; MAX_TABLE]),
        textures: &[Option<&AtlasTexture>],
        heap_changed: bool,
    ) -> Result<(D3D12_GPU_DESCRIPTOR_HANDLE, bool)> {
        let heap = self
            .heap
            .as_ref()
            .context("D3D12 descriptor page missing")?;
        let stride = self.stride;
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
        for (offset, texture) in textures.iter().copied().enumerate() {
            let descriptor = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: texture.map_or(FORMAT, |texture| texture.format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            unsafe {
                self.gpu.device.CreateShaderResourceView(
                    texture.map(|texture| &texture.resource),
                    Some(&descriptor),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: cpu.ptr + ((self.used as usize + offset) * stride as usize),
                    },
                );
            }
            if let Some(texture) = texture {
                retain(&self.retained, texture.resource.clone());
            }
        }
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu.ptr + u64::from(self.used * stride),
        };
        self.used += textures.len() as u32;
        self.tables.insert(key, table);
        Ok((table, heap_changed))
    }
}

/// Command-list state already recorded, so batches only emit what changes.
/// The root signature and its frame-constant arguments are bound once per
/// command list; a heap switch invalidates only the descriptor table.
#[derive(Default)]
struct BoundState {
    root: bool,
    pipeline: usize,
    instances: u64,
    batch_start: Option<u32>,
    table: u64,
    effect_table: u64,
    topology: Option<D3D_PRIMITIVE_TOPOLOGY>,
    // Pipelines kept alive for this frame's fence; a cache entry outlives the
    // frame only while the renderer does.
    retained_pipelines: Vec<usize>,
}

struct Encoding<'a> {
    gpu: &'a Arc<Device>,
    list: &'a ID3D12GraphicsCommandList,
    pipelines: &'a mut Pipelines,
    textures: &'a HashMap<AtlasTextureId, AtlasTexture>,
    /// `Scene::effect_texture_sets`, uploaded.
    effect_textures: &'a [[Option<AtlasTexture>; EFFECT_TEXTURE_SLOTS]],
    changes: &'a mut StateChanges,
    scene: &'a Scene,
    data: SceneBuffers,
    globals: GpuAddress,
    retained: Retained,
    descriptors: Descriptors,
    work: &'a mut RenderWork,
    uploads: &'a mut UploadPool,
    target: Arc<Target>,
    /// The window's own target, the one backdrop snapshots composite underlays under.
    root: Arc<Target>,
    width: u32,
    height: u32,
    layers: &'a mut Vec<Arc<Target>>,
    resize_heaps: Option<&'a mut ResizeHeaps>,
    snapshot: &'a mut Option<Arc<Target>>,
    underlaid: &'a mut Option<Arc<Target>>,
    blur: &'a mut Vec<Arc<Target>>,
    linear: &'a mut Vec<Arc<Target>>,
    bound: BoundState,
    /// Device pixels of the current window-sized target that can still reach
    /// the screen: the whole window, narrowed by each enclosing layer.
    clip: RECT,
    reads_backdrop: bool,
    effects: &'a VnEffectFrame,
    vn_snapshots: &'a mut HashMap<u64, VnSnapshot>,
    /// The scene targets' format.
    format: DXGI_FORMAT,
}
impl Encoding<'_> {
    /// vue-native: linearises an HDR window's `scene` into `output`, its swap
    /// chain's buffer; `sdr_white` and `light_limit` reach the shader as the
    /// batch constants.
    fn hdr_output(
        &mut self,
        output: &Arc<Target>,
        scene: &Arc<Target>,
        pipeline: &ID3D12PipelineState,
        sdr_white: f32,
        light_limit: f32,
    ) -> Result<()> {
        scene.to(self.list, SHADER_READ, self.changes);
        retain(&self.retained, scene.clone());
        self.target = output.clone();
        self.clip = full_rect(self.width, self.height);
        self.bind_target(output)?;
        self.bind_root();
        let batch = [sdr_white.to_bits(), light_limit.to_bits(), 0, 0];
        unsafe {
            self.list
                .SetGraphicsRoot32BitConstants(ROOT_BATCH, 4, batch.as_ptr().cast(), 0);
        }
        // The draw below binds the batch constants only when `batch_start` differs from what is
        // bound; marking them bound as `sdr_white` (its batch start) keeps the four just set.
        self.bound.batch_start = Some(sdr_white.to_bits());
        let dummy = self.data.dummy;
        self.draw_pipeline_textures(
            pipeline,
            dummy,
            sdr_white.to_bits(),
            1,
            3,
            [Some(&scene.sampled()), None, None, None, None],
        )
    }
    /// Binds a window-sized target, scissored to the current clip.
    fn bind_target(&mut self, target: &Arc<Target>) -> Result<()> {
        let clip = self.clip;
        self.bind_viewport(target, clip, self.width, self.height)
    }
    fn bind_target_rect(&mut self, target: &Arc<Target>, rect: RECT) -> Result<()> {
        self.bind_viewport(target, rect, target.width, target.height)
    }
    fn bind_viewport(
        &mut self,
        target: &Arc<Target>,
        rect: RECT,
        width: u32,
        height: u32,
    ) -> Result<()> {
        target.to(self.list, D3D12_RESOURCE_STATE_RENDER_TARGET, self.changes);
        retain(&self.retained, target.clone());
        let rect = intersect(rect, full_rect(width, height));
        unsafe {
            self.list
                .OMSetRenderTargets(1, Some(&target.rtv()), false, None);
            self.list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            self.list.RSSetScissorRects(&[rect]);
        }
        Ok(())
    }
    fn bind_root(&mut self) {
        if self.bound.root {
            return;
        }
        retain(&self.retained, self.pipelines.root_signature.clone());
        unsafe {
            self.list
                .SetGraphicsRootSignature(&self.pipelines.root_signature);
            self.list
                .SetGraphicsRootConstantBufferView(ROOT_GLOBALS, self.globals);
            self.list
                .SetGraphicsRootShaderResourceView(ROOT_CLIP_SEGMENTS, self.data.clips);
            self.list.SetGraphicsRootShaderResourceView(
                ROOT_TEXT_BACKGROUNDS,
                self.data.text_backgrounds,
            );
        }
        self.bound.root = true;
    }
    fn draw(
        &mut self,
        module: ShaderModule,
        buffer: GpuAddress,
        start: u32,
        count: u32,
        vertices: u32,
        first: Option<&AtlasTexture>,
        second: Option<&AtlasTexture>,
        samples: u32,
    ) -> Result<()> {
        let pipeline = self.pipelines.pipeline(module, self.format, samples)?;
        self.draw_pipeline(&pipeline, buffer, start, count, vertices, first, second)
    }
    fn draw_pipeline(
        &mut self,
        pipeline: &ID3D12PipelineState,
        buffer: GpuAddress,
        start: u32,
        count: u32,
        vertices: u32,
        first: Option<&AtlasTexture>,
        second: Option<&AtlasTexture>,
    ) -> Result<()> {
        self.draw_pipeline_textures(
            pipeline,
            buffer,
            start,
            count,
            vertices,
            [first, second, None, None, None],
        )
    }
    fn draw_pipeline_textures(
        &mut self,
        pipeline: &ID3D12PipelineState,
        buffer: GpuAddress,
        start: u32,
        count: u32,
        vertices: u32,
        textures: [Option<&AtlasTexture>; TABLE_TEXTURES],
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let (table, heap_changed) =
            self.descriptors
                .textures(self.list, textures, self.uploads, self.work)?;
        if heap_changed {
            self.bound.table = 0;
            self.bound.effect_table = 0;
        }
        self.bind_root();
        let pipeline_key = pipeline.as_raw() as usize;
        if self.bound.pipeline != pipeline_key {
            if !self.bound.retained_pipelines.contains(&pipeline_key) {
                retain(&self.retained, pipeline.clone());
                self.bound.retained_pipelines.push(pipeline_key);
            }
            unsafe { self.list.SetPipelineState(pipeline) };
            self.bound.pipeline = pipeline_key;
        }
        if self.bound.batch_start != Some(start) {
            let batch = [start, 0, 0, 0];
            unsafe {
                self.list
                    .SetGraphicsRoot32BitConstants(ROOT_BATCH, 4, batch.as_ptr().cast(), 0);
            }
            self.bound.batch_start = Some(start);
        }
        let instances = buffer;
        if self.bound.instances != instances {
            unsafe {
                self.list
                    .SetGraphicsRootShaderResourceView(ROOT_INSTANCES, instances);
            }
            self.bound.instances = instances;
        }
        if self.bound.table != table.ptr {
            unsafe {
                self.list
                    .SetGraphicsRootDescriptorTable(ROOT_TEXTURES, table);
            }
            self.bound.table = table.ptr;
        }
        let topology = if vertices == 4 {
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP
        } else {
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        };
        if self.bound.topology != Some(topology) {
            unsafe { self.list.IASetPrimitiveTopology(topology) };
            self.bound.topology = Some(topology);
        }
        unsafe { self.list.DrawInstanced(vertices, count, 0, 0) };
        Ok(())
    }
    fn group(&mut self, group: usize, depth: usize) -> Result<()> {
        let scene = self.scene;
        for batch in scene.vn_batches(group) {
            match batch {
                VnBatch::Layers(range) => {
                    for index in range {
                        self.layer(index, depth)?;
                    }
                }
                VnBatch::Primitives(batch) => self.batch(batch)?,
            }
        }
        Ok(())
    }
    fn layer(&mut self, index: usize, depth: usize) -> Result<()> {
        let layer = *self
            .scene
            .vn_layers
            .get(index)
            .context("D3D12 layer index is out of range")?;
        if let Some(effect) = self.scene.vn_effect_layer(index) {
            return self.effect_layer(layer.group as usize, effect, depth);
        }
        if let Some(id) = layer.snapshot_id() {
            let Some(snapshot) = self.vn_snapshots.get(&id).map(|s| s.target.clone()) else {
                return Ok(());
            };
            snapshot.to(self.list, SHADER_READ, self.changes);
            retain(&self.retained, snapshot.clone());
            return self.composite(index, layer.flags, &snapshot.sampled(), None);
        }
        ensure!(
            depth < MAX_LAYER_DEPTH,
            "D3D12 isolated layer nesting exceeds {MAX_LAYER_DEPTH}"
        );
        // The composite covers only `layer.bounds`, inside the enclosing clip;
        // isolated pixels anywhere else can never reach the screen. A backdrop
        // read inside the group samples around its own bounds, so scenes with
        // one keep clearing and drawing the whole layer as before.
        let parent_clip = self.clip;
        let clip = if self.reads_backdrop {
            parent_clip
        } else {
            intersect(round_out(&layer.bounds, 0), parent_clip)
        };
        if is_empty(&clip) {
            return Ok(());
        }
        let target = self.draw_group_offscreen(layer.group as usize, depth, clip)?;
        let mask = if layer.fill_rule >> 1 != 0 {
            Some(
                self.draw_group_offscreen(layer.group as usize + 1, depth + 1, clip)?
                    .sampled(),
            )
        } else {
            None
        };
        self.composite(index, layer.flags, &target.sampled(), mask.as_ref())
    }
    /// Composites layer `index` from `source` over the current target,
    /// through `mask` (at t2) when it has one.
    fn composite(
        &mut self,
        index: usize,
        flags: u32,
        source: &AtlasTexture,
        mask: Option<&AtlasTexture>,
    ) -> Result<()> {
        let pipeline = if flags & vn_layer_flags::PLUS_LIGHTER != 0 {
            self.pipelines.vn_plus_lighter(self.format)?
        } else {
            self.pipelines
                .pipeline(ShaderModule::VnLayer, self.format, 1)?
        };
        let buffer = self.data.layers;
        self.draw_pipeline(&pipeline, buffer, index as u32, 1, 4, Some(source), mask)
    }
    /// Draws each capture's group into a cleared layer target and copies its
    /// ink into the capture's snapshot, before anything samples one.
    fn captures(&mut self) -> Result<()> {
        let scene = self.scene;
        for capture in &scene.vn_captures {
            let ink = capture.ink;
            let rect = intersect(round_out(&ink, 0), full_rect(self.width, self.height));
            let id = capture.info.id;
            if ink.is_empty() || is_empty(&rect) {
                self.vn_snapshots.remove(&id);
                continue;
            }
            let clip = if self.reads_backdrop {
                full_rect(self.width, self.height)
            } else {
                rect
            };
            let target = self.draw_group_offscreen(capture.group as usize, 0, clip)?;
            let (width, height) = (
                (rect.right - rect.left) as u32,
                (rect.bottom - rect.top) as u32,
            );
            let reuse = self
                .vn_snapshots
                .get(&id)
                .is_some_and(|s| s.target.width == width && s.target.height == height);
            if !reuse {
                let snapshot = Target::new_in(self.gpu, self.format, width, height, 1)?;
                self.vn_snapshots.insert(
                    id,
                    VnSnapshot {
                        target: snapshot,
                        idle: 0,
                    },
                );
            }
            let snapshot = self
                .vn_snapshots
                .get_mut(&id)
                .context("D3D12 snapshot missing")?;
            snapshot.idle = 0;
            let snapshot = snapshot.target.clone();
            target.to(self.list, D3D12_RESOURCE_STATE_COPY_SOURCE, self.changes);
            snapshot.to(self.list, D3D12_RESOURCE_STATE_COPY_DEST, self.changes);
            retain(&self.retained, snapshot.clone());
            let source = TextureLocation::subresource(&target.resource, 0);
            let destination = TextureLocation::subresource(&snapshot.resource, 0);
            let region = D3D12_BOX {
                left: rect.left as u32,
                top: rect.top as u32,
                front: 0,
                right: rect.right as u32,
                bottom: rect.bottom as u32,
                back: 1,
            };
            unsafe {
                self.list.CopyTextureRegion(
                    destination.raw(),
                    0,
                    0,
                    0,
                    source.raw(),
                    Some(&region),
                );
            }
            snapshot.to(self.list, SHADER_READ, self.changes);
        }
        Ok(())
    }
    /// Renders `group` (an element's subtree) into the window-sized target
    /// of `depth`, cleared to transparent within `clip` (window pixels) and
    /// drawn only there, and returns it ready to sample; what draws inside
    /// sees that target as its Backdrop Root. The current target is bound
    /// again afterwards.
    fn draw_group_offscreen(
        &mut self,
        group: usize,
        depth: usize,
        clip: RECT,
    ) -> Result<Arc<Target>> {
        ensure!(
            depth < MAX_LAYER_DEPTH,
            "D3D12 isolated layer nesting exceeds {MAX_LAYER_DEPTH}"
        );
        while self.layers.len() <= depth {
            self.layers.push(ResizeHeaps::target(
                self.resize_heaps.as_deref_mut(),
                Scratch::Layer(self.layers.len()),
                self.gpu,
                self.format,
                self.width,
                self.height,
            )?);
        }
        let target = self
            .layers
            .get(depth)
            .context("D3D12 isolated layer missing")?
            .clone();
        let parent = self.target.clone();
        let parent_clip = self.clip;
        self.target = target.clone();
        self.clip = clip;
        self.bind_target(&target)?;
        unsafe {
            self.list
                .ClearRenderTargetView(target.rtv(), &[0.0; 4], Some(&[clip]));
        }
        let drawn = self.group(group, depth + 1);
        self.clip = parent_clip;
        self.target = parent.clone();
        drawn?;
        self.bind_target(&parent)?;
        target.to(self.list, SHADER_READ, self.changes);
        Ok(target)
    }
    /// An effect layer: the group (when its effects read it) offscreen, each
    /// history's step, then each effect over the current target with the
    /// group at t7 and its history at t8.
    fn effect_layer(&mut self, group: usize, effect: VnEffectLayer, depth: usize) -> Result<()> {
        let effects = self.effects;
        let content = match group {
            0 => None,
            // An effect may sample its content anywhere in the window.
            group => Some(
                self.draw_group_offscreen(group, depth, self.clip)?
                    .sampled(),
            ),
        };
        let parent = self.target.clone();
        let buffer = self.data.effects;
        let base = self.scene.effect_quads.len();
        for draw in effect.draws() {
            let quad = *effects
                .quads
                .get(base + draw)
                .context("D3D12 effect layer quad is out of range")?;
            let images = quad
                .texture_set()
                .and_then(|set| self.effect_textures.get(set))
                .cloned()
                .unwrap_or_default();
            let history = effects.histories.get(draw).and_then(Option::as_ref);
            let history_texture = history.map(|history| history.read.sampled());
            if let Some(history) = history {
                if history.fresh {
                    history
                        .read
                        .to(self.list, D3D12_RESOURCE_STATE_RENDER_TARGET, self.changes);
                    retain(&self.retained, history.read.clone());
                    unsafe {
                        self.list
                            .ClearRenderTargetView(history.read.rtv(), &[0.0; 4], None);
                    }
                }
                history.read.to(self.list, SHADER_READ, self.changes);
                if let Some((write, step)) = &history.step
                    && let Some(pipeline) = self.pipelines.history(quad.effect_id)?
                {
                    self.bind_target_rect(write, full_rect(write.width, write.height))?;
                    self.bind_effect_textures(&images)?;
                    self.draw_pipeline_textures(
                        &pipeline,
                        buffer,
                        *step,
                        1,
                        4,
                        [None, None, content.as_ref(), history_texture.as_ref(), None],
                    )?;
                    write.to(self.list, SHADER_READ, self.changes);
                    self.bind_target(&parent)?;
                }
            }
            // An effect whose pipeline did not build leaves its share to the
            // content as it is.
            let found = match self.pipelines.effect(quad.effect_id, self.format, 1)? {
                Some(found) => Some(found),
                None if quad.needs_content() => {
                    self.pipelines.effect(effect_id::CONTENT, self.format, 1)?
                }
                None => None,
            };
            let Some((pipeline, backdrop)) = found else {
                continue;
            };
            let snapshot = if backdrop {
                Some(self.backdrop(BackdropRequest::layer(&quad))?)
            } else {
                None
            };
            self.bind_effect_textures(&images)?;
            self.draw_pipeline_textures(
                &pipeline,
                buffer,
                (base + draw) as u32,
                1,
                4,
                [
                    snapshot.as_ref().map(|s| &s.blurred),
                    snapshot.as_ref().map(|s| &s.raw),
                    content.as_ref(),
                    history_texture.as_ref(),
                    snapshot.as_ref().map(|s| &s.page),
                ],
            )?;
        }
        Ok(())
    }
    fn batch(&mut self, batch: PrimitiveBatch) -> Result<()> {
        match batch {
            PrimitiveBatch::Quads(range) => {
                let buffer = self.data.quads;
                self.draw(
                    ShaderModule::Quad,
                    buffer,
                    range.start as u32,
                    range.len() as u32,
                    4,
                    None,
                    None,
                    1,
                )
            }
            PrimitiveBatch::Shadows(range) => {
                let buffer = self.data.shadows;
                self.draw(
                    ShaderModule::Shadow,
                    buffer,
                    range.start as u32,
                    range.len() as u32,
                    4,
                    None,
                    None,
                    1,
                )
            }
            PrimitiveBatch::Underlines(range) => {
                let buffer = self.data.underlines;
                self.draw(
                    ShaderModule::Underline,
                    buffer,
                    range.start as u32,
                    range.len() as u32,
                    4,
                    None,
                    None,
                    1,
                )
            }
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                let texture = self
                    .textures
                    .get(&texture_id)
                    .context("D3D12 atlas snapshot is missing a scene texture")?
                    .clone();
                let buffer = self.data.mono;
                self.draw(
                    ShaderModule::MonochromeSprite,
                    buffer,
                    range.start as u32,
                    range.len() as u32,
                    4,
                    Some(&texture),
                    None,
                    1,
                )
            }
            PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                let texture = self
                    .textures
                    .get(&texture_id)
                    .context("D3D12 atlas snapshot is missing a scene texture")?
                    .clone();
                let buffer = self.data.subpixel;
                self.draw(
                    ShaderModule::SubpixelSprite,
                    buffer,
                    range.start as u32,
                    range.len() as u32,
                    4,
                    Some(&texture),
                    None,
                    1,
                )
            }
            PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                let texture = self
                    .textures
                    .get(&texture_id)
                    .context("D3D12 atlas snapshot is missing a scene texture")?
                    .clone();
                let buffer = self.data.poly;
                self.draw(
                    ShaderModule::PolychromeSprite,
                    buffer,
                    range.start as u32,
                    range.len() as u32,
                    4,
                    Some(&texture),
                    None,
                    1,
                )
            }
            PrimitiveBatch::Paths(range) => {
                let scene = self.scene;
                self.paths(&scene.paths[range])
            }
            PrimitiveBatch::BackdropBlurRects(range) => self.backdrops(range.start, range.end),
            PrimitiveBatch::EffectQuads { effect_id, range } => {
                self.effects(effect_id, range.start, range.end)
            }
            PrimitiveBatch::NativeViews(_) => Ok(()),
            PrimitiveBatch::Surfaces(range) => {
                ensure!(
                    range.is_empty(),
                    "Native PaintSurface carries no Windows pixel source; use atlas GPU images"
                );
                Ok(())
            }
        }
    }
    fn paths(&mut self, paths: &[PaintedPath]) -> Result<()> {
        let mut paints = Vec::with_capacity(paths.len());
        let mut curves = Vec::new();
        let mut tiles = Vec::new();
        for path in paths {
            path.append_to(&mut paints, &mut curves, &mut tiles);
        }
        if tiles.is_empty() {
            return Ok(());
        }
        let dummy = self.data.dummy;
        let curves = upload_or_dummy(self.gpu, &self.retained, dummy, self.uploads, &curves)?;
        let paints = upload(self.gpu, &self.retained, self.uploads, &paints)?;
        let buffer = upload(self.gpu, &self.retained, self.uploads, &tiles)?;
        self.bind_root();
        unsafe {
            self.list
                .SetGraphicsRootShaderResourceView(ROOT_PATH_CURVES, curves);
            self.list
                .SetGraphicsRootShaderResourceView(ROOT_PATH_PAINTS, paints);
        }
        self.draw(
            ShaderModule::PathTile,
            buffer,
            0,
            tiles.len() as u32,
            4,
            None,
            None,
            1,
        )
    }
    /// The linear copy at full size, then `levels` half-float pyramid levels.
    fn ensure_linear(&mut self, levels: usize) -> Result<()> {
        while self.linear.len() <= levels {
            let divisor = 2u32.saturating_pow(self.linear.len() as u32);
            self.linear.push(ResizeHeaps::target(
                self.resize_heaps.as_deref_mut(),
                Scratch::Linear(self.linear.len()),
                self.gpu,
                HDR_FORMAT,
                (self.width / divisor).max(1),
                (self.height / divisor).max(1),
            )?);
        }
        Ok(())
    }
    fn ensure_blur(&mut self, levels: usize) -> Result<()> {
        if self.snapshot.is_none() {
            *self.snapshot = Some(ResizeHeaps::target(
                self.resize_heaps.as_deref_mut(),
                Scratch::Snapshot,
                self.gpu,
                self.format,
                self.width,
                self.height,
            )?);
        }
        while self.blur.len() < levels {
            let divisor = 2u32.saturating_pow((self.blur.len() + 1) as u32);
            self.blur.push(ResizeHeaps::target(
                self.resize_heaps.as_deref_mut(),
                Scratch::Blur(self.blur.len()),
                self.gpu,
                self.format,
                (self.width / divisor).max(1),
                (self.height / divisor).max(1),
            )?);
        }
        Ok(())
    }
    /// Snapshots the current target and blurs it as `request` asks, within the
    /// pixels that can still reach the screen. On the window's own target the
    /// underlay sources go under a second copy, which the pyramid is built from.
    fn backdrop(&mut self, request: BackdropRequest) -> Result<Backdrop> {
        let request = request.on_root(Arc::ptr_eq(&self.target, &self.root));
        let underlays = request.underlays(self.scene);
        let region = request
            .region()
            .map(|region| intersect(rect_of(region), self.clip));
        #[cfg(test)]
        let region = region.filter(|_| !tests::FULL_WINDOW_BACKDROP.with(|full| full.get()));
        let levels = request
            .kernel_levels
            .min(MAX_BACKDROP_BLUR_KERNEL_LEVELS as usize);
        self.ensure_blur(if request.linear_blur() { 0 } else { levels })?;
        let snapshot = self
            .snapshot
            .as_ref()
            .context("D3D12 backdrop snapshot missing")?
            .clone();
        let full = full_rect(self.width, self.height);
        let region = region.map_or(full, |region| intersect(region, full));
        #[cfg(test)]
        tests::SNAPSHOT_REGIONS.with_borrow_mut(|regions| regions.push(region));
        self.target
            .to(self.list, D3D12_RESOURCE_STATE_COPY_SOURCE, self.changes);
        snapshot.to(self.list, D3D12_RESOURCE_STATE_COPY_DEST, self.changes);
        retain(&self.retained, snapshot.clone());
        if region == full
            && (self.target.width, self.target.height) == (snapshot.width, snapshot.height)
        {
            unsafe {
                self.list
                    .CopyResource(&snapshot.resource, &self.target.resource);
            }
        } else {
            let source = TextureLocation::subresource(&self.target.resource, 0);
            let destination = TextureLocation::subresource(&snapshot.resource, 0);
            let region_box = D3D12_BOX {
                left: region.left as u32,
                top: region.top as u32,
                front: 0,
                right: region.right as u32,
                bottom: region.bottom as u32,
                back: 1,
            };
            unsafe {
                self.list.CopyTextureRegion(
                    destination.raw(),
                    region.left as u32,
                    region.top as u32,
                    0,
                    source.raw(),
                    Some(&region_box),
                );
            }
        }
        let page = snapshot.sampled();
        let raw = if underlays.is_empty() {
            snapshot.to(self.list, SHADER_READ, self.changes);
            page.clone()
        } else {
            self.underlay(&snapshot, region, &underlays)?
        };
        let target = self.target.clone();
        self.bind_target(&target)?;
        let (mut source, chain, format) = if request.linear_blur() {
            self.ensure_linear(levels)?;
            let copy = self
                .linear
                .first()
                .context("D3D12 linear backdrop copy missing")?
                .clone();
            self.blur_pass(
                ShaderModule::BackdropLinear,
                HDR_FORMAT,
                &raw,
                &copy,
                region,
            )?;
            (copy.sampled(), self.linear[1..].to_vec(), HDR_FORMAT)
        } else {
            (raw.clone(), self.blur.clone(), self.format)
        };
        let levels = levels.min(chain.len());
        if levels == 0 {
            return Ok(Backdrop {
                blurred: source,
                raw,
                page,
            });
        }
        for level in 0..levels {
            let target = chain
                .get(level)
                .context("D3D12 blur pyramid level missing")?
                .clone();
            let rect = scale_down(region, level + 1);
            self.blur_pass(ShaderModule::BlurDownsample, format, &source, &target, rect)?;
            source = target.sampled();
        }
        for level in (1..levels).rev() {
            let target = chain
                .get(level - 1)
                .context("D3D12 blur pyramid target missing")?
                .clone();
            let rect = scale_down(region, level);
            self.blur_pass(ShaderModule::BlurUpsample, format, &source, &target, rect)?;
            source = target.sampled();
        }
        let target = self.target.clone();
        self.bind_target(&target)?;
        Ok(Backdrop {
            blurred: source,
            raw,
            page,
        })
    }
    /// Copies the page-only `snapshot`'s `region` into the underlaid copy and
    /// draws `underlays` (topmost first) under it.
    fn underlay(
        &mut self,
        snapshot: &Arc<Target>,
        region: RECT,
        underlays: &[&VnUnderlay],
    ) -> Result<AtlasTexture> {
        if self.underlaid.is_none() {
            *self.underlaid = Some(ResizeHeaps::target(
                self.resize_heaps.as_deref_mut(),
                Scratch::Underlaid,
                self.gpu,
                self.format,
                self.width,
                self.height,
            )?);
        }
        let underlaid = self
            .underlaid
            .as_ref()
            .context("D3D12 underlaid snapshot missing")?
            .clone();
        #[cfg(test)]
        tests::UNDERLAY_REGIONS.with_borrow_mut(|regions| regions.push(region));
        snapshot.to(self.list, D3D12_RESOURCE_STATE_COPY_SOURCE, self.changes);
        underlaid.to(self.list, D3D12_RESOURCE_STATE_COPY_DEST, self.changes);
        retain(&self.retained, underlaid.clone());
        let source = TextureLocation::subresource(&snapshot.resource, 0);
        let destination = TextureLocation::subresource(&underlaid.resource, 0);
        let region_box = D3D12_BOX {
            left: region.left as u32,
            top: region.top as u32,
            front: 0,
            right: region.right as u32,
            bottom: region.bottom as u32,
            back: 1,
        };
        unsafe {
            self.list.CopyTextureRegion(
                destination.raw(),
                region.left as u32,
                region.top as u32,
                0,
                source.raw(),
                Some(&region_box),
            );
        }
        snapshot.to(self.list, SHADER_READ, self.changes);
        self.bind_target_rect(&underlaid, region)?;
        let buffer = self.data.underlays;
        for underlay in underlays {
            let texture = self
                .textures
                .get(&underlay.tile.texture_id)
                .context("D3D12 atlas snapshot is missing an underlay's texture")?
                .clone();
            self.draw(
                ShaderModule::VnUnderlay,
                buffer,
                underlay.order,
                1,
                4,
                Some(&texture),
                None,
                1,
            )?;
            self.scene.vn_drew_underlay(underlay);
        }
        underlaid.to(self.list, SHADER_READ, self.changes);
        Ok(underlaid.sampled())
    }
    fn blur_pass(
        &mut self,
        module: ShaderModule,
        format: DXGI_FORMAT,
        source: &AtlasTexture,
        target: &Arc<Target>,
        rect: RECT,
    ) -> Result<()> {
        self.bind_target_rect(target, rect)?;
        let buffer = self.data.dummy;
        let pipeline = self.pipelines.pipeline(module, format, 1)?;
        self.draw_pipeline(&pipeline, buffer, 0, 1, 4, Some(source), None)?;
        target.to(self.list, SHADER_READ, self.changes);
        Ok(())
    }
    fn backdrops(&mut self, start: usize, end: usize) -> Result<()> {
        let mut first = start;
        while first < end {
            let levels = self.scene.backdrop_blur_rects[first].effective_kernel_levels() as usize;
            let mut next = first + 1;
            while next < end {
                let candidate = &self.scene.backdrop_blur_rects[next];
                if candidate.effective_kernel_levels() as usize != levels
                    || self.scene.backdrop_blur_rects[first..next]
                        .iter()
                        .any(|previous| previous.bounds.intersects(&candidate.bounds))
                {
                    break;
                }
                next += 1;
            }
            let request = BackdropRequest::blur_rects(&self.scene.backdrop_blur_rects[first..next]);
            let union = request.samples.context("empty D3D12 backdrop group")?;
            if is_empty(&intersect(round_out(&union, 0), self.clip)) {
                first = next;
                continue;
            }
            let snapshot = self.backdrop(request)?;
            let buffer = self.data.blur_rects;
            let pipeline = self
                .pipelines
                .pipeline(ShaderModule::BlurRect, self.format, 1)?;
            self.draw_pipeline_textures(
                &pipeline,
                buffer,
                first as u32,
                (next - first) as u32,
                4,
                snapshot.textures(),
            )?;
            first = next;
        }
        Ok(())
    }
    fn effects(&mut self, effect: u32, start: usize, end: usize) -> Result<()> {
        let Some((pipeline, needs_backdrop)) = self.pipelines.effect(effect, self.format, 1)?
        else {
            return Ok(());
        };
        let buffer = self.data.effects;
        let textures = self.scene.effect_quads[start]
            .texture_set()
            .and_then(|set| self.effect_textures.get(set))
            .cloned()
            .unwrap_or_default();
        if !needs_backdrop {
            self.bind_effect_textures(&textures)?;
            return self.draw_pipeline(
                &pipeline,
                buffer,
                start as u32,
                (end - start) as u32,
                4,
                None,
                None,
            );
        }
        let mut first = start;
        while first < end {
            let levels = self.scene.effect_quads[first].effective_kernel_levels() as usize;
            let mut next = first + 1;
            while next < end {
                let candidate = &self.scene.effect_quads[next];
                if candidate.effective_kernel_levels() as usize != levels
                    || self.scene.effect_quads[first..next]
                        .iter()
                        .any(|previous| previous.bounds.intersects(&candidate.bounds))
                {
                    break;
                }
                next += 1;
            }
            let request = BackdropRequest::effects(&self.scene.effect_quads[first..next]);
            let snapshot = self.backdrop(request)?;
            self.bind_effect_textures(&textures)?;
            self.draw_pipeline_textures(
                &pipeline,
                buffer,
                first as u32,
                (next - first) as u32,
                4,
                snapshot.textures(),
            )?;
            first = next;
        }
        Ok(())
    }

    /// Binds t3..t6 for the effect draw that follows. Every effect draw binds
    /// a table, of null views when its quads sample no image, and room is
    /// kept for the draw's own table so that a new page cannot orphan this one.
    fn bind_effect_textures(
        &mut self,
        textures: &[Option<AtlasTexture>; EFFECT_TEXTURE_SLOTS],
    ) -> Result<()> {
        let room = (TABLE_TEXTURES + EFFECT_TEXTURE_SLOTS) as u32;
        if self
            .descriptors
            .reserve(self.list, room, self.uploads, self.work)?
        {
            self.bound.table = 0;
            self.bound.effect_table = 0;
        }
        let views: [Option<&AtlasTexture>; EFFECT_TEXTURE_SLOTS] =
            std::array::from_fn(|slot| textures[slot].as_ref());
        let (table, _) = self
            .descriptors
            .table(self.list, &views, self.uploads, self.work)?;
        self.bind_root();
        if self.bound.effect_table != table.ptr {
            unsafe {
                self.list
                    .SetGraphicsRootDescriptorTable(ROOT_EFFECT_TEXTURES, table);
            }
            self.bound.effect_table = table.ptr;
        }
        Ok(())
    }
}

/// vue-native: what a backdrop reader samples: the pyramid's top (t0), the
/// snapshot with any underlay sources under it (t2), and without them (t13).
struct Backdrop {
    blurred: AtlasTexture,
    raw: AtlasTexture,
    page: AtlasTexture,
}

impl Backdrop {
    fn textures(&self) -> [Option<&AtlasTexture>; TABLE_TEXTURES] {
        [
            Some(&self.blurred),
            Some(&self.raw),
            None,
            None,
            Some(&self.page),
        ]
    }
}

fn upload_effect_texture(
    gpu: &Device,
    width: u32,
    height: u32,
    texels: &[u8],
) -> Result<AtlasTexture> {
    let resource =
        gpu.create_texture(width, height, FORMAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
    gpu.upload_texture(&resource, (0, 0), (width, height), 4, texels, SHADER_READ)?;
    Ok(AtlasTexture {
        resource,
        format: FORMAT,
        width,
        height,
    })
}

/// A window's renderer, which can let go of its device: D3D12 makes no new device for an adapter
/// while anything still references the removed one.
pub(crate) struct DirectXRenderer {
    live: Option<Renderer>,
    hwnd: HWND,
    atlas: Arc<Atlas>,
    disable_direct_composition: bool,
    /// What the renderer had when it let go, applied when it is rebuilt.
    width: u32,
    height: u32,
    present_no_wait: bool,
    hdr_wanted: Option<HdrOutput>,
    live_headroom: Option<f32>,
}

impl DirectXRenderer {
    pub(crate) fn new(
        hwnd: HWND,
        devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let live = Renderer::new(hwnd, devices, disable_direct_composition)?;
        Ok(Self {
            atlas: live.atlas.clone(),
            live: Some(live),
            hwnd,
            disable_direct_composition,
            width: 1,
            height: 1,
            present_no_wait: false,
            hdr_wanted: None,
            live_headroom: None,
        })
    }

    /// A window opened while the device is removed; it draws once the renderer has a new one.
    pub(crate) fn without_device(hwnd: HWND, disable_direct_composition: bool) -> Result<Self> {
        Ok(Self {
            live: None,
            hwnd,
            atlas: Arc::new(Atlas::without_device()),
            disable_direct_composition,
            width: 1,
            height: 1,
            present_no_wait: false,
            hdr_wanted: None,
            live_headroom: None,
        })
    }

    pub(crate) fn get_font_info() -> &'static FontInfo {
        Renderer::get_font_info()
    }

    pub(crate) fn vn_composition_underlay(&self) -> Option<(usize, usize)> {
        self.live.as_ref()?.vn_composition_underlay()
    }

    pub(crate) fn vn_composition_commit(&mut self, after_present: bool) {
        if let Some(live) = self.live.as_mut() {
            live.vn_composition_commit(after_present);
        }
    }

    pub(crate) fn vn_take_committed(&mut self) -> bool {
        self.live.as_mut().is_some_and(Renderer::vn_take_committed)
    }

    pub(crate) fn set_hdr_output(&mut self, output: Option<HdrOutput>) -> bool {
        self.hdr_wanted = output;
        self.live
            .as_mut()
            .is_none_or(|live| live.set_hdr_output(output))
    }

    pub(crate) fn vn_set_live_headroom(&mut self, headroom: Option<f32>) {
        self.live_headroom = headroom;
        if let Some(live) = self.live.as_mut() {
            live.vn_set_live_headroom(headroom);
        }
    }

    pub(crate) fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    pub(crate) fn set_present_no_wait(&mut self, enabled: bool) {
        self.present_no_wait = enabled;
        if let Some(live) = self.live.as_mut() {
            live.set_present_no_wait(enabled);
        }
    }

    pub(crate) fn mark_drawable(&mut self) {
        if let Some(live) = self.live.as_mut() {
            live.mark_drawable();
        }
    }

    /// Drops the swap chain, every target, pipeline and atlas page, and the device.
    pub(crate) fn release_device(&mut self) {
        let Some(live) = self.live.take() else {
            return;
        };
        if unsafe { live.gpu.device.GetDeviceRemovedReason() }.is_ok()
            && let Err(error) = live.gpu.wait_idle()
        {
            log::error!("waiting for the GPU before releasing the renderer: {error:#}");
        }
        (self.width, self.height) = (live.width, live.height);
        self.hdr_wanted = live.hdr_wanted;
        self.live_headroom = live.live_headroom;
        drop(live);
        self.atlas.release_device();
    }

    pub(crate) fn handle_device_lost(&mut self, devices: &DirectXDevices) -> Result<()> {
        if let Some(live) = self.live.as_mut() {
            return live.handle_device_lost(devices);
        }
        let mut live = crate::try_to_recover_from_device_lost(|| {
            let mut live = Renderer::new(self.hwnd, devices, self.disable_direct_composition)?;
            live.resize(size(
                DevicePixels(self.width as i32),
                DevicePixels(self.height as i32),
            ))?;
            Ok(live)
        })?;
        self.atlas.handle_device_lost(devices.gpu.clone());
        live.atlas = self.atlas.clone();
        live.skip_draws = true;
        live.present_no_wait = self.present_no_wait;
        live.hdr_wanted = self.hdr_wanted;
        live.live_headroom = self.live_headroom;
        self.live = Some(live);
        Ok(())
    }

    pub(crate) fn resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        match self.live.as_mut() {
            Some(live) => live.resize(new_size),
            None => {
                self.width = new_size.width.0.max(1) as u32;
                self.height = new_size.height.0.max(1) as u32;
                Ok(())
            }
        }
    }

    pub(crate) fn draw(
        &mut self,
        scene: &Scene,
        appearance: WindowBackgroundAppearance,
    ) -> Result<bool> {
        match self.live.as_mut() {
            Some(live) => live.draw(scene, appearance),
            None => Ok(false),
        }
    }

    pub(crate) fn render_to_image(
        &mut self,
        scene: &Scene,
        appearance: WindowBackgroundAppearance,
    ) -> Result<image::RgbaImage> {
        self.live
            .as_mut()
            .context("the renderer's D3D12 device was removed and no new one is ready yet")?
            .render_to_image(scene, appearance)
    }

    pub(crate) fn gpu_specs(&self) -> Result<GpuSpecs> {
        self.live
            .as_ref()
            .context("the renderer's D3D12 device was removed and no new one is ready yet")?
            .gpu_specs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[::core::prelude::v1::test]
    #[ignore = "requires a Windows compositor and D3D12; run explicitly"]
    fn native_live_resize_reuses_buffers_and_scratch_memory_with_pixel_exact_output() -> Result<()>
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_POPUP,
        };
        use windows::core::w;

        let devices = DirectXDevices::new()?;
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                w!("STATIC"),
                None,
                WS_POPUP,
                0,
                0,
                200,
                150,
                None,
                None,
                None,
                None,
            )?
        };
        let check = || -> Result<()> {
            let mut renderer = Renderer::new(hwnd, &devices, false)?;
            let mut scene = Scene::default();
            let content_mask = mask(256., 256.);
            scene.insert_primitive(quad(
                bounds(0., 0., 256., 256.),
                rgb(0x67108d),
                content_mask,
            ));
            scene.insert_primitive(quad(
                bounds(35., 0., 51., 256.),
                rgb(0xffcc00),
                content_mask,
            ));
            scene.insert_primitive(BackdropBlurRect {
                bounds: bounds(0., 0., 256., 256.),
                content_mask,
                blur_radius: ScaledPixels(10.),
                ..Default::default()
            });
            scene.finish();
            let capture = |renderer: &mut Renderer| -> Result<_> {
                let target = renderer.back_buffers[0].clone();
                let mut uploads = UploadPool::default();
                uploads.begin(renderer.gpu.completed_value(), 0)?;
                renderer.render(
                    &scene,
                    WindowBackgroundAppearance::Opaque,
                    target.clone(),
                    true,
                    &mut uploads,
                )?;
                uploads.finish();
                renderer.capture_target(target)
            };
            renderer.set_present_no_wait(true);
            renderer.resize(size(DevicePixels(201), DevicePixels(135)))?;
            capture(&mut renderer)?;
            let buffer = renderer.back_buffers[0].resource.as_raw();
            let heap = renderer
                .snapshot
                .as_ref()
                .and_then(|t| t.heap.clone())
                .context("scratch heap")?;
            renderer.resize(size(DevicePixels(210), DevicePixels(143)))?;
            let reserved = capture(&mut renderer)?;
            assert_eq!(renderer.back_buffers[0].resource.as_raw(), buffer);
            assert_eq!(
                renderer.snapshot.as_ref().and_then(|t| t.heap.as_ref()),
                Some(&heap)
            );
            let mut width = 0;
            let mut height = 0;
            unsafe {
                renderer
                    .swap_chain
                    .as_ref()
                    .unwrap()
                    .GetSourceSize(&mut width, &mut height)?;
            }
            assert_eq!((width, height), (210, 143));
            // The composition chain would stretch the 210x143 source over the
            // 256x256 buffer; the transform shows it at its own size.
            let transform = |renderer: &Renderer| -> Result<DXGI_MATRIX_3X2_F> {
                let mut matrix = DXGI_MATRIX_3X2_F::default();
                unsafe {
                    renderer
                        .swap_chain
                        .as_ref()
                        .unwrap()
                        .GetMatrixTransform(&mut matrix)?;
                }
                Ok(matrix)
            };
            let held = (
                renderer.back_buffers[0].width,
                renderer.back_buffers[0].height,
            );
            assert_eq!(held, (256, 256));
            let reserved_transform = transform(&renderer)?;
            assert_eq!(
                (reserved_transform._11, reserved_transform._22),
                (210. / 256., 143. / 256.)
            );
            renderer.set_present_no_wait(false);
            renderer.resize(size(DevicePixels(210), DevicePixels(143)))?;
            let exact_transform = transform(&renderer)?;
            assert_eq!((exact_transform._11, exact_transform._22), (1., 1.));
            let exact = capture(&mut renderer)?;
            assert_eq!(reserved.as_raw(), exact.as_raw());
            assert_ne!(exact.get_pixel(10, 70), exact.get_pixel(60, 70));
            assert_eq!(
                (
                    renderer.back_buffers[0].width,
                    renderer.back_buffers[0].height
                ),
                (210, 143)
            );
            Ok(())
        };
        let result = check();
        unsafe {
            DestroyWindow(hwnd)?;
        }
        result
    }

    thread_local! {
        /// Forces whole-window backdrops to produce a region-test reference.
        pub(super) static FULL_WINDOW_BACKDROP: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        /// The window pixels every backdrop snapshot on this thread copied.
        pub(super) static SNAPSHOT_REGIONS: std::cell::RefCell<Vec<RECT>> =
            const { std::cell::RefCell::new(Vec::new()) };
        /// The window pixels every underlay pass on this thread drew into.
        pub(super) static UNDERLAY_REGIONS: std::cell::RefCell<Vec<RECT>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a Windows compositor and D3D12; run explicitly"]
    fn popup_renderers_share_pipelines_and_release_their_atlases() -> Result<()> {
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_POPUP,
        };
        use windows::core::w;

        let devices = DirectXDevices::new()?;
        let mut first_pipeline = None;
        for _ in 0..4 {
            let hwnd = unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE::default(),
                    w!("STATIC"),
                    None,
                    WS_POPUP,
                    0,
                    0,
                    240,
                    160,
                    None,
                    None,
                    None,
                    None,
                )?
            };
            let renderer = Renderer::new(hwnd, &devices, false);
            let result = renderer.and_then(|renderer| {
                let atlas = Arc::downgrade(&renderer.atlas);
                let state = renderer
                    .pipelines
                    .lock()
                    .pipeline(ShaderModule::Quad, FORMAT, 1)?;
                if let Some(first) = &first_pipeline {
                    assert_eq!(&state, first);
                } else {
                    first_pipeline = Some(state);
                }
                drop(renderer);
                assert!(atlas.upgrade().is_none());
                Ok(())
            });
            unsafe {
                DestroyWindow(hwnd)?;
            }
            result?;
        }
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly on Windows"]
    fn native_descriptor_pages_reuse_after_the_frame_slot_fence() -> Result<()> {
        struct ReleaseGate(ID3D12Fence);
        impl Drop for ReleaseGate {
            fn drop(&mut self) {
                if let Err(error) = unsafe { self.0.Signal(1) } {
                    log::error!("Releasing descriptor test gate: {error}");
                }
            }
        }
        let gpu = Device::new()?;
        let gate: ID3D12Fence = unsafe { gpu.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let _release_gate = ReleaseGate(gate.clone());
        let mut uploads = UploadPool::default();
        uploads.begin(gpu.completed_value(), 0)?;
        // Distinct textures need distinct tables; one more table than fits a page.
        let textures = (0..(DESCRIPTORS_PER_PAGE / TABLE_TEXTURES as u32 + 1))
            .map(|_| {
                Ok(AtlasTexture {
                    resource: gpu.create_texture_multisampled(
                        1,
                        1,
                        FORMAT,
                        D3D12_RESOURCE_FLAG_NONE,
                        D3D12_RESOURCE_STATE_COMMON,
                        1,
                    )?,
                    format: FORMAT,
                    width: 1,
                    height: 1,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let retained: Retained = Arc::new(Mutex::new(Vec::new()));
        let mut first = RenderWork::default();
        let fence = gpu.submit_after(
            vec![retained.clone() as KeepAlive],
            Some((&gate, 1)),
            |list| {
                let mut descriptors = Descriptors::new(gpu.clone(), retained.clone());
                let (repeated, _) =
                    descriptors.textures(list, [None; TABLE_TEXTURES], &mut uploads, &mut first)?;
                let (again, heap_changed) =
                    descriptors.textures(list, [None; TABLE_TEXTURES], &mut uploads, &mut first)?;
                assert_eq!(
                    repeated.ptr, again.ptr,
                    "repeated textures must reuse their table"
                );
                assert!(!heap_changed);
                for texture in &textures {
                    descriptors.textures(
                        list,
                        [Some(texture), None, None, None, None],
                        &mut uploads,
                        &mut first,
                    )?;
                }
                Ok(())
            },
        )?;
        assert_eq!(first.descriptor_pages_created, 2);
        assert_eq!(first.descriptor_pages_reused, 0);
        assert!(uploads.begin(gpu.completed_value(), fence).is_err());
        let page = uploads
            .descriptor_pages
            .first()
            .context("descriptor page missing")?
            .as_raw();
        unsafe { gate.Signal(1)? };
        gpu.wait_for(fence)?;
        uploads.begin(gpu.completed_value(), fence)?;
        let retained: Retained = Arc::new(Mutex::new(Vec::new()));
        let mut second = RenderWork::default();
        let fence = gpu.submit(vec![retained.clone() as KeepAlive], |list| {
            let mut descriptors = Descriptors::new(gpu.clone(), retained.clone());
            descriptors.textures(list, [None; TABLE_TEXTURES], &mut uploads, &mut second)?;
            for texture in &textures {
                descriptors.textures(
                    list,
                    [Some(texture), None, None, None, None],
                    &mut uploads,
                    &mut second,
                )?;
            }
            Ok(())
        })?;
        gpu.wait_for(fence)?;
        assert_eq!(second.descriptor_pages_created, 0);
        assert_eq!(second.descriptor_pages_reused, 2);
        assert_eq!(
            uploads
                .descriptor_pages
                .first()
                .context("descriptor page missing")?
                .as_raw(),
            page
        );
        Ok(())
    }

    fn offscreen(width: u32, height: u32) -> Result<Renderer> {
        let gpu = Device::new()?;
        Ok(Renderer {
            hwnd: HWND(ptr::null_mut()),
            atlas: Arc::new(Atlas::new(gpu.clone())),
            pipelines: Arc::new(parking_lot::Mutex::new(Pipelines::new(&gpu.device)?)),
            gpu,
            swap_chain: None,
            latency: None,
            latency_ready: false,
            disable_direct_composition: true,
            composition: None,
            back_buffers: Vec::new(),
            fences: [0; BUFFERS],
            resize_heaps: None,
            width,
            height,
            skip_draws: false,
            present_no_wait: false,
            layers: Vec::new(),
            snapshot: None,
            underlaid: None,
            blur: Vec::new(),
            linear: Vec::new(),
            idle_frames: ScratchIdle::default(),
            timings: None,
            uploads: std::array::from_fn(|_| UploadPool::default()),
            uploads_failed: false,
            histories: VnEffectHistories::default(),
            effect_textures: EffectTextureCache::default(),
            vn_snapshots: HashMap::new(),
            format: FORMAT,
            hdr: None,
            hdr_wanted: None,
            live_headroom: None,
            hdr_scene: None,
            vn_commit: VnCommit::default(),
        })
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_hdr_output_preserves_signed_surfaces() -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, SIGNED_WIDTH};
        let mut renderer = offscreen(SIGNED_WIDTH, HEIGHT)?;
        let scene = hdr_tests::signed_scene(&*renderer.atlas)?;
        let opaque = WindowBackgroundAppearance::Opaque;
        let sdr = renderer.render_to_image(&scene, opaque)?;
        renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: SDR_WHITE,
            content_headroom: 5.0,
        }));
        renderer.apply_hdr_output()?;
        let output = Target::new_in(&renderer.gpu, HDR_FORMAT, SIGNED_WIDTH, HEIGHT, 1)?;
        let mut uploads = UploadPool::default();
        uploads.begin(renderer.gpu.completed_value(), 0)?;
        renderer.render(&scene, opaque, output.clone(), true, &mut uploads)?;
        uploads.finish();
        let halves: Vec<u16> = renderer
            .read_target(output)?
            .chunks_exact(2)
            .map(|half| u16::from_le_bytes([half[0], half[1]]))
            .collect();
        hdr_tests::check_signed(&sdr, &hdr_tests::halves_to_pixels(&halves))?;
        renderer.set_hdr_output(None);
        renderer.apply_hdr_output()?;
        assert_eq!(renderer.render_to_image(&scene, opaque)?, sdr);
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_hdr_output_keeps_sdr_at_sdr_white_and_passes_hdr_tiles_to_their_headroom()
    -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, WIDTH};
        let mut renderer = offscreen(WIDTH, HEIGHT)?;
        let scene = hdr_tests::scene(&*renderer.atlas)?;
        let opaque = WindowBackgroundAppearance::Opaque;
        let sdr = renderer.render_to_image(&scene, opaque)?;
        renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: SDR_WHITE,
            content_headroom: 4.0,
        }));
        renderer.apply_hdr_output()?;
        let output = Target::new_in(&renderer.gpu, HDR_FORMAT, WIDTH, HEIGHT, 1)?;
        let mut uploads = UploadPool::default();
        uploads.begin(renderer.gpu.completed_value(), 0)?;
        renderer.render(&scene, opaque, output.clone(), true, &mut uploads)?;
        uploads.finish();
        let linear = renderer.read_target(output)?;
        let halves: Vec<u16> = linear
            .chunks_exact(2)
            .map(|half| u16::from_le_bytes([half[0], half[1]]))
            .collect();
        let encoded = renderer.capture_target(
            renderer
                .hdr_scene
                .clone()
                .context("the HDR scene target was not made")?,
        )?;
        hdr_tests::check(&sdr, &encoded, &hdr_tests::halves_to_pixels(&halves))?;
        renderer.set_hdr_output(None);
        renderer.apply_hdr_output()?;
        let again = renderer.render_to_image(&scene, opaque)?;
        assert!(again == sdr, "back on SDR, every pixel is as before");
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_hdr_output_is_bounded_by_the_live_headroom() -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, WIDTH};
        let mut renderer = offscreen(WIDTH, HEIGHT)?;
        let scene = hdr_tests::scene(&*renderer.atlas)?;
        let opaque = WindowBackgroundAppearance::Opaque;
        renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: SDR_WHITE,
            content_headroom: 4.0,
        }));
        renderer.apply_hdr_output()?;
        renderer.vn_set_live_headroom(Some(2.0));
        let output = Target::new_in(&renderer.gpu, HDR_FORMAT, WIDTH, HEIGHT, 1)?;
        let mut uploads = UploadPool::default();
        uploads.begin(renderer.gpu.completed_value(), 0)?;
        renderer.render(&scene, opaque, output.clone(), true, &mut uploads)?;
        uploads.finish();
        let halves: Vec<u16> = renderer
            .read_target(output)?
            .chunks_exact(2)
            .map(|half| u16::from_le_bytes([half[0], half[1]]))
            .collect();
        hdr_tests::check_live_bound(&hdr_tests::halves_to_pixels(&halves), 2.0)
    }

    /// A glow's halo, frost and a faint fill over a transparent window: the
    /// scRGB output decodes the premultiplied pixel the 8-bit swap chain
    /// holds, and a half-transparent HDR tile still passes SDR white.
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_hdr_output_composites_translucent_pixels_as_the_8_bit_swap_chain() -> Result<()> {
        use gpui::hdr_test_scene::{SDR_WHITE, encode_signed as encode, f32_to_half};
        const W: u32 = 96;
        const H: u32 = 48;
        let mut renderer = offscreen(W, H)?;
        let content_mask = mask(W as f32, H as f32);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(
            bounds(0., 0., 96., 48.),
            rgba(0xffffff0a),
            content_mask,
        ));
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::GLOW,
            bounds: bounds(4., 0., 56., 40.),
            content_mask,
            corner_radii: Corners::all(ScaledPixels(18.)),
            params: EffectQuad::params_from(&[12., 1., 0., 0., 1., 0.176, 0.584, 1.]),
            opacity: 1.,
            bleed: ScaledPixels(12.),
            scale: 1.,
            ..Default::default()
        });
        scene.insert_primitive(Quad {
            corner_radii: Corners::all(ScaledPixels(6.)),
            ..quad(bounds(16., 12., 32., 16.), rgb(0x1d2233), content_mask)
        });
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::FROST,
            bounds: bounds(64., 0., 32., 24.),
            content_mask,
            corner_radii: Corners::all(ScaledPixels(8.)),
            params: EffectQuad::params_from(&[0.85, 8., 0., 0., 0.81, 0.91, 1., 0.12]),
            opacity: 1.,
            backdrop_blur_radius: ScaledPixels(8.),
            scale: 1.,
            flags: EFFECT_FLAG_NEEDS_BACKDROP,
            ..Default::default()
        });
        let tile_size = size(DevicePixels(8), DevicePixels(8));
        let half = f32_to_half(4.0);
        let one = f32_to_half(1.0);
        let bytes: Vec<u8> = (0..64)
            .flat_map(|_| [half, half, half, one])
            .flat_map(u16::to_le_bytes)
            .collect();
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(0x4d52_0200),
            frame_index: 0,
        });
        let tile = renderer
            .atlas
            .write_hdr_bytes(&key, tile_size, &bytes)?
            .context("the HDR tile was not allocated")?;
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: f32::to_bits(4.0),
            tile,
            grayscale: false.into(),
            opacity: 0.5,
            bounds: bounds(72., 32., 8., 8.),
            content_mask,
            corner_radii: Corners::default(),
            transformation: TransformationMatrix::unit(),
            tint: Hsla::transparent_black(),
            corner_shapes: CornerShapes::default(),
        });
        scene.finish();

        let transparent = WindowBackgroundAppearance::Transparent;
        let sdr = renderer.render_to_image(&scene, transparent)?;
        renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: SDR_WHITE,
            content_headroom: 4.0,
        }));
        renderer.apply_hdr_output()?;
        let output = Target::new_in(&renderer.gpu, HDR_FORMAT, W, H, 1)?;
        let mut uploads = UploadPool::default();
        uploads.begin(renderer.gpu.completed_value(), 0)?;
        renderer.render(&scene, transparent, output.clone(), true, &mut uploads)?;
        uploads.finish();
        let shown: Vec<f32> = renderer
            .read_target(output)?
            .chunks_exact(2)
            .map(|half| half_to_f32(u16::from_le_bytes([half[0], half[1]])))
            .collect();

        let mut translucent = 0;
        let mut worst = (0.0f32, 0, 0);
        for (x, y, expected) in sdr.enumerate_pixels() {
            if (72..80).contains(&x) && (32..40).contains(&y) {
                continue;
            }
            let at = ((y * W + x) * 4) as usize;
            let alpha = expected.0[3];
            if alpha < 255 && expected.0[..3].iter().any(|&c| c > 8) {
                translucent += 1;
            }
            for channel in 0..3 {
                let code = encode(shown[at + channel] / SDR_WHITE) * 255.0;
                let error = (code - f32::from(expected.0[channel])).abs();
                if error > worst.0 {
                    worst = (error, x, y);
                }
                assert!(
                    error <= 1.0,
                    "({x}, {y}): scRGB {:?} is code {code} where the 8-bit target holds {:?}",
                    &shown[at..at + 4],
                    expected.0
                );
            }
            assert!(
                (shown[at + 3] * 255.0 - f32::from(alpha)).abs() <= 1.0,
                "({x}, {y}): alpha {} for {alpha}",
                shown[at + 3]
            );
        }
        assert!(translucent > 200, "{translucent} translucent pixels");
        eprintln!(
            "largest difference {:.2} at ({}, {})",
            worst.0, worst.1, worst.2
        );
        let at = ((36 * W + 76) * 4) as usize;
        eprintln!("half-transparent 4.0 tile: scRGB {:?}", &shown[at..at + 4]);
        assert!(
            shown[at] > SDR_WHITE && (shown[at + 3] - 0.52).abs() < 0.01,
            "the half-transparent HDR tile: {:?}",
            &shown[at..at + 4]
        );
        Ok(())
    }

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn mask(width: f32, height: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: bounds(0., 0., width, height),
            ..Default::default()
        }
    }

    fn quad(
        rect: Bounds<ScaledPixels>,
        color: Rgba,
        content_mask: ContentMask<ScaledPixels>,
    ) -> Quad {
        Quad {
            bounds: rect,
            background: color.into(),
            content_mask,
            ..Default::default()
        }
    }

    fn close_channel(actual: u8, expected: u8) {
        assert!(
            actual.abs_diff(expected) <= 2,
            "channel {actual}, expected {expected} within two quantization steps"
        );
    }

    /// gpui_wgpu's `a_blurred_text_shadow_composites_its_coverage_unaltered`.
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_blurred_text_shadow_composites_its_coverage_unaltered() -> Result<()> {
        let mut renderer = offscreen(32, 32)?;
        let content_mask = mask(32., 32.);
        let glyph = size(DevicePixels(6), DevicePixels(6));
        let (tile_size, coverage) = gpui::blur_glyph_coverage(glyph, &[255; 36], 2.5);
        let key = AtlasKey::Svg(RenderSvgParams {
            path: "native-text-shadow-coverage".into(),
            size: tile_size,
        });
        let tile = renderer
            .atlas
            .write_bytes(&key, tile_size, &coverage)?
            .context("shadow tile was not allocated")?;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 32., 32.), rgb(0xffffff), content_mask));
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            raw_coverage: true.into(),
            tile,
            bounds: bounds(5., 5., tile_size.width.0 as f32, tile_size.height.0 as f32),
            content_mask,
            color: rgb(0x000000).into(),
            transformation: TransformationMatrix::unit(),
            animation: SpriteAnimationId::NONE,
            pad: 0,
        });
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Opaque)?;
        let width = tile_size.width.0 as u32;
        for y in 0..tile_size.height.0 as u32 {
            for x in 0..width {
                let expected = 255 - coverage[(y * width + x) as usize];
                for channel in &image.get_pixel(x + 5, y + 5).0[..3] {
                    close_channel(*channel, expected);
                }
            }
        }
        Ok(())
    }

    /// gpui_wgpu's `a_translated_sprite_draws_its_edges_as_bilinear_over_a_transparent_gutter`.
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_translated_sprite_draws_its_edges_as_bilinear_over_a_transparent_gutter() -> Result<()>
    {
        let coverage = |c: f32, start: f32| {
            let u = c - start - 0.5;
            let (i, t) = (u.floor(), u - u.floor());
            let at = |k: f32| if (0. ..4.).contains(&k) { 1. } else { 0. };
            at(i) * (1. - t) + at(i + 1.) * t
        };
        let mut renderer = offscreen(16, 16)?;
        let content_mask = mask(16., 16.);
        let side = size(DevicePixels(4), DevicePixels(4));
        let key = AtlasKey::Svg(RenderSvgParams {
            path: "native-gutter-coverage".into(),
            size: side,
        });
        let tile = renderer
            .atlas
            .write_bytes(&key, side, &[255; 16])?
            .context("tile was not allocated")?;
        let shift = (0.3, 0.6);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 16., 16.), rgb(0xffffff), content_mask));
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            raw_coverage: true.into(),
            tile,
            bounds: bounds(5., 5., 4., 4.),
            content_mask,
            color: rgb(0x000000).into(),
            transformation: TransformationMatrix {
                rotation_scale: [[1., 0.], [0., 1.]],
                translation: [shift.0, shift.1],
            },
            animation: SpriteAnimationId::NONE,
            pad: 0,
        });
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Opaque)?;
        for y in 3..12u32 {
            for x in 3..12u32 {
                let expected =
                    coverage(x as f32 + 0.5, 5. + shift.0) * coverage(y as f32 + 0.5, 5. + shift.1);
                let actual = 1. - image.get_pixel(x, y).0[0] as f32 / 255.;
                assert!(
                    (actual - expected).abs() <= 0.02,
                    "({x}, {y}): coverage {actual:.3}, expected {expected:.3}"
                );
            }
        }
        Ok(())
    }

    /// gpui_wgpu's `a_plain_rectangle_is_exact_on_the_grid_and_antialiased_off_it`.
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_plain_rectangle_is_exact_on_the_grid_and_antialiased_off_it() -> Result<()> {
        let overlap = |p: f32, start: f32, end: f32| (end.min(p + 1.) - start.max(p)).clamp(0., 1.);
        let content_mask = mask(16., 16.);
        for translation in [[0., 0.], [2., -1.], [0.3, 0.6], [-0.25, 1.5]] {
            let mut renderer = offscreen(16, 16)?;
            let mut scene = Scene::default();
            scene.insert_primitive(quad(bounds(0., 0., 16., 16.), rgb(0xffffff), content_mask));
            scene.insert_primitive(Quad {
                transformation: TransformationMatrix {
                    rotation_scale: [[1., 0.], [0., 1.]],
                    translation,
                },
                ..quad(bounds(5., 5., 4., 3.), rgb(0x000000), content_mask)
            });
            scene.finish();
            let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Opaque)?;
            let on_grid = translation.iter().all(|t| t.fract() == 0.);
            for y in 0..16u32 {
                for x in 0..16u32 {
                    let expected = overlap(x as f32, 5. + translation[0], 9. + translation[0])
                        * overlap(y as f32, 5. + translation[1], 8. + translation[1]);
                    let actual = 1. - image.get_pixel(x, y).0[0] as f32 / 255.;
                    let tolerance = if on_grid { 0. } else { 0.02 };
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "{translation:?} ({x}, {y}): coverage {actual:.3}, expected {expected:.3}"
                    );
                }
            }
        }
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_quads_preserve_premultiplied_alpha_and_paths_antialias() -> Result<()> {
        let mut renderer = offscreen(128, 64)?;
        let content_mask = mask(128., 64.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 32., 32.), rgb(0xff0000), content_mask));
        scene.insert_primitive(quad(
            bounds(16., 0., 32., 32.),
            rgba(0x0000ff80),
            content_mask,
        ));
        let mut path = PathBuilder::fill();
        path.move_to(point(px(70.25), px(4.25)));
        path.line_to(point(px(110.25), px(4.25)));
        path.line_to(point(px(70.25), px(44.25)));
        path.close();
        scene.insert_primitive(PaintedPath::new(
            path.build()?,
            1.,
            ContentMask::rect(Bounds::new(point(px(0.), px(0.)), size(px(128.), px(64.)))),
            rgb(0xffffff).into(),
        ));
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        assert_eq!(image.get_pixel(8, 8).0, [255, 0, 0, 255]);
        let overlap = image.get_pixel(24, 8).0;
        close_channel(overlap[0], 127);
        close_channel(overlap[2], 128);
        close_channel(overlap[3], 255);
        let transparent = image.get_pixel(40, 8).0;
        close_channel(transparent[2], 128);
        close_channel(transparent[3], 128);
        assert_eq!(image.get_pixel(80, 10).0, [255; 4]);
        assert_eq!(image.get_pixel(110, 44).0, [0; 4]);
        assert!(
            (70..111).any(|x| (4..45).any(|y| {
                let alpha = image.get_pixel(x, y).0[3];
                alpha > 0 && alpha < 255
            })),
            "the fractional triangle edge must be antialiased"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_nested_layers_apply_text_gradients_clips_and_color_matrix() -> Result<()> {
        let mut renderer = offscreen(64, 64)?;
        let content_mask = mask(64., 64.);
        let tile_size = size(DevicePixels(8), DevicePixels(8));
        let key = AtlasKey::Svg(RenderSvgParams {
            path: "native-renderer-gradient-mask".into(),
            size: tile_size,
        });
        let mut coverage = vec![255u8; 64];
        for y in 2..6 {
            for x in 2..6 {
                coverage[y * 8 + x] = 0;
            }
        }
        let tile = renderer
            .atlas
            .write_bytes(&key, tile_size, &coverage)?
            .context("Native glyph mask tile was not allocated")?;
        let triangle = Arc::new(VnClipGeometry {
            fill_rule: VnFillRule::NonZero,
            segments: vec![[4., 4., 60., 4.], [60., 4., 4., 60.], [4., 60., 4., 4.]],
            bounds: bounds(4., 4., 56., 56.),
        });
        let rectangle = Arc::new(VnClipGeometry {
            fill_rule: VnFillRule::NonZero,
            segments: vec![
                [0., 0., 64., 0.],
                [64., 0., 64., 64.],
                [64., 64., 0., 64.],
                [0., 64., 0., 0.],
            ],
            bounds: bounds(0., 0., 64., 64.),
        });
        let text_paint = Arc::new(VnTextPaint {
            fill: VnTextFill {
                group_id: 1,
                backgrounds: vec![linear_gradient(
                    90.,
                    linear_color_stop(rgb(0xff0000), 0.),
                    linear_color_stop(rgb(0x0000ff), 1.),
                )],
            },
            bounds: [0., 0., 64., 64.],
            inverse: [1., 0., 0., 1., 0., 0.],
            scale_factor: 1.,
            geometry: triangle.clone(),
            content_mask,
        });
        let mut values = VnColorMatrix::IDENTITY;
        values[18] = 0.5;
        let mut scene = Scene::default();
        scene.vn_push_isolation(VnIsolation {
            geometry: triangle,
            color_matrix: None,
            text_paint: Some(text_paint),
            content_mask,
            capture: None,
        });
        scene.vn_push_isolation(VnIsolation {
            geometry: rectangle,
            color_matrix: Some(VnColorMatrix {
                group_id: 2,
                values,
                linear_rgb: false,
            }),
            text_paint: None,
            content_mask,
            capture: None,
        });
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            raw_coverage: false.into(),
            tile,
            bounds: bounds(0., 0., 64., 64.),
            content_mask,
            color: rgb(0xffffff).into(),
            transformation: TransformationMatrix::unit(),
            animation: SpriteAnimationId::NONE,
            pad: 0,
        });
        scene.vn_pop_isolation();
        scene.vn_pop_isolation();
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        let left = image.get_pixel(8, 8).0;
        let right = image.get_pixel(46, 8).0;
        close_channel(left[3], 128);
        close_channel(right[3], 128);
        assert!(
            left[0] > left[2] + 30,
            "left side of the masked gradient must be red: {left:?}"
        );
        assert!(
            right[2] > right[0] + 20,
            "right side of the masked gradient must be blue: {right:?}"
        );
        assert_eq!(
            image.get_pixel(24, 24).0,
            [0; 4],
            "the atlas mask's hole must remain transparent"
        );
        assert_eq!(
            image.get_pixel(55, 55).0,
            [0; 4],
            "pixels outside the triangle clip must remain transparent"
        );
        assert_eq!(renderer.layers.len(), 2);
        draw_repeatedly(&mut renderer, &Scene::default(), SCRATCH_RELEASE_FRAMES)?;
        assert!(
            renderer.layers.is_empty(),
            "closed isolated groups must release their scratch targets"
        );
        Ok(())
    }

    /// The scene of gpui_wgpu's and gpui_apple's `masks_multiply_by_alpha_or_luminance`.
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_masks_multiply_by_alpha_or_luminance() -> Result<()> {
        let mut renderer = offscreen(64, 64)?;
        let content_mask = mask(64., 64.);
        let rectangle = |x: f32, y: f32| {
            let (right, bottom) = (x + 32., y + 32.);
            VnIsolation {
                geometry: Arc::new(VnClipGeometry {
                    fill_rule: VnFillRule::NonZero,
                    segments: vec![
                        [x, y, right, y],
                        [right, y, right, bottom],
                        [right, bottom, x, bottom],
                        [x, bottom, x, y],
                    ],
                    bounds: bounds(x, y, 32., 32.),
                }),
                color_matrix: None,
                text_paint: None,
                content_mask,
                capture: None,
            }
        };
        let red = |x: f32, y: f32| quad(bounds(x, y, 32., 32.), rgb(0xff0000), content_mask);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0x0000ff), content_mask));

        scene.vn_push_isolation(rectangle(0., 0.));
        scene.insert_primitive(red(0., 0.));
        scene.vn_begin_mask(false);
        scene.insert_primitive(quad(
            bounds(0., 0., 16., 32.),
            rgba(0xffffff80),
            content_mask,
        ));
        scene.vn_pop_isolation();

        scene.vn_push_isolation(rectangle(32., 0.));
        scene.insert_primitive(red(32., 0.));
        scene.vn_begin_mask(true);
        scene.insert_primitive(quad(bounds(32., 0., 32., 32.), rgb(0x00ff00), content_mask));
        scene.vn_pop_isolation();

        scene.vn_push_isolation(rectangle(0., 32.));
        scene.insert_primitive(red(0., 32.));
        scene.vn_begin_mask(false);
        scene.vn_pop_isolation();

        scene.vn_push_isolation(rectangle(32., 32.));
        scene.vn_push_isolation(rectangle(32., 32.));
        scene.insert_primitive(red(32., 32.));
        scene.vn_begin_mask(false);
        scene.insert_primitive(quad(
            bounds(32., 32., 16., 32.),
            rgb(0xffffff),
            content_mask,
        ));
        scene.vn_pop_isolation();
        scene.vn_pop_isolation();
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Opaque)?;
        for (x, y, expected) in [
            (8, 16, [128, 0, 127, 255]),
            (24, 16, [0, 0, 255, 255]),
            (40, 16, [182, 0, 73, 255]),
            (8, 48, [0, 0, 255, 255]),
            (40, 40, [255, 0, 0, 255]),
            (56, 40, [0, 0, 255, 255]),
        ] {
            let actual = image.get_pixel(x, y).0;
            for (actual, expected) in actual.into_iter().zip(expected) {
                close_channel(actual, expected);
            }
        }
        assert_eq!(
            renderer.layers.len(),
            3,
            "a nested mask draws two levels down"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_captures_keep_snapshots_that_later_frames_composite() -> Result<()> {
        let mut renderer = offscreen(192, 100)?;
        let content_mask = mask(192., 100.);
        let whole = Arc::new(VnClipGeometry::rect(bounds(0., 0., 192., 100.)));
        let isolation = |capture| VnIsolation {
            geometry: whole.clone(),
            color_matrix: None,
            text_paint: None,
            content_mask,
            capture,
        };
        let info = VnCaptureInfo {
            id: 7,
            border_box: bounds(20., 20., 40., 40.),
            transform: TransformationMatrix::unit(),
        };
        let mut captured = Scene::default();
        captured.vn_push_isolation(isolation(Some(info)));
        captured.insert_primitive(quad(
            bounds(20., 20., 40., 40.),
            rgb(0xff0000),
            content_mask,
        ));
        captured.vn_pop_isolation();
        captured.finish();
        let ink = captured.vn_captures[0].ink;
        let image = renderer.render_to_image(&captured, WindowBackgroundAppearance::Transparent)?;
        assert_eq!(
            image.get_pixel(40, 40).0,
            [0; 4],
            "a capture paints nowhere"
        );

        let snapshot = |scene: &mut Scene, x: f32, y: f32, side: f32, opacity: f32, plus: bool| {
            scene.vn_insert_snapshot(VnSnapshotPaint {
                id: 7,
                to_unit: [1. / side, 0., -x / side, 0., 1. / side, -y / side],
                bounds: bounds(x, y, side, side),
                content_mask,
                opacity,
                plus_lighter: plus,
                in_place: false,
            })
        };
        let mut moved = Scene::default();
        snapshot(&mut moved, 100., 10., 80., 1., false);
        moved.finish();
        moved.vn_resolve_snapshots(|_| Some((info, ink)));
        let image = renderer.render_to_image(&moved, WindowBackgroundAppearance::Transparent)?;
        assert_eq!(image.get_pixel(140, 50).0, [255, 0, 0, 255]);
        assert_eq!(image.get_pixel(40, 40).0, [0; 4]);
        assert_eq!(image.get_pixel(98, 50).0, [0; 4]);

        let mut faded = Scene::default();
        for (x, plus) in [(20., true), (100., false)] {
            faded.vn_push_isolation(isolation(None));
            snapshot(&mut faded, x, 20., 40., 0.5, plus);
            snapshot(&mut faded, x, 20., 40., 0.5, plus);
            faded.vn_pop_isolation();
        }
        faded.finish();
        faded.vn_resolve_snapshots(|_| Some((info, ink)));
        let image = renderer.render_to_image(&faded, WindowBackgroundAppearance::Transparent)?;
        let summed = image.get_pixel(40, 40).0;
        close_channel(summed[0], 255);
        close_channel(summed[3], 255);
        close_channel(image.get_pixel(120, 40).0[3], 191);
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_backdrop_blur_and_effects_observe_scene_order() -> Result<()> {
        let mut renderer = offscreen(64, 64)?;
        let content_mask = mask(64., 64.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0x000000), content_mask));
        scene.insert_primitive(quad(bounds(0., 0., 32., 64.), rgb(0xffffff), content_mask));
        scene.insert_primitive(BackdropBlurRect {
            bounds: bounds(8., 8., 48., 48.),
            content_mask,
            blur_radius: ScaledPixels(10.),
            ..Default::default()
        });
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        let before_edge = image.get_pixel(30, 32).0[0];
        let after_edge = image.get_pixel(33, 32).0[0];
        assert!(
            before_edge > 16 && before_edge < 240,
            "blur must soften the white side: {before_edge}"
        );
        assert!(
            after_edge > 16 && after_edge < 240,
            "blur must soften the black side: {after_edge}"
        );
        assert_eq!(image.get_pixel(2, 32).0, [255; 4]);
        assert_eq!(image.get_pixel(61, 32).0, [0, 0, 0, 255]);
        assert_eq!(
            renderer.blur.len(),
            2,
            "unused blur pyramid levels must not allocate textures"
        );

        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0xff0000), content_mask));
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::FROST,
            bounds: bounds(8., 8., 48., 48.),
            content_mask,
            params: EffectQuad::params_from(&[1., 0., 0., 0., 0., 0., 1., 1.]),
            opacity: 1.,
            scale: 1.,
            flags: EFFECT_FLAG_NEEDS_BACKDROP,
            ..Default::default()
        });
        scene.insert_primitive(quad(bounds(24., 24., 8., 8.), rgb(0x00ff00), content_mask));
        scene.finish();
        let image = renderer.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        assert_eq!(image.get_pixel(2, 32).0, [255, 0, 0, 255]);
        assert_eq!(image.get_pixel(16, 16).0, [0, 0, 255, 255]);
        assert_eq!(
            image.get_pixel(28, 28).0,
            [0, 255, 0, 255],
            "a later primitive must paint above the effect"
        );
        assert_eq!(
            renderer.blur.len(),
            2,
            "a short gap must not release blur levels a recent frame used"
        );
        draw_repeatedly(&mut renderer, &scene, SCRATCH_RELEASE_FRAMES)?;
        assert!(
            renderer.blur.is_empty() && renderer.snapshot.is_some(),
            "zero-radius effects must not retain blur levels"
        );
        draw_repeatedly(&mut renderer, &Scene::default(), SCRATCH_RELEASE_FRAMES)?;
        assert!(
            renderer.snapshot.is_none() && renderer.blur.is_empty(),
            "closing the backdrop scene must release its scratch textures"
        );
        Ok(())
    }

    /// Linux draws backdrop blur and the built-in effects through gpui_wgpu;
    /// both renderers must agree on the same scene.
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 adapter and a Vulkan or GL adapter; run explicitly for renderer qualification"]
    fn native_backdrop_and_effects_match_the_wgpu_renderer() -> Result<()> {
        let content_mask = mask(64., 64.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0x000000), content_mask));
        scene.insert_primitive(quad(bounds(0., 0., 32., 64.), rgb(0xffffff), content_mask));
        scene.insert_primitive(quad(bounds(4., 40., 56., 6.), rgb(0x3060d0), content_mask));
        scene.insert_primitive(BackdropBlurRect {
            bounds: bounds(4., 4., 40., 30.),
            content_mask: mask(36., 64.),
            corner_radii: Corners::all(ScaledPixels(10.)),
            blur_radius: ScaledPixels(10.),
            opacity: 0.8,
            tint: Hsla { a: 0.3, ..red() },
            ..Default::default()
        });
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::FROST,
            bounds: bounds(36., 4., 24., 30.),
            content_mask,
            corner_radii: Corners::all(ScaledPixels(6.)),
            params: EffectQuad::params_from(&[0.7, 6., 0., 0., 1., 1., 1., 0.1]),
            opacity: 1.,
            backdrop_blur_radius: ScaledPixels(6.),
            scale: 1.,
            flags: EFFECT_FLAG_NEEDS_BACKDROP,
            ..Default::default()
        });
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::GLOW,
            bounds: bounds(6., 34., 28., 28.),
            content_mask,
            params: EffectQuad::params_from(&[6., 0.9, 0., 0., 0.2, 1., 0.4, 1.]),
            opacity: 1.,
            bleed: ScaledPixels(6.),
            scale: 1.,
            ..Default::default()
        });
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::NOISE,
            bounds: bounds(40., 40., 20., 20.),
            content_mask,
            params: EffectQuad::params_from(&[0.6, 2., 0., 0.]),
            opacity: 1.,
            scale: 1.,
            ..Default::default()
        });
        scene.insert_primitive(EffectQuad {
            effect_id: effect_id::PUNCH,
            bounds: bounds(44., 44., 18., 14.),
            content_mask: mask(64., 54.),
            corner_radii: Corners::all(ScaledPixels(5.)),
            opacity: 0.75,
            scale: 1.,
            ..Default::default()
        });
        scene.finish();

        let native =
            offscreen(64, 64)?.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        let wgpu = gpui_wgpu::WgpuHeadlessRenderer::new()?
            .render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))?;
        let differences: Vec<u8> = native
            .as_raw()
            .iter()
            .zip(wgpu.as_raw())
            .map(|(native, wgpu)| native.abs_diff(*wgpu))
            .collect();
        let largest = differences.iter().copied().max().unwrap_or_default();
        let mean = differences
            .iter()
            .map(|&difference| f64::from(difference))
            .sum::<f64>()
            / differences.len() as f64;
        let outliers = differences
            .iter()
            .filter(|&&difference| difference > 4)
            .count();
        assert!(
            mean < 0.5 && outliers * 200 < differences.len() && largest <= 16,
            "wgpu must match D3D12: mean {mean:.3}, {outliers} channels off by more than 4, \
             largest {largest}"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_reloaded_app_effect_draws_on_the_next_frame_and_a_broken_one_keeps_the_last()
    -> Result<()> {
        let install = |hlsl: &str| -> Result<()> {
            reload_app_effects(
                AppEffects::new(
                    "test",
                    r#"{"schema": 14, "effects": [
                        {"name": "tint", "backdrop": false, "hlsl": "tint.hlsl"}
                    ]}"#,
                    [("tint.hlsl".to_string(), hlsl.to_string())],
                )
                .map_err(anyhow::Error::msg)?,
            );
            Ok(())
        };
        let solid = |rgb: &str| {
            format!("float4 effect_fragment() : SV_Target {{ return float4({rgb}, 1.0); }}")
        };
        let content_mask = mask(64., 64.);
        let scene = || {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0x000000), content_mask));
            scene.insert_primitive(EffectQuad {
                effect_id: effect_id::COUNT,
                bounds: bounds(8., 8., 48., 48.),
                content_mask,
                opacity: 1.,
                scale: 1.,
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let mut renderer = offscreen(64, 64)?;
        let center = |renderer: &mut Renderer| -> Result<[u8; 4]> {
            let image = renderer.render_to_image(&scene(), WindowBackgroundAppearance::Opaque)?;
            assert_eq!(image.get_pixel(2, 2).0, [0, 0, 0, 255]);
            Ok(image.get_pixel(32, 32).0)
        };
        install(&solid("1.0, 0.0, 0.0"))?;
        assert_eq!(center(&mut renderer)?, [255, 0, 0, 255]);
        install(&solid("0.0, 1.0, 0.0"))?;
        assert_eq!(center(&mut renderer)?, [0, 255, 0, 255]);
        install("float4 effect_fragment() : SV_Target { return oops; }")?;
        assert_eq!(
            center(&mut renderer)?,
            [0, 255, 0, 255],
            "a replacement that does not compile keeps the last good pipeline"
        );
        Ok(())
    }

    use crate::directx_renderer::effect_layer_tests::{
        install_layer_effects, layer_effect, stamped_element,
    };

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_content_effect_draws_its_element_in_its_place_and_cross_fades_with_it() -> Result<()>
    {
        install_layer_effects()?;
        let content_mask = mask(64., 64.);
        let scene = |draws: Vec<VnEffectDraw>| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0x000000), content_mask));
            scene.vn_push_effect(VnEffectPaint {
                draws,
                content: true,
                content_mask,
            });
            scene.insert_primitive(quad(
                bounds(16., 16., 32., 32.),
                rgb(0x00ff00),
                content_mask,
            ));
            scene.insert_primitive(quad(bounds(0., 0., 8., 8.), rgb(0xffffff), content_mask));
            scene.vn_pop_isolation();
            scene.finish();
            scene
        };
        let swap = |opacity| VnEffectDraw {
            quad: layer_effect(
                effect_id::COUNT,
                bounds(16., 16., 32., 32.),
                opacity,
                EFFECT_FLAG_NEEDS_CONTENT,
            ),
            history: 0,
            textures: None,
        };
        let mut renderer = offscreen(64, 64)?;
        let image = renderer.render_to_image(
            &scene(vec![swap(1.)]),
            WindowBackgroundAppearance::Transparent,
        )?;
        assert_eq!(
            image.get_pixel(32, 32).0,
            [0, 0, 255, 255],
            "the shaded box"
        );
        assert_eq!(
            image.get_pixel(4, 4).0,
            [0, 0, 0, 255],
            "content outside the quad does not show"
        );

        let plain = VnEffectDraw {
            quad: layer_effect(
                effect_id::CONTENT,
                bounds(0., 0., 64., 64.),
                0.5,
                EFFECT_FLAG_NEEDS_CONTENT,
            ),
            history: 0,
            textures: None,
        };
        let image = renderer.render_to_image(
            &scene(vec![plain, swap(0.5)]),
            WindowBackgroundAppearance::Transparent,
        )?;
        let shaded = image.get_pixel(32, 32).0;
        close_channel(shaded[1], 64);
        close_channel(shaded[2], 128);
        let corner = image.get_pixel(4, 4).0;
        close_channel(corner[0], 128);
        close_channel(corner[3], 255);
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_history_steps_at_most_at_the_step_rate_and_starts_over() -> Result<()> {
        install_layer_effects()?;
        let content_mask = mask(64., 64.);
        let scene = |rect: Bounds<ScaledPixels>, time: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(bounds(0., 0., 64., 64.), rgb(0x000000), content_mask));
            scene.vn_push_effect(VnEffectPaint {
                draws: vec![VnEffectDraw {
                    quad: EffectQuad {
                        time,
                        ..layer_effect(effect_id::COUNT + 1, rect, 1., EFFECT_FLAG_HISTORY)
                    },
                    history: 7,
                    textures: None,
                }],
                content: false,
                content_mask,
            });
            scene.vn_pop_isolation();
            scene.finish();
            scene
        };
        let mut renderer = offscreen(64, 64)?;
        let mut shows = |scene: Scene, red: u8| -> Result<()> {
            let image =
                renderer.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
            assert_eq!(image.get_pixel(8, 8).0, [0, 0, 0, 255], "outside the quad");
            let center = image.get_pixel(32, 32).0;
            close_channel(center[0], red);
            close_channel(center[3], 255);
            Ok(())
        };
        let rect = bounds(16., 16., 32., 32.);
        shows(scene(rect, 0.), 0)?;
        shows(scene(rect, 1.), 64)?;
        shows(scene(rect, 1.001), 128)?;
        shows(scene(rect, 1.002), 128)?;
        shows(scene(bounds(16., 16., 30., 32.), 2.), 0)?;
        renderer.render_to_image(&Scene::default(), WindowBackgroundAppearance::Transparent)?;
        assert!(renderer.histories.is_empty(), "a frame without it frees it");
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_content_effect_samples_its_own_images() -> Result<()> {
        install_layer_effects()?;
        let mut renderer = offscreen(64, 64)?;
        let transparent = WindowBackgroundAppearance::Transparent;
        let image = renderer.render_to_image(&stamped_element(true), transparent)?;
        assert_eq!(
            image.get_pixel(24, 32).0,
            [255, 255, 0, 255],
            "the first draw's"
        );
        assert_eq!(
            image.get_pixel(40, 32).0,
            [255, 0, 255, 255],
            "the second draw's"
        );
        let image = renderer.render_to_image(&stamped_element(false), transparent)?;
        assert_eq!(image.get_pixel(32, 32).0, [0, 0, 0, 255], "none bound");
        Ok(())
    }

    fn draw_repeatedly(renderer: &mut Renderer, scene: &Scene, frames: u32) -> Result<()> {
        for _ in 0..frames {
            renderer.render_to_image(scene, WindowBackgroundAppearance::Transparent)?;
        }
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_backdrop_blur_region_matches_whole_window_blur() -> Result<()> {
        // A blur rect whose kernel reach stays inside the window takes the
        // region-limited path; one covering the window takes the full path.
        // Both must agree with a whole-window reference inside the rect.
        let content_mask = mask(256., 256.);
        let scene = |rect: Bounds<ScaledPixels>| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(
                bounds(0., 0., 256., 256.),
                rgb(0x000000),
                content_mask,
            ));
            for index in 0..8 {
                let x = 16. + index as f32 * 28.;
                scene.insert_primitive(quad(bounds(x, 0., 12., 256.), rgb(0xffffff), content_mask));
            }
            scene.insert_primitive(BackdropBlurRect {
                bounds: rect,
                content_mask,
                blur_radius: ScaledPixels(6.),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let small = bounds(96., 96., 64., 64.);
        let scene = scene(small);
        let levels = scene.backdrop_blur_rects[0].effective_kernel_levels() as usize;
        assert!(levels > 0, "the fixture must blur");
        assert!(
            intersect(
                round_out(&small, backdrop_blur_reach(levels)),
                full_rect(256, 256)
            ) != full_rect(256, 256),
            "the fixture must exercise the region-limited path"
        );
        let mut limited = offscreen(256, 256)?;
        let limited_image =
            limited.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        FULL_WINDOW_BACKDROP.with(|full| full.set(true));
        let mut reference = offscreen(256, 256)?;
        let reference_image =
            reference.render_to_image(&scene, WindowBackgroundAppearance::Transparent);
        FULL_WINDOW_BACKDROP.with(|full| full.set(false));
        let reference_image = reference_image?;
        for y in 96..160 {
            for x in 96..160 {
                let a = limited_image.get_pixel(x, y).0;
                let b = reference_image.get_pixel(x, y).0;
                for channel in 0..4 {
                    close_channel(a[channel], b[channel]);
                }
            }
        }
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_bounded_effect_snapshots_its_reach_and_a_mixed_group_the_window() -> Result<()> {
        let content_mask = mask(256., 256.);
        let frost = |rect: Bounds<ScaledPixels>, reach: Option<f32>| EffectQuad {
            effect_id: effect_id::FROST,
            bounds: rect,
            content_mask,
            params: EffectQuad::params_from(&[1., 6., 0., 0., 1., 1., 1., 0.]),
            opacity: 1.,
            backdrop_blur_radius: ScaledPixels(6.),
            scale: 1.,
            flags: EFFECT_FLAG_NEEDS_BACKDROP | reach.map_or(0, |_| EFFECT_FLAG_BACKDROP_REACH),
            backdrop_reach: ScaledPixels(reach.unwrap_or(0.)),
            ..Default::default()
        };
        let scene = |effects: &[EffectQuad]| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(
                bounds(0., 0., 256., 256.),
                rgb(0x000000),
                content_mask,
            ));
            for index in 0..8 {
                let x = 16. + index as f32 * 28.;
                scene.insert_primitive(quad(bounds(x, 0., 12., 256.), rgb(0xffffff), content_mask));
            }
            for effect in effects {
                scene.insert_primitive(*effect);
            }
            scene.finish();
            scene
        };
        let small = bounds(96., 96., 64., 64.);
        let bounded = scene(&[frost(small, Some(10.))]);
        let levels = bounded.effect_quads[0].effective_kernel_levels() as usize;

        SNAPSHOT_REGIONS.with_borrow_mut(Vec::clear);
        let limited = offscreen(256, 256)?
            .render_to_image(&bounded, WindowBackgroundAppearance::Transparent)?;
        assert_eq!(
            SNAPSHOT_REGIONS.take(),
            [round_out(&small, 10 + backdrop_blur_reach(levels))],
            "the quad grown by its reach and the kernel's"
        );
        FULL_WINDOW_BACKDROP.with(|full| full.set(true));
        let reference = offscreen(256, 256).and_then(|mut renderer| {
            renderer.render_to_image(&bounded, WindowBackgroundAppearance::Transparent)
        });
        FULL_WINDOW_BACKDROP.with(|full| full.set(false));
        let reference = reference?;
        for y in 96..160 {
            for x in 96..160 {
                let (a, b) = (limited.get_pixel(x, y).0, reference.get_pixel(x, y).0);
                for channel in 0..4 {
                    close_channel(a[channel], b[channel]);
                }
            }
        }

        let mixed = scene(&[
            frost(small, Some(10.)),
            frost(bounds(8., 8., 32., 32.), None),
        ]);
        SNAPSHOT_REGIONS.with_borrow_mut(Vec::clear);
        offscreen(256, 256)?.render_to_image(&mixed, WindowBackgroundAppearance::Transparent)?;
        assert_eq!(
            SNAPSHOT_REGIONS.take(),
            [full_rect(256, 256)],
            "one group, and an unbounded quad in it makes it whole"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_underlays_lie_under_backdrops_and_readers_write_back_the_page_alone() -> Result<()> {
        use gpui::underlay_test_scene::{self as underlays, Reader, SIDE, Sources};
        let transparent = WindowBackgroundAppearance::Transparent;
        for reader in [Reader::BlurRect, Reader::Frost] {
            let mut renderer = offscreen(SIDE, SIDE)?;
            let scene =
                |renderer: &Renderer, sources| underlays::scene(&*renderer.atlas, reader, sources);
            let page = renderer.render_to_image(&scene(&renderer, Sources::None)?, transparent)?;
            UNDERLAY_REGIONS.with_borrow_mut(Vec::clear);
            let unpictured =
                renderer.render_to_image(&scene(&renderer, Sources::Unpictured)?, transparent)?;
            assert!(
                unpictured == page
                    && UNDERLAY_REGIONS.take().is_empty()
                    && renderer.underlaid.is_none(),
                "{reader:?}: no picture, no pass, no texture, the same bytes"
            );
            for sources in [Sources::One, Sources::Two] {
                SNAPSHOT_REGIONS.with_borrow_mut(Vec::clear);
                UNDERLAY_REGIONS.with_borrow_mut(Vec::clear);
                let image = renderer.render_to_image(&scene(&renderer, sources)?, transparent)?;
                underlays::check(&image, &page, sources)
                    .with_context(|| format!("{reader:?} over {sources:?}"))?;
                let snapshots = SNAPSHOT_REGIONS.take();
                assert_eq!(
                    UNDERLAY_REGIONS.take(),
                    snapshots,
                    "{reader:?}: each snapshot composites the sources in its own region"
                );
                if reader == Reader::BlurRect {
                    assert!(
                        snapshots.iter().all(|r| *r != full_rect(SIDE, SIDE)),
                        "blur rects are bounded"
                    );
                }
            }
            let plain = scene(&renderer, Sources::None)?;
            draw_repeatedly(&mut renderer, &plain, 1)?;
            assert!(
                renderer.underlaid.is_none(),
                "a frame without sources lets the copy go"
            );
        }
        Ok(())
    }

    /// `[SkBackdropLinear]` passing its backdrop through, from
    /// `effects/test/pass_linear.hlsl` (`bun run shaders`).
    fn install_pass_linear() -> Result<()> {
        reload_app_effects(
            AppEffects::new(
                "test",
                include_str!("../../effects/test/effects.json"),
                [(
                    "pass_linear.hlsl".to_string(),
                    include_str!("../../effects/test/pass_linear.hlsl").to_string(),
                )],
            )
            .map_err(anyhow::Error::msg)?,
        );
        Ok(())
    }

    const PASS_SIDE: u32 = 32;

    /// A pass-through over the whole window but its two-pixel border:
    /// `pass-linear` or a `frost(0)`, blurred to `radius`.
    fn pass_through(linear: bool, radius: f32) -> EffectQuad {
        let side = PASS_SIDE as f32;
        let mut quad = EffectQuad {
            effect_id: if linear {
                effect_id::COUNT
            } else {
                effect_id::FROST
            },
            bounds: bounds(2., 2., side - 4., side - 4.),
            content_mask: mask(side, side),
            params: if linear {
                EffectQuad::params_from(&[radius])
            } else {
                EffectQuad::params_from(&[0., radius, 0., 0., 1., 1., 1., 0.])
            },
            opacity: 1.,
            backdrop_blur_radius: ScaledPixels(radius),
            scale: 1.,
            flags: EFFECT_FLAG_NEEDS_BACKDROP,
            ..Default::default()
        };
        if linear {
            quad.flags |= EFFECT_FLAG_BACKDROP_LINEAR;
        }
        quad
    }

    /// The window filled from an HDR tile of `texel(x, y)` (straight RGBA).
    fn hdr_page(
        renderer: &Renderer,
        id: u32,
        texel: impl Fn(u32, u32) -> [f32; 4],
        effect: Option<EffectQuad>,
    ) -> Result<Scene> {
        use gpui::hdr_test_scene::f32_to_half;
        let side = PASS_SIDE as f32;
        let bytes: Vec<u8> = (0..PASS_SIDE * PASS_SIDE)
            .flat_map(|i| texel(i % PASS_SIDE, i / PASS_SIDE))
            .flat_map(|value| f32_to_half(value).to_le_bytes())
            .collect();
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(0x4d52_1310 + id as usize),
            frame_index: 0,
        });
        let tile = renderer
            .atlas
            .write_hdr_bytes(
                &key,
                size(
                    DevicePixels(PASS_SIDE as i32),
                    DevicePixels(PASS_SIDE as i32),
                ),
                &bytes,
            )?
            .context("the HDR page tile was not allocated")?;
        let mut scene = Scene::default();
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: f32::to_bits(16.0),
            tile,
            grayscale: false.into(),
            opacity: 1.,
            bounds: bounds(0., 0., side, side),
            content_mask: mask(side, side),
            corner_radii: Corners::default(),
            transformation: TransformationMatrix::unit(),
            tint: Hsla::transparent_black(),
            corner_shapes: CornerShapes::default(),
        });
        if let Some(effect) = effect {
            scene.insert_primitive(effect);
        }
        scene.finish();
        Ok(scene)
    }

    /// The HDR scene target after drawing `scene`, as f32 RGBA.
    fn render_hdr_scene(renderer: &mut Renderer, scene: &Scene) -> Result<Vec<f32>> {
        renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: 2.5,
            content_headroom: 16.0,
        }));
        renderer.apply_hdr_output()?;
        let output = Target::new_in(&renderer.gpu, HDR_FORMAT, PASS_SIDE, PASS_SIDE, 1)?;
        let mut uploads = UploadPool::default();
        uploads.begin(renderer.gpu.completed_value(), 0)?;
        renderer.render(
            scene,
            WindowBackgroundAppearance::Opaque,
            output,
            true,
            &mut uploads,
        )?;
        uploads.finish();
        let encoded = renderer
            .hdr_scene
            .clone()
            .context("the HDR scene target was not made")?;
        Ok(renderer
            .read_target(encoded)?
            .chunks_exact(2)
            .map(|half| half_to_f32(u16::from_le_bytes([half[0], half[1]])))
            .collect())
    }

    /// Linear light from 0 to 12 times SDR white, a quarter of it translucent.
    fn hdr_ramp(x: u32, y: u32) -> [f32; 4] {
        let at = (y * PASS_SIDE + x) as f32 / (PASS_SIDE * PASS_SIDE) as f32;
        let value = 12.0 * at * at;
        let alpha = if y % 4 == 0 { 0.5 } else { 1.0 };
        [value, value * 0.5, (12.0 - value) * 0.25, alpha]
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_backdrop_pass_through_keeps_hdr_values_in_linear_light_and_in_the_frame() -> Result<()>
    {
        install_pass_linear()?;
        let mut renderer = offscreen(PASS_SIDE, PASS_SIDE)?;
        let page = hdr_page(&renderer, 0, hdr_ramp, None)?;
        let expected = render_hdr_scene(&mut renderer, &page)?;
        assert!(
            expected.iter().any(|&value| value > 2.0),
            "the fixture holds HDR values"
        );
        for linear in [true, false] {
            let scene = hdr_page(&renderer, 0, hdr_ramp, Some(pass_through(linear, 0.)))?;
            let shown = render_hdr_scene(&mut renderer, &scene)?;
            let different = shown
                .iter()
                .zip(&expected)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(
                different.is_none(),
                "linear {linear}: pixel {} is {:?}, the page {:?}",
                different.unwrap_or(0) / 4,
                &shown[different.unwrap_or(0) / 4 * 4..][..4],
                &expected[different.unwrap_or(0) / 4 * 4..][..4]
            );
        }

        let flat = |_, _| [8.0, 2.0, 0.5, 1.0];
        let at = ((PASS_SIDE / 2 * PASS_SIDE + PASS_SIDE / 2) * 4) as usize;
        let page = hdr_page(&renderer, 1, flat, None)?;
        let page = render_hdr_scene(&mut renderer, &page)?;
        let page = &page[at..at + 4];
        assert!(page[0] > 2.0, "the flat page is HDR: {page:?}");
        for linear in [true, false] {
            let scene = hdr_page(&renderer, 1, flat, Some(pass_through(linear, 8.)))?;
            let shown = render_hdr_scene(&mut renderer, &scene)?;
            for channel in 0..4 {
                assert!(
                    (shown[at + channel] - page[channel]).abs() <= page[channel] * 2e-3,
                    "linear {linear}: blurred {:?}, the flat page {page:?}",
                    &shown[at..at + 4]
                );
            }
        }
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_linear_backdrop_blurs_light_and_passes_sdr_through_unchanged() -> Result<()> {
        install_pass_linear()?;
        let side = PASS_SIDE as f32;
        let content_mask = mask(side, side);
        let scene = |effect: Option<EffectQuad>| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(
                bounds(0., 0., side, side),
                rgb(0x000000),
                content_mask,
            ));
            scene.insert_primitive(quad(
                bounds(side / 2., 0., side / 2., side),
                rgb(0xffffff),
                content_mask,
            ));
            scene.insert_primitive(quad(bounds(4., 4., 6., 6.), rgba(0x3a7fd480), content_mask));
            if let Some(effect) = effect {
                scene.insert_primitive(effect);
            }
            scene.finish();
            scene
        };
        let transparent = WindowBackgroundAppearance::Transparent;
        let mut renderer = offscreen(PASS_SIDE, PASS_SIDE)?;
        let page = renderer.render_to_image(&scene(None), transparent)?;
        for linear in [true, false] {
            let image =
                renderer.render_to_image(&scene(Some(pass_through(linear, 0.))), transparent)?;
            assert!(
                image == page,
                "linear {linear}: an SDR pass-through is exact"
            );
        }
        // Across the edge between black and white, light averages to half of
        // white, sRGB code 188; the codes themselves average to 128.
        let edge = |linear| -> Result<u32> {
            let mut renderer = offscreen(PASS_SIDE, PASS_SIDE)?;
            let image =
                renderer.render_to_image(&scene(Some(pass_through(linear, 12.))), transparent)?;
            let y = PASS_SIDE / 2 + 8;
            let code = |x| u32::from(image.get_pixel(x, y).0[0]);
            Ok((code(PASS_SIDE / 2 - 1) + code(PASS_SIDE / 2)) / 2)
        };
        let (light, codes) = (edge(true)?, edge(false)?);
        assert!(
            (176..=200).contains(&light) && (116..=140).contains(&codes),
            "the edge of a blurred black and white page: {light} in linear light, {codes} in codes"
        );
        Ok(())
    }
    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_upload_pools_reuse_completed_resources_and_refresh_pixels() -> Result<()> {
        let mut renderer = offscreen(32, 32)?;
        let content_mask = mask(32., 32.);
        let target = Target::new_in(&renderer.gpu, FORMAT, 32, 32, 1)?;
        let mut identities: [Option<ID3D12Resource>; BUFFERS] = std::array::from_fn(|_| None);
        let mut guarded = UploadPool::default();
        assert!(
            guarded.begin(0, 1).is_err(),
            "unfinished frame uploads must not be reset"
        );
        for (frame, color) in [0xff0000, 0x00ff00, 0x0000ff, 0x0000ff, 0xff0000, 0x00ff00]
            .into_iter()
            .enumerate()
        {
            let slot = frame % BUFFERS;
            let previous = renderer.fences[slot];
            renderer.gpu.wait_for(previous)?;
            let mut uploads = std::mem::take(&mut renderer.uploads[slot]);
            uploads.begin(renderer.gpu.completed_value(), previous)?;
            let mut scene = Scene::default();
            scene.insert_primitive(quad(bounds(0., 0., 32., 32.), rgb(color), content_mask));
            let x = if frame < BUFFERS { 8.25 } else { 12.25 };
            let mut path = PathBuilder::fill();
            path.move_to(point(px(x), px(8.25)));
            path.line_to(point(px(x + 16.), px(8.25)));
            path.line_to(point(px(x), px(24.25)));
            path.close();
            scene.insert_primitive(PaintedPath::new(
                path.build()?,
                1.,
                ContentMask::rect(Bounds::new(point(px(0.), px(0.)), size(px(32.), px(32.)))),
                rgb(0xffffff).into(),
            ));
            scene.finish();
            let fence = renderer.render(
                &scene,
                WindowBackgroundAppearance::Transparent,
                target.clone(),
                false,
                &mut uploads,
            )?;
            uploads.finish();
            assert!(
                uploads.cursor >= 5 * 256,
                "globals, quads and the path streams must use the pool"
            );
            let resource = &uploads.buffer.as_ref().unwrap().resource;
            if let Some(previous) = &identities[slot] {
                assert_eq!(
                    previous.as_raw(),
                    resource.as_raw(),
                    "a completed slot must reuse its existing COM resource"
                );
            } else {
                identities[slot] = Some(resource.clone());
            }
            renderer.uploads[slot] = uploads;
            renderer.fences[slot] = fence;
            let image = renderer.capture_target(target.clone())?;
            let expected = [
                ((color >> 16) & 255) as u8,
                ((color >> 8) & 255) as u8,
                (color & 255) as u8,
                255,
            ];
            assert_eq!(
                image.get_pixel(1, 1).0,
                expected,
                "reused quad uploads must contain the current frame's color"
            );
            assert_eq!(image.get_pixel(16, 12).0, [255; 4]);
            assert_eq!(
                image.get_pixel(10, 10).0,
                if frame < BUFFERS { [255; 4] } else { expected },
                "reused path uploads must contain the current frame's vertices"
            );
        }
        drop(identities);
        for slot in 0..BUFFERS {
            let previous = renderer.fences[slot];
            renderer.gpu.wait_for(previous)?;
            let mut uploads = std::mem::take(&mut renderer.uploads[slot]);
            uploads.begin(renderer.gpu.completed_value(), previous)?;
            let fence = renderer.render(
                &Scene::default(),
                WindowBackgroundAppearance::Transparent,
                target.clone(),
                false,
                &mut uploads,
            )?;
            uploads.finish();
            assert_eq!(
                uploads.cursor,
                2 * 256,
                "an empty scene uploads only globals and the dummy binding"
            );
            renderer.uploads[slot] = uploads;
            renderer.fences[slot] = fence;
        }
        renderer.gpu.wait_idle()?;
        assert_eq!(renderer.capture_target(target)?.get_pixel(16, 12).0, [0; 4]);
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_upload_pool_grows_within_a_frame_and_shrinks_when_sparse() -> Result<()> {
        let renderer = offscreen(8, 8)?;
        let retained = Retained::default();
        let mut pool = UploadPool::default();
        pool.begin(0, 0)?;
        let small = pool.write(&renderer.gpu, &retained, &[1u8; 16])?;
        let large_data = vec![7u8; 4 * MIN_UPLOAD_CAPACITY as usize];
        let large = pool.write(&renderer.gpu, &retained, &large_data)?;
        assert_ne!(small, large);
        let grown = pool.buffer.as_ref().unwrap().capacity;
        assert!(grown >= 4 * MIN_UPLOAD_CAPACITY);
        assert_eq!(
            retained.lock().unwrap().len(),
            2,
            "the outgrown buffer must stay alive until the frame's fence"
        );
        unsafe {
            let mapped = pool.buffer.as_ref().unwrap().mapped;
            assert_eq!(*mapped, 7);
            assert_eq!(*mapped.add(large_data.len() - 1), 7);
        }
        pool.finish();
        for frame in 0..UPLOAD_SHRINK_FRAMES {
            assert!(pool.buffer.is_some(), "shrunk after {frame} sparse frames");
            pool.begin(0, 0)?;
            pool.write(&renderer.gpu, &retained, &[0u8; 64])?;
            pool.finish();
        }
        assert!(pool.buffer.is_none(), "a sparse buffer must be released");
        assert_eq!(pool.capacity_hint, MIN_UPLOAD_CAPACITY);
        pool.begin(0, 0)?;
        pool.write(&renderer.gpu, &retained, &[0u8; 64])?;
        assert_eq!(pool.buffer.as_ref().unwrap().capacity, MIN_UPLOAD_CAPACITY);
        Ok(())
    }

    #[::core::prelude::v1::test]
    #[ignore = "requires a native D3D12 hardware adapter; run explicitly for renderer qualification"]
    fn native_corner_shapes_match_the_wgpu_renderer() -> Result<()> {
        use gpui::corner_shape_fixture::{SIZE, expectations, scene};
        let scene = scene();
        let native = offscreen(SIZE.0, SIZE.1)?
            .render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
        let wgpu = gpui_wgpu::WgpuHeadlessRenderer::new()?.render_scene_to_image(
            &scene,
            size(DevicePixels(SIZE.0 as i32), DevicePixels(SIZE.1 as i32)),
        )?;
        for (x, y, expected, what) in expectations() {
            let actual = native.get_pixel(x, y).0;
            assert!(
                actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 2),
                "{what}: ({x}, {y}) is {actual:?}, expected {expected:?}"
            );
        }
        let largest = native
            .as_raw()
            .iter()
            .zip(wgpu.as_raw())
            .map(|(native, wgpu)| native.abs_diff(*wgpu))
            .max()
            .unwrap_or_default();
        assert!(
            largest <= 1,
            "wgpu must match D3D12 within 1/255, largest {largest}"
        );
        Ok(())
    }
}
