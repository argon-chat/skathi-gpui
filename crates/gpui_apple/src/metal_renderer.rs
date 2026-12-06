mod backdrop;
mod edr;
mod presented;
mod vn_effect;
mod vn_layer;

use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block2::RcBlock;
use gpui::{
    AtlasTextureId, Bounds, ContentMask, DevicePixels, EffectQuad, HdrOutput, PaintSurface,
    PrimitiveBatch, ScaledPixels, Scene, Size, VnBatch, point, size,
};
use image::RgbaImage;
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CGSize};
use objc2_core_graphics::{
    CGColorSpace, kCGColorSpaceDisplayP3, kCGColorSpaceExtendedDisplayP3, kCGColorSpaceExtendedSRGB,
};
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSRange, NSString};
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLColorWriteMask,
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLDrawable, MTLGPUFamily, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
// vue-native: ungated, `render_to_image` reads back offscreen.
use objc2_metal::{MTLBlitCommandEncoder, MTLOrigin, MTLRegion, MTLSize};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

use std::sync::{
    Weak,
    atomic::{AtomicBool, Ordering},
};
use std::{cell::Cell, mem, mem::MaybeUninit, ops::Range, ptr, slice, sync::Arc};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer)
        }
    }
}

enum DisplayLinkMode {
    Detached,
    Attached {
        drawable: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    },
}

pub struct MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    display_link_mode: DisplayLinkMode,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Kept for the backdrop pipelines, built on the first frame that needs them.
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    backdrop: backdrop::BackdropState,
    vn_layers: vn_layer::VnLayerState,
    /// Whether this renderer turned the layer's `framebufferOnly` off, so a
    /// backdrop can copy from the drawable; restored with the scratch targets.
    framebuffer_only_lifted: bool,
    unit_vertices: Retained<ProtocolObject<dyn MTLBuffer>>,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// vue-native: presents made while present feedback was wanted.
    presents: u64,
    /// vue-native: those whose outcome has not been reported yet.
    presented: Arc<Mutex<presented::Presents>>,
    /// vue-native: when the display link's drawable for this frame is to reach the screen.
    frame_target: Option<u64>,
    submitted_target: Option<u64>,
    drawable_ready: Option<(Size<DevicePixels>, Weak<AtomicBool>)>,
    /// vue-native: the screen's refresh interval, in nanoseconds.
    refresh_ns: u64,
    /// vue-native: the format the pipelines draw, the layer's (`BGRA8Unorm`, or `RGBA16Float`
    /// in EDR) or that of a drawable handed out before the layer switched.
    target_format: MTLPixelFormat,
    /// vue-native: the pipelines of the other format, kept for the frames around a switch.
    spare_pipelines: Option<(MTLPixelFormat, FramePipelines)>,
    /// vue-native: in EDR, the colour space the layer had before, restored when it leaves.
    sdr_color_space: Option<Option<Retained<CGColorSpace>>>,
    use_display_p3: bool,
    /// vue-native: in EDR, the `content_headroom` the window asked for.
    edr_headroom: Option<f32>,
    /// vue-native: `Window::vn_set_live_headroom`, the bound of an EDR frame.
    live_headroom: Option<f32>,
    /// vue-native: holds an EDR frame at its light limit ([`Self::bound_edr_light`]).
    light_limit_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        let mut renderer =
            Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)?;
        renderer.use_display_p3 = use_display_p3;
        Ok(renderer)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        // Allow texture reading for visual tests and UI automation screenshots
        // (captures without ScreenCaptureKit). Only debug builds pay the
        // presentation cost, even when `test-support` is compiled in.
        #[cfg(all(feature = "test-support", debug_assertions))]
        layer.setFramebufferOnly(false);
        layer.setAllowsNextDrawableTimeout(false);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        fn to_float2_bits(point: gpui::Point<f32>) -> u64 {
            let mut output = point.y.to_bits() as u64;
            output <<= 32;
            output |= point.x.to_bits() as u64;
            output
        }

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Apple GPU families support memoryless textures, which can significantly reduce
        // memory usage by keeping render targets in on-chip tile memory instead of
        // allocating backing store in system memory.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let unit_vertices = [
            to_float2_bits(point(0., 0.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(1., 1.)),
        ];
        // SAFETY: Metal copies the live array using its exact byte length.
        let unit_vertices = unsafe {
            device.newBufferWithBytes_length_options(
                ptr::NonNull::from(&unit_vertices).cast(),
                mem::size_of_val(&unit_vertices),
                if is_unified_memory {
                    MTLResourceOptions::StorageModeShared
                        | MTLResourceOptions::CPUCacheModeWriteCombined
                } else {
                    MTLResourceOptions::StorageModeManaged
                },
            )
        }
        .context("allocating unit vertex buffer")?;

        let FramePipelines {
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
        } = FramePipelines::new(&device, &library, MTLPixelFormat::BGRA8Unorm)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        if layer.is_some() {
            struct Kept(
                #[allow(dead_code)] Retained<ProtocolObject<dyn MTLDevice>>,
                #[allow(dead_code)] Retained<ProtocolObject<dyn MTLCommandQueue>>,
            );
            // SAFETY: Metal devices and command queues are thread-safe.
            unsafe impl Send for Kept {}
            unsafe impl Sync for Kept {}
            gpui::publish_renderer_metal_device(
                Retained::as_ptr(&device).cast_mut().cast(),
                Retained::as_ptr(&command_queue).cast_mut().cast(),
                Arc::new(Kept(device.clone(), command_queue.clone())),
            );
        }
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        #[expect(
            clippy::arc_with_non_send_sync,
            reason = "PlatformWindow::sprite_atlas requires Arc, not Send or Sync"
        )]
        let sprite_atlas = Arc::new(MetalAtlas::new(
            device.clone(),
            command_queue.clone(),
            supports_shared_storage,
        ));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, ptr::NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        let mut renderer = Self {
            device,
            layer,
            presents_with_transaction: false,
            display_link_mode: DisplayLinkMode::Detached,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            library,
            backdrop: backdrop::BackdropState::default(),
            vn_layers: vn_layer::VnLayerState::default(),
            framebuffer_only_lifted: false,
            unit_vertices,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            headless_render_target: None,
            presents: 0,
            presented: Arc::default(),
            frame_target: None,
            submitted_target: None,
            drawable_ready: None,
            refresh_ns: 16_666_667,
            target_format: MTLPixelFormat::BGRA8Unorm,
            spare_pipelines: None,
            sdr_color_space: None,
            use_display_p3: false,
            edr_headroom: None,
            live_headroom: None,
            light_limit_pipeline: None,
        };
        renderer.warm_backdrop();
        Ok(renderer)
    }

    /// vue-native: draws in half float into an extended-range layer while
    /// `output` is set. The scene stays sRGB-encoded, so SDR content keeps its
    /// values and 1.0 stays SDR white, and the layer is tagged with what it
    /// holds: extended sRGB, or extended Display P3 for a window that asked
    /// for Display P3. Leaving EDR restores the colour space the layer had.
    /// `HdrOutput::sdr_white` does not apply: EDR is relative to SDR white. A
    /// call that only changes `content_headroom` retags the layer.
    pub fn set_hdr_output(&mut self, output: Option<HdrOutput>) -> bool {
        let format = if output.is_some() {
            MTLPixelFormat::RGBA16Float
        } else {
            MTLPixelFormat::BGRA8Unorm
        };
        if let Err(error) = self.use_format(format) {
            log::error!("HDR output is unavailable: {error:#}");
            return false;
        }
        self.edr_headroom = output.map(|output| output.content_headroom);
        let Some(layer) = &self.layer else {
            return true;
        };
        match (output.is_some(), self.sdr_color_space.is_some()) {
            (true, false) => {
                self.sdr_color_space = Some(layer.colorspace());
                layer.setPixelFormat(format);
                layer.setColorspace(edr_color_space(self.use_display_p3).as_deref());
            }
            (false, true) => {
                layer.setPixelFormat(format);
                layer.setColorspace(self.sdr_color_space.take().flatten().as_deref());
            }
            _ => {}
        }
        edr::request(
            layer,
            output.map(|output| output.content_headroom),
            edr::EdrApi::of(layer),
        );
        true
    }

    /// vue-native: while the layer is in EDR, no channel of a frame is brighter than `headroom`,
    /// in units of SDR white: the display's current headroom. `None` bounds it by the headroom
    /// the window asked for.
    pub fn vn_set_live_headroom(&mut self, headroom: Option<f32>) {
        self.live_headroom = headroom;
    }

    /// vue-native: in EDR, holds every channel of `texture` at the live headroom, or the headroom
    /// the window asked for before one is known, as the other backends' HDR output pass does: one
    /// draw whose blending keeps the smaller of the pixel and the limit. It bounds the value as
    /// stored, premultiplied by alpha on a transparent window.
    fn bound_edr_light(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        texture: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<()> {
        let Some(asked) = self.edr_headroom else {
            return Ok(());
        };
        if texture.pixelFormat() != MTLPixelFormat::RGBA16Float {
            return Ok(());
        }
        let headroom = self.live_headroom.unwrap_or(asked);
        let limit = gpui::vn_srgb_encode(if headroom.is_finite() {
            headroom.max(1.0)
        } else {
            1.0
        });
        if self.light_limit_pipeline.is_none() {
            self.light_limit_pipeline = Some(build_light_limit_pipeline_state(
                &self.device,
                &self.library,
            )?);
        }
        let pipeline = self
            .light_limit_pipeline
            .as_ref()
            .context("light limit pipeline missing")?;
        let encoder = backdrop::render_pass(command_buffer, texture, MTLLoadAction::Load)?;
        encoder.setRenderPipelineState(pipeline);
        // SAFETY: the limit is one float, the fragment function's only buffer, and the strip is
        // the four vertices the vertex stage derives.
        unsafe {
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&limit).cast(),
                mem::size_of_val(&limit),
                0,
            );
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::TriangleStrip, 0, 4);
        }
        encoder.endEncoding();
        Ok(())
    }

    /// vue-native: builds or swaps in the pipelines for `format`. Scratch
    /// targets of the other format are dropped.
    fn use_format(&mut self, format: MTLPixelFormat) -> Result<()> {
        if format == self.target_format {
            return Ok(());
        }
        let pipelines = match self.spare_pipelines.take() {
            Some((spare, pipelines)) if spare == format => pipelines,
            _ => FramePipelines::new(&self.device, &self.library, format)?,
        };
        let previous = self.swap_pipelines(pipelines);
        self.spare_pipelines = Some((self.target_format, previous));
        self.target_format = format;
        self.backdrop = backdrop::BackdropState::default();
        self.warm_backdrop();
        self.vn_layers = vn_layer::VnLayerState::default();
        #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
        {
            self.headless_render_target = None;
        }
        Ok(())
    }

    fn swap_pipelines(&mut self, pipelines: FramePipelines) -> FramePipelines {
        FramePipelines {
            path_tiles_pipeline_state: mem::replace(
                &mut self.path_tiles_pipeline_state,
                pipelines.path_tiles_pipeline_state,
            ),
            shadows_pipeline_state: mem::replace(
                &mut self.shadows_pipeline_state,
                pipelines.shadows_pipeline_state,
            ),
            quads_pipeline_state: mem::replace(
                &mut self.quads_pipeline_state,
                pipelines.quads_pipeline_state,
            ),
            underlines_pipeline_state: mem::replace(
                &mut self.underlines_pipeline_state,
                pipelines.underlines_pipeline_state,
            ),
            monochrome_sprites_pipeline_state: mem::replace(
                &mut self.monochrome_sprites_pipeline_state,
                pipelines.monochrome_sprites_pipeline_state,
            ),
            polychrome_sprites_pipeline_state: mem::replace(
                &mut self.polychrome_sprites_pipeline_state,
                pipelines.polychrome_sprites_pipeline_state,
            ),
            native_views_pipeline_state: mem::replace(
                &mut self.native_views_pipeline_state,
                pipelines.native_views_pipeline_state,
            ),
            surfaces_pipeline_state: mem::replace(
                &mut self.surfaces_pipeline_state,
                pipelines.surfaces_pipeline_state,
            ),
        }
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    /// Draw the next frame into `drawable` instead of asking the layer for one.
    ///
    /// A `CAMetalDisplayLink` hands out each frame's drawable early enough for
    /// the frame to reach the display on time; `nextDrawable` would instead
    /// wait for the compositor to release one. Pass `None` once the frame is
    /// done, so a drawable the frame did not use goes back to the layer.
    ///
    /// Returns the drawable this replaces: after a frame, `Some` means the
    /// frame neither drew nor presented.
    ///
    /// This is a setter rather than a guard scoped to one frame because the
    /// window releases its lock on the renderer while GPUI draws.
    pub fn set_frame_drawable(
        &mut self,
        drawable: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    ) -> Option<Retained<ProtocolObject<dyn CAMetalDrawable>>> {
        self.frame_target = None;
        match &mut self.display_link_mode {
            DisplayLinkMode::Attached { drawable: current } => mem::replace(current, drawable),
            DisplayLinkMode::Detached => {
                // Only a live link hands out drawables, and a link is detached
                // only after it has been invalidated.
                debug_assert!(
                    drawable.is_none(),
                    "received a display link drawable while detached"
                );
                None
            }
        }
    }

    /// vue-native: the display link's `targetPresentationTimestamp` for the drawable last handed
    /// to [`Self::set_frame_drawable`].
    pub fn set_frame_target(&mut self, at: f64) {
        self.frame_target = (at.is_finite() && at > 0.).then(|| host_ns(at));
    }

    /// Takes the display link's target for the last submitted draw, in host-clock nanoseconds.
    pub fn take_frame_presentation_target(&mut self) -> Option<u64> {
        self.submitted_target.take()
    }

    /// Arms a one-shot transactional present. Dropping the token cancels the request.
    pub fn next_drawable_ready(&mut self, size: Size<DevicePixels>) -> Arc<AtomicBool> {
        let ready = Arc::new(AtomicBool::new(false));
        self.drawable_ready = Some((size, Arc::downgrade(&ready)));
        ready
    }

    fn signal_drawable_ready(
        &mut self,
        size: Size<DevicePixels>,
        command: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> bool {
        let Some((expected, ready)) = &self.drawable_ready else {
            return false;
        };
        let Some(ready) = ready.upgrade().filter(|r| !r.load(Ordering::Acquire)) else {
            self.drawable_ready = None;
            return false;
        };
        if *expected != size {
            return false;
        }
        let done = RcBlock::new(
            move |buffer: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal passes this command buffer to its own completion handler.
                if unsafe { buffer.as_ref() }.status()
                    == objc2_metal::MTLCommandBufferStatus::Completed
                {
                    ready.store(true, Ordering::Release);
                }
            },
        );
        // SAFETY: Metal copies the block, which owns its signal until completion.
        unsafe { command.addCompletedHandler(RcBlock::as_ptr(&done)) };
        true
    }

    /// vue-native: the refresh interval of the screen the layer is on.
    pub fn set_refresh_interval(&mut self, interval: std::time::Duration) {
        if !interval.is_zero() {
            self.refresh_ns = interval.as_nanos() as u64;
        }
    }

    /// Record whether a `CAMetalDisplayLink` drives the layer. While one
    /// does, frames are drawn only into the drawables it hands out.
    pub fn set_display_link_attached(&mut self, attached: bool) {
        self.frame_target = None;
        self.display_link_mode = if attached {
            DisplayLinkMode::Attached { drawable: None }
        } else {
            DisplayLinkMode::Detached
        };
    }

    pub fn is_display_link_attached(&self) -> bool {
        matches!(self.display_link_mode, DisplayLinkMode::Attached { .. })
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        self.submitted_target = None;
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        let (drawable, link_target) = match &mut self.display_link_mode {
            DisplayLinkMode::Attached { drawable } => {
                let Some(drawable) = drawable.take() else {
                    log::error!("skipped a frame drawn outside its display link's update");
                    return;
                };
                (drawable, self.frame_target.take())
            }
            DisplayLinkMode::Detached => {
                let Some(drawable) = layer.nextDrawable() else {
                    log::error!(
                        "failed to retrieve next drawable, drawable size: {:?}",
                        layer.drawableSize()
                    );
                    return;
                };
                (drawable, None)
            }
        };
        // A display link's drawable was sized when the link handed it out,
        // which can be before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );
        // vue-native: likewise its format, before a switch to or from EDR.
        if let Err(error) = self.use_format(texture.pixelFormat()) {
            log::error!("failed to render: {error:#}");
            return;
        }

        let command_buffer = match self.render_frame(scene, &drawable.texture(), viewport_size) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        let target = {
            let mut presented = self.presented.lock();
            match link_target {
                Some(target) => {
                    presented.anchor(target);
                    target
                }
                None => {
                    presented.transaction_target(host_ns(current_media_time()), self.refresh_ns)
                }
            }
        };
        self.report_present(&layer, &drawable, target);
        let reveal = self.signal_drawable_ready(viewport_size, &command_buffer);
        if reveal && !self.presents_with_transaction {
            layer.setPresentsWithTransaction(true);
        }
        if self.presents_with_transaction || reveal {
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }
        if reveal && !self.presents_with_transaction {
            layer.setPresentsWithTransaction(false);
        }
        self.submitted_target = link_target;
        scene.vn_submit_underlays();
    }

    /// vue-native: tells `gpui::present_feedback` when the drawable, aimed at `target`, reached
    /// the screen. The layer is the window's view's backing layer, so it names the window.
    fn report_present(
        &mut self,
        layer: &CAMetalLayer,
        drawable: &ProtocolObject<dyn CAMetalDrawable>,
        target: u64,
    ) {
        use gpui::present_feedback::{present_feedback_wanted, present_listener};
        let listener = present_listener().filter(|_| present_feedback_wanted());
        {
            let mut presented = self.presented.lock();
            presented.presenting(target, self.refresh_ns);
            if listener.is_some() {
                self.presents += 1;
                presented.queued(self.presents, target);
            }
        }
        let Some(listener) = listener else {
            return;
        };
        let window = ptr::from_ref(layer) as u64;
        let present = self.presents;
        listener.queued(window, present);
        let presented = self.presented.clone();
        type Shown = ptr::NonNull<ProtocolObject<dyn MTLDrawable>>;
        let handler = RcBlock::new(move |shown: Shown| {
            // SAFETY: Metal passes the drawable the handler was added to, alive for the call;
            // `presentedTime` is a CFTimeInterval getter (macOS 10.15.4+).
            let at: f64 = unsafe { objc2::msg_send![shown.as_ref(), presentedTime] };
            let at = if at > 0.0 { host_ns(at) } else { 0 };
            presented.lock().presented(present, at);
            report_outcomes(&presented, window);
        });
        // SAFETY: Metal copies the block and calls it once, after the drawable was shown or skipped.
        unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&handler)) };
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        )?;
        let effects = self.prepare_vn_effects(scene);
        let instance_bindings = write_instances(scene, effects.effect_quads(scene), &mut writer)
            .with_context(|| {
            format!(
                "writing instance data: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let mut surface_textures = Vec::new();
        let command_buffer = self.draw_primitives_to_texture(
            scene,
            &instance_bindings,
            &effects,
            &mut writer,
            texture,
            viewport_size,
            &mut surface_textures,
        )?;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures)) = frame_resources.take() {
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    // vue-native: ungated, see `gpui::Window::render_to_image`.
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // CAMetalDisplayLink owns the drawable, so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    // vue-native: ungated, `render_to_image` calls it.
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<RgbaImage> {
        let texture = self.render_offscreen_texture(scene, size)?;
        read_texture_to_image(&texture)
    }

    fn render_offscreen_texture(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_offscreen: {:?}", size);
        }

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(self.target_format);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        if let Some(error) = command_buffer.error() {
            anyhow::bail!("Metal offscreen render failed: {error}");
        }
        Ok(target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(self.target_format);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                texture_descriptor.setStorageMode(MTLStorageMode::Private);
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer = self.render_frame(scene, &target_texture, size)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(())
        })
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        effects: &vn_effect::VnEffectFrame,
        writer: &mut InstanceBufferWriter,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue
            .commandBuffer()
            .context("creating command buffer")?;
        let alpha = if self.opaque { 1. } else { 0. };
        let frame = self.prepare_frame_target(scene, texture);

        let layers = self.write_vn_layers(scene, writer)?;
        let draw = GroupDraw {
            scene,
            instances: instance_bindings,
            layers: layers.as_ref(),
            effects,
            viewport_size,
        };
        self.draw_vn_captures(&draw, &command_buffer, &frame, writer, surface_textures)?;
        self.draw_group(
            &draw,
            0,
            0,
            &command_buffer,
            &frame,
            Some(MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha,
            }),
            writer,
            surface_textures,
        )?;
        self.finish_vn_layers(scene);
        self.finish_vn_effects();
        self.finish_frame_target(&command_buffer, &frame)?;
        self.bound_edr_light(&command_buffer, texture)?;

        Ok(command_buffer)
    }

    /// One group's batches into `frame`, its isolated layers composited
    /// where they come (`Scene::vn_batches`); group 0 is the root. Ends every
    /// encoder it opens.
    fn draw_group(
        &mut self,
        draw: &GroupDraw<'_>,
        group: usize,
        depth: usize,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &backdrop::FrameTarget,
        clear: Option<MTLClearColor>,
        writer: &mut InstanceBufferWriter,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        let scene = draw.scene;
        let instance_bindings = draw.instances;
        let viewport_size = draw.viewport_size;
        let mut command_encoder =
            new_command_encoder_for_texture(command_buffer, &frame.texture, viewport_size, clear)?;

        for batch in scene.vn_batches(group) {
            let batch = match batch {
                VnBatch::Primitives(batch) => batch,
                VnBatch::Layers(range) => {
                    command_encoder.endEncoding();
                    for index in range {
                        self.draw_vn_layer(
                            draw,
                            index,
                            depth,
                            command_buffer,
                            frame,
                            writer,
                            surface_textures,
                        )?;
                    }
                    command_encoder = new_command_encoder_for_texture(
                        command_buffer,
                        &frame.texture,
                        viewport_size,
                        None,
                    )?;
                    continue;
                }
            };
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, viewport_size, &command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    self.draw_quads(range, instance_bindings, viewport_size, &command_encoder)
                }
                // A backdrop reads what has been drawn so far, so the pass
                // ends here and resumes after the composite.
                PrimitiveBatch::BackdropBlurRects(range) => {
                    if frame.backdrop && !range.is_empty() {
                        command_encoder = self.draw_backdrop_blur_rects(
                            draw,
                            command_buffer,
                            command_encoder,
                            frame,
                            range,
                        )?;
                    }
                }
                PrimitiveBatch::EffectQuads { effect_id, range } => {
                    let effect_quads = &scene.effect_quads[range.clone()];
                    match self.effect_pass(frame, effect_id, effect_quads) {
                        backdrop::EffectPass::Skip => {}
                        backdrop::EffectPass::Blended => self.draw_blended_effects(
                            effect_id,
                            effect_quads[0].texture_set(),
                            range,
                            &instance_bindings.effect_quads,
                            viewport_size,
                            &command_encoder,
                        ),
                        backdrop::EffectPass::Backdrop => {
                            command_encoder = self.draw_backdrop_effects(
                                draw,
                                command_buffer,
                                command_encoder,
                                frame,
                                effect_id,
                                range,
                            )?;
                        }
                    }
                }
                PrimitiveBatch::Paths(range) => self.draw_path_tiles(
                    instance_bindings.path_tile_range(range),
                    instance_bindings,
                    viewport_size,
                    &command_encoder,
                ),
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, viewport_size, &command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        viewport_size,
                        &command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        viewport_size,
                        &command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        instance_bindings,
                        viewport_size,
                        &command_encoder,
                        surface_textures,
                    ) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => self.draw_native_views(
                    range,
                    instance_bindings,
                    viewport_size,
                    &command_encoder,
                ),
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.endEncoding();
        Ok(())
    }

    fn draw_native_views(
        &self,
        native_views: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if native_views.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.native_views.buffer),
                instance_bindings.native_views.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                SurfaceInputIndex::ViewportSize as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                native_views.len(),
                native_views.start,
            );
        }
    }

    fn draw_path_tiles(
        &self,
        tiles: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if tiles.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.path_tiles_pipeline_state);
        // SAFETY: The tile range and the frame's curves and paints match the uploaded shader layouts and slots.
        // Metal retains the buffers, writer.finish publishes their writes, and viewport bytes are copied.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                PathTileInputIndex::ViewportSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_curves.buffer),
                instance_bindings.path_curves.offset,
                PathTileInputIndex::Curves as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                tiles.len(),
                tiles.start,
            );
        }
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
        // SAFETY: Six unit vertices and the scene's shadow range match the uploaded shader layouts and slots.
        // Metal retains the buffers, writer.finish publishes their writes, and viewport bytes are copied.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&self.unit_vertices),
                0,
                ShadowInputIndex::Vertices as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                ShadowInputIndex::ViewportSize as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::Triangle,
                0,
                6,
                shadows.len(),
                shadows.start,
            );
        }
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.quads_pipeline_state);
        // SAFETY: Six unit vertices and the scene's quad range match the uploaded shader layouts and slots.
        // Metal retains the buffers, writer.finish publishes their writes, and viewport bytes are copied.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&self.unit_vertices),
                0,
                QuadInputIndex::Vertices as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                QuadInputIndex::ViewportSize as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::Triangle,
                0,
                6,
                quads.len(),
                quads.start,
            );
        }
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
        // SAFETY: Six unit vertices and the scene's underline range match the uploaded shader layouts and slots.
        // Metal retains the buffers, writer.finish publishes their writes, and viewport bytes are copied.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&self.unit_vertices),
                0,
                UnderlineInputIndex::Vertices as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                UnderlineInputIndex::ViewportSize as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::Triangle,
                0,
                6,
                underlines.len(),
                underlines.start,
            );
        }
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.monochrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range, six unit vertices, and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&self.unit_vertices),
                0,
                SpriteInputIndex::Vertices as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                SpriteInputIndex::ViewportSize as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::Triangle,
                0,
                6,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.polychrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range, six unit vertices, and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&self.unit_vertices),
                0,
                SpriteInputIndex::Vertices as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                SpriteInputIndex::ViewportSize as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::Triangle,
                0,
                6,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
        // SAFETY: The unit vertices, SurfaceBounds instances, and copied viewport match the shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&self.unit_vertices),
                0,
                SurfaceInputIndex::Vertices as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.surfaces.buffer),
                instance_bindings.surfaces.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                SurfaceInputIndex::ViewportSize as usize,
            );
        }

        for (index, surface) in surfaces.iter().enumerate() {
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            anyhow::ensure!(
                pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                "unsupported surface pixel format: {pixel_format:#x}"
            );

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size is copied from a live value, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: Six unit vertices draw one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::Triangle,
                    0,
                    6,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

/// vue-native: hands the listener what `presented` can settle now, and schedules the next settle
/// for what it holds back.
fn report_outcomes(presented: &Arc<Mutex<presented::Presents>>, window: u64) {
    let Some(listener) = gpui::present_feedback::present_listener() else {
        return;
    };
    let now = host_ns(current_media_time());
    // Held while reporting, so handlers and timers on different threads report in present order.
    let mut log = presented.lock();
    for (present, outcome, timeless) in log.settle(now) {
        if timeless {
            log::debug!("present {present} had no presentedTime: {outcome:?}");
        }
        listener.resolved(window, present, outcome);
    }
    let Some(at) = log.wake_at() else {
        return;
    };
    drop(log);
    let presented = presented.clone();
    let queue = dispatch2::DispatchQueue::global_queue(dispatch2::GlobalQueueIdentifier::Priority(
        dispatch2::DispatchQueueGlobalPriority::High,
    ));
    let when = dispatch2::DispatchTime::NOW.time(at.saturating_sub(now) as i64);
    let _ = queue.after(when, move || {
        presented.lock().woke(at);
        report_outcomes(&presented, window);
    });
}

/// A Core Animation host time in seconds, as nanoseconds.
fn host_ns(seconds: f64) -> u64 {
    (seconds * 1e9) as u64
}

fn current_media_time() -> f64 {
    #[link(name = "QuartzCore", kind = "framework")]
    unsafe extern "C" {
        fn CACurrentMediaTime() -> f64;
    }
    // SAFETY: no arguments; reads the host clock.
    unsafe { CACurrentMediaTime() }
}

fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<MTLClearColor>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    if let Some(clear_color) = clear_color {
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(clear_color);
    } else {
        color_attachment.setLoadAction(MTLLoadAction::Load);
    }

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    Ok(command_encoder)
}

// vue-native: ungated, `MetalRenderer::render_to_image` calls it.
fn read_texture_to_image(texture: &ProtocolObject<dyn MTLTexture>) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    if texture.pixelFormat() == MTLPixelFormat::RGBA16Float {
        let pixels = read_texture_halves(texture)
            .into_iter()
            .map(|half| (gpui::half_to_f32(half).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        return RgbaImage::from_raw(width, height, pixels)
            .context("creating RGBA image from pixel data");
    }
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("creating RGBA image from pixel data")
}

/// What the scene's half floats are in: sRGB-encoded, extended past 1.0, in
/// sRGB primaries or, for a window that asked for it, Display P3's.
fn edr_color_space(display_p3: bool) -> Option<CFRetained<CGColorSpace>> {
    // SAFETY: The constants are extern, from Core Graphics.
    let name = unsafe {
        if display_p3 {
            kCGColorSpaceExtendedDisplayP3
        } else {
            kCGColorSpaceExtendedSRGB
        }
    };
    CGColorSpace::with_name(Some(name))
}

/// An `RGBA16Float` texture's channels, as half-float bits.
fn read_texture_halves(texture: &ProtocolObject<dyn MTLTexture>) -> Vec<u16> {
    let (width, height) = (texture.width(), texture.height());
    let mut halves = vec![0u16; width * height * 4];
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width,
            height,
            depth: 1,
        },
    };
    // SAFETY: `halves` holds every row of the region at 8 bytes a pixel, the
    // format's size, and stays live for the copy.
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(halves.as_mut_slice()).cast(),
            width * 8,
            region,
            0,
        );
    }
    halves
}

/// The frame's own pipelines, built for the target's pixel format.
struct FramePipelines {
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

impl FramePipelines {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        format: MTLPixelFormat,
    ) -> Result<Self> {
        let native_views_pipeline_state = build_pipeline_state(
            device,
            library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            format,
            false,
        )?;
        let path_tiles_pipeline_state = build_pipeline_state(
            device,
            library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            format,
            true,
        )?;
        let shadows_pipeline_state = build_pipeline_state(
            device,
            library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            format,
            true,
        )?;
        let quads_pipeline_state = build_pipeline_state(
            device,
            library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            format,
            true,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            device,
            library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            format,
            true,
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            device,
            library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            format,
            true,
        )?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            device,
            library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            format,
            true,
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            device,
            library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            format,
            true,
        )?;
        Ok(Self {
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
        })
    }
}

/// vue-native: a full-screen draw of the limit whose blending keeps, per channel, the smaller of
/// it and what the target holds; alpha is left alone.
fn build_light_limit_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let function = |name: &str| {
        library
            .newFunctionWithName(&NSString::from_str(name))
            .with_context(|| format!("locating function {name}"))
    };
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str("vn_light_limit")));
    descriptor.setVertexFunction(Some(function("backdrop_pass_vertex")?.as_ref()));
    descriptor.setFragmentFunction(Some(function("vn_light_limit_fragment")?.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(MTLPixelFormat::RGBA16Float);
    color_attachment.setBlendingEnabled(true);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Min);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Min);
    color_attachment
        .setWriteMask(MTLColorWriteMask::Red | MTLColorWriteMask::Green | MTLColorWriteMask::Blue);
    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .context("creating vn_light_limit render pipeline")
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blend: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(blend);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_path_sprite_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    build_premultiplied_pipeline_state(
        device,
        library,
        label,
        vertex_fn_name,
        fragment_fn_name,
        pixel_format,
        MTLBlendFactor::OneMinusSourceAlpha,
    )
}

/// Premultiplied colour in, `destination` scaling what is there: one minus
/// source alpha is source-over, one is `plus-lighter`.
fn build_premultiplied_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    destination: MTLBlendFactor,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(true);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::One);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(destination);
    color_attachment.setDestinationAlphaBlendFactor(destination);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

/// What every group of one frame draws from.
struct GroupDraw<'a> {
    scene: &'a Scene,
    instances: &'a InstanceBindings,
    layers: Option<&'a vn_layer::VnLayerBindings>,
    effects: &'a vn_effect::VnEffectFrame,
    viewport_size: Size<DevicePixels>,
}

struct InstanceBindings {
    quads: InstanceBinding,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    /// The first tile of each of `Scene::paths`, and one past the last.
    path_tile_starts: Vec<usize>,
    shadows: InstanceBinding,
    backdrop_blur_rects: InstanceBinding,
    effect_quads: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
    /// vue-native fork: `Scene::vn_underlays`, only in a frame where one has a picture.
    vn_underlays: Option<InstanceBinding>,
}

impl InstanceBindings {
    fn path_tile_range(&self, paths: Range<usize>) -> Range<usize> {
        self.path_tile_starts[paths.start]..self.path_tile_starts[paths.end]
    }
}

fn write_instances(
    scene: &Scene,
    effect_quads: &[EffectQuad],
    writer: &mut InstanceBufferWriter,
) -> Result<InstanceBindings> {
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    let mut path_tile_starts = Vec::with_capacity(scene.paths.len() + 1);
    for path in &scene.paths {
        path_tile_starts.push(path_tiles.len());
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    path_tile_starts.push(path_tiles.len());
    Ok(InstanceBindings {
        quads: writer.write(&scene.quads)?,
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
        path_tile_starts,
        shadows: writer.write(&scene.shadows)?,
        backdrop_blur_rects: writer.write(&scene.backdrop_blur_rects)?,
        effect_quads: writer.write(effect_quads)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
        vn_underlays: if scene.vn_underlays.iter().any(gpui::VnUnderlay::has_picture) {
            Some(writer.write(&scene.vn_underlays)?)
        } else {
            None
        },
    })
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

#[repr(C)]
enum ShadowInputIndex {
    Vertices = 0,
    Shadows = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Vertices = 0,
    Quads = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum UnderlineInputIndex {
    Vertices = 0,
    Underlines = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Vertices = 0,
    Sprites = 1,
    ViewportSize = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Vertices = 0,
    Surfaces = 1,
    ViewportSize = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum VnLayerInputIndex {
    Layers = 0,
    Segments = 1,
    TextBackgrounds = 2,
    ViewportSize = 3,
    Texture = 4,
    MaskTexture = 5,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 0,
    Curves = 1,
    Paints = 2,
    ViewportSize = 3,
}

/// Buffer slots of the backdrop and effect pipelines. `Globals` and
/// `Instances` are the generated effect fragment stages' `[[buffer(0)]]` and
/// `[[buffer(1)]]`.
#[repr(C)]
enum BackdropInputIndex {
    Globals = 0,
    Instances = 1,
    ViewportSize = 2,
}

/// Texture slots of the same pipelines, the generated stages' `[[texture(0)]]`
/// (the blurred backdrop), `[[texture(2)]]` (the untouched snapshot), an
/// effect layer's content and history, and `[[texture(13)]]` (the page without
/// `<sk-layer>` pictures).
#[repr(C)]
enum BackdropTextureIndex {
    Processed = 0,
    Original = 2,
    Content = 7,
    History = 8,
    Page = 13,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self { renderer })
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.renderer.render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::Point;
    use objc2_core_foundation::{CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
    };
    use objc2_metal::MTLCommandBufferStatus;

    #[test]
    fn calc_stops_place_a_hard_edge_at_a_fraction_plus_a_length() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(400.), ScaledPixels(8.)),
        );
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask {
                bounds,
                ..Default::default()
            },
            background: gpui::linear_gradient(
                90.,
                gpui::linear_color_stop(gpui::red(), 0.),
                gpui::linear_color_stop(gpui::blue(), 1.),
            )
            .stop_at_calc(0, 1.0, -200.0)
            .stop_at_calc(1, 1.0, -200.0),
            ..Default::default()
        });
        scene.finish();
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(400), DevicePixels(8)))?;
        let red = |x: u32| {
            let [r, g, b, _] = image.get_pixel(x, 4).0;
            r > 240 && g < 8 && b < 8
        };
        let blue = |x: u32| {
            let [r, g, b, _] = image.get_pixel(x, 4).0;
            r < 8 && g < 8 && b > 240
        };
        assert!((0..199).all(red), "red up to the stop");
        assert!((201..400).all(blue), "blue from the stop on");
        Ok(())
    }

    /// The layer's values are extended sRGB with 1.0 at SDR white; the check
    /// takes scRGB at `SDR_WHITE`, so they are linearised and scaled to it.
    #[test]
    fn hdr_output_is_bounded_by_the_live_headroom() -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, WIDTH};
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let atlas = renderer.sprite_atlas().clone();
        let scene = hdr_tests::scene(&*atlas)?;
        let size = size(DevicePixels(WIDTH as i32), DevicePixels(HEIGHT as i32));
        assert!(renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: 1.0,
            content_headroom: 4.0,
        })));
        let shown = |renderer: &mut MetalRenderer| -> Result<Vec<[f32; 4]>> {
            let texture =
                objc2::rc::autoreleasepool(|_| renderer.render_offscreen_texture(&scene, size))?;
            Ok(hdr_tests::halves_to_pixels(&read_texture_halves(&texture))
                .into_iter()
                .map(|mut pixel| {
                    for component in &mut pixel[..3] {
                        *component = hdr_tests::decode_signed(*component) * SDR_WHITE;
                    }
                    pixel
                })
                .collect())
        };
        renderer.vn_set_live_headroom(Some(2.0));
        hdr_tests::check_live_bound(&shown(&mut renderer)?, 2.0)?;
        // Without a live headroom, the one the window asked for: the 2.5 tile passes.
        renderer.vn_set_live_headroom(None);
        let free = shown(&mut renderer)?;
        let tile = free[(4 * WIDTH + 44) as usize][0];
        assert!((tile - 2.5 * SDR_WHITE).abs() < 0.02 * SDR_WHITE, "{tile}");
        Ok(())
    }

    #[test]
    fn hdr_output_keeps_sdr_values_and_passes_hdr_tiles_to_their_headroom() -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, WIDTH};
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let atlas = renderer.sprite_atlas().clone();
        let scene = hdr_tests::scene(&*atlas)?;
        let size = size(DevicePixels(WIDTH as i32), DevicePixels(HEIGHT as i32));
        let sdr = renderer.render_scene_to_image(&scene, size)?;
        let output = HdrOutput {
            sdr_white: 1.0,
            content_headroom: 4.0,
        };
        assert!(renderer.set_hdr_output(Some(output)));
        let texture =
            objc2::rc::autoreleasepool(|_| renderer.render_offscreen_texture(&scene, size))?;
        assert_eq!(texture.pixelFormat(), MTLPixelFormat::RGBA16Float);
        let encoded = read_texture_to_image(&texture)?;
        let output: Vec<[f32; 4]> = hdr_tests::halves_to_pixels(&read_texture_halves(&texture))
            .into_iter()
            .map(|mut pixel| {
                for component in &mut pixel[..3] {
                    *component = hdr_tests::decode_signed(*component) * SDR_WHITE;
                }
                pixel
            })
            .collect();
        hdr_tests::check(&sdr, &encoded, &output)?;
        assert!(renderer.set_hdr_output(None));
        let again = renderer.render_scene_to_image(&scene, size)?;
        assert!(again == sdr, "back on SDR, every pixel is as before");
        Ok(())
    }

    #[test]
    fn hdr_output_preserves_signed_surfaces() -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, SIGNED_WIDTH};
        let Ok(device) = MetalRenderer::create_device() else {
            eprintln!("Metal HDR output tests skipped: no Metal GPU available");
            return Ok(());
        };
        let mut renderer = MetalRenderer::new_internal(device, None, true, Default::default())?;
        let atlas = renderer.sprite_atlas().clone();
        let scene = hdr_tests::signed_scene(&*atlas)?;
        let size = size(
            DevicePixels(SIGNED_WIDTH as i32),
            DevicePixels(HEIGHT as i32),
        );
        let sdr = renderer.render_scene_to_image(&scene, size)?;
        assert!(renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: 1.0,
            content_headroom: 5.0,
        })));
        let texture =
            objc2::rc::autoreleasepool(|_| renderer.render_offscreen_texture(&scene, size))?;
        assert_eq!(texture.pixelFormat(), MTLPixelFormat::RGBA16Float);
        let mut output = hdr_tests::halves_to_pixels(&read_texture_halves(&texture));
        for pixel in &mut output {
            for component in &mut pixel[..3] {
                *component = hdr_tests::decode_signed(*component) * SDR_WHITE;
            }
        }
        hdr_tests::check_signed(&sdr, &output)?;
        assert!(renderer.set_hdr_output(None));
        assert_eq!(renderer.render_scene_to_image(&scene, size)?, sdr);
        Ok(())
    }

    #[test]
    fn the_layer_asks_for_edr_up_to_the_content_headroom() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        let layer = renderer.layer().context("no layer")?.retain();
        let output = |content_headroom| {
            Some(HdrOutput {
                sdr_white: 1.0,
                content_headroom,
            })
        };
        let tag = |layer: &CAMetalLayer| {
            let high = edr::dynamic_range(true).context("no CADynamicRangeHigh")?;
            let range = layer.preferredDynamicRange();
            anyhow::Ok((
                &*range == high,
                layer.contentsHeadroom(),
                layer.wantsExtendedDynamicRangeContent(),
            ))
        };
        let modern = edr::EdrApi::of(&layer) == edr::EdrApi::DynamicRange;
        assert_eq!(
            modern,
            objc2::available!(macos = 26.0, ios = 26.0),
            "preferredDynamicRange is used exactly where the OS has it"
        );

        assert!(renderer.set_hdr_output(output(4.0)));
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::RGBA16Float);
        if modern {
            assert_eq!(tag(&layer)?, (true, 4.0, false));
            assert!(renderer.set_hdr_output(output(2.5)));
            assert_eq!(tag(&layer)?, (true, 2.5, false), "retagged in place");
            assert_eq!(layer.pixelFormat(), MTLPixelFormat::RGBA16Float);
        } else {
            assert!(layer.wantsExtendedDynamicRangeContent());
        }
        assert!(renderer.set_hdr_output(None));
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
        if modern {
            assert_eq!(tag(&layer)?, (false, 0.0, false));
        } else {
            assert!(!layer.wantsExtendedDynamicRangeContent());
        }

        let legacy = CAMetalLayer::new();
        edr::request(&legacy, Some(4.0), edr::EdrApi::Legacy);
        assert!(legacy.wantsExtendedDynamicRangeContent());
        if modern {
            assert_eq!(
                tag(&legacy)?,
                (false, 0.0, true),
                "the fallback leaves the new properties alone"
            );
        }
        edr::request(&legacy, None, edr::EdrApi::Legacy);
        assert!(!legacy.wantsExtendedDynamicRangeContent());
        Ok(())
    }

    #[test]
    fn in_edr_the_layer_is_tagged_with_what_it_holds_and_gets_its_colour_space_back() -> Result<()>
    {
        use objc2_core_graphics::kCGColorSpaceSRGB;
        let output = |content_headroom| {
            Some(HdrOutput {
                sdr_white: 1.0,
                content_headroom,
            })
        };
        let name = |layer: &CAMetalLayer| {
            layer
                .colorspace()
                .and_then(|space| CGColorSpace::name(Some(&space)))
                .map(|name| name.to_string())
        };
        // SAFETY: The constants are extern, from Core Graphics.
        let [srgb, p3, extended_srgb, extended_p3] = unsafe {
            [
                kCGColorSpaceSRGB,
                kCGColorSpaceDisplayP3,
                kCGColorSpaceExtendedSRGB,
                kCGColorSpaceExtendedDisplayP3,
            ]
        };
        for (display_p3, before, in_edr) in [
            (false, Some(srgb), extended_srgb),
            (false, None, extended_srgb),
            (true, Some(p3), extended_p3),
        ] {
            let mut renderer = MetalRenderer::new(Default::default(), false, display_p3)?;
            let layer = renderer.layer().context("no layer")?.retain();
            if !display_p3 {
                let space = before.and_then(|name| CGColorSpace::with_name(Some(name)));
                layer.setColorspace(space.as_deref());
            }
            let before = before.map(|name| name.to_string());
            assert_eq!(name(&layer), before);
            for _ in 0..2 {
                for headroom in [4.0, 2.5] {
                    assert!(renderer.set_hdr_output(output(headroom)));
                    assert_eq!(name(&layer), Some(in_edr.to_string()));
                }
                assert!(renderer.set_hdr_output(None));
                assert_eq!(name(&layer), before, "restored on leaving EDR");
            }
        }
        Ok(())
    }

    /// A display link hands out the frame's drawable before the frame decides
    /// to switch, so the frame that switches draws into the other format.
    #[test]
    fn a_drawable_handed_out_before_a_switch_is_drawn_in_its_own_format() -> Result<()> {
        use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, WIDTH};
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        let layer = renderer.layer().context("no layer")?.retain();
        layer.setFramebufferOnly(false);
        layer.setAllowsNextDrawableTimeout(true);
        let size = size(DevicePixels(WIDTH as i32), DevicePixels(HEIGHT as i32));
        renderer.update_drawable_size(size);
        let atlas = renderer.sprite_atlas().clone();
        let scene = hdr_tests::scene(&*atlas)?;
        let sdr = renderer.render_scene_to_image(&scene, size)?;
        let hdr = Some(HdrOutput {
            sdr_white: 1.0,
            content_headroom: 4.0,
        });
        renderer.set_display_link_attached(true);
        for (output, handed_out) in [
            (hdr, MTLPixelFormat::BGRA8Unorm),
            (None, MTLPixelFormat::RGBA16Float),
        ] {
            let drawn = objc2::rc::autoreleasepool(|_| {
                let drawable = layer.nextDrawable().context("no drawable")?;
                let texture = drawable.texture();
                assert_eq!(texture.pixelFormat(), handed_out);
                assert!(renderer.set_hdr_output(output));
                renderer.set_frame_drawable(Some(drawable));
                let target = current_media_time() + 1. / 60.;
                renderer.set_frame_target(target);
                renderer.draw(&scene);
                assert_eq!(
                    renderer.take_frame_presentation_target(),
                    Some(host_ns(target))
                );
                assert_eq!(renderer.take_frame_presentation_target(), None);
                assert!(renderer.set_frame_drawable(None).is_none(), "drawn");
                let done = renderer
                    .command_queue
                    .commandBuffer()
                    .context("no command buffer")?;
                done.commit();
                done.waitUntilCompleted();
                read_texture_to_image(&texture)
            })?;
            let off = sdr
                .pixels()
                .zip(drawn.pixels())
                .map(|(a, b)| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0))
                .max()
                .unwrap_or(0);
            assert!(
                off <= 1,
                "{handed_out:?} drawable: the page is off by {off} code values"
            );
        }
        Ok(())
    }

    /// CoreGraphics has dilated a glyph's outline already; macOS blends its coverage as is,
    /// `a F + (1 - a) dst` on encoded sRGB (#102). The EDR target holds extended sRGB, so it
    /// blends the same values.
    #[test]
    fn glyph_coverage_is_blended_as_is_in_sdr_and_edr() -> Result<()> {
        use gpui::hdr_test_scene::halves_to_pixels;
        use gpui::{AtlasKey, MonochromeSprite, PlatformAtlas as _, Quad, RenderSvgParams, rgb};
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let tile_size = size(DevicePixels(256), DevicePixels(1));
        let ramp: Vec<u8> = (0..=255).collect();
        let tile = renderer
            .sprite_atlas()
            .get_or_insert_with(
                AtlasKey::Svg(RenderSvgParams {
                    path: "coverage-ramp".into(),
                    size: tile_size,
                }),
                &mut || {
                    Ok(Some((
                        tile_size,
                        std::borrow::Cow::Borrowed(ramp.as_slice()),
                    )))
                },
            )?
            .context("coverage tile was not allocated")?;
        let cases: [(u32, u32); 8] = [
            (0x000000, 0xffffff),
            (0xffffff, 0x000000),
            (0x808080, 0xffffff),
            (0xbfbfbf, 0x1e1e1e),
            (0x404040, 0xf5f5f5),
            (0xff0000, 0xffffff),
            (0x0a84ff, 0x1e1e1e),
            (0x34c759, 0x000000),
        ];
        let mut scene = Scene::default();
        for (row, &(foreground, background)) in cases.iter().enumerate() {
            let bounds = Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(row as f32)),
                size(ScaledPixels(256.0), ScaledPixels(1.0)),
            );
            scene.insert_primitive(Quad {
                bounds,
                background: rgb(background).into(),
                content_mask: ContentMask::rect(bounds),
                ..Default::default()
            });
            scene.insert_primitive(MonochromeSprite {
                order: 0,
                raw_coverage: false.into(),
                tile,
                bounds,
                content_mask: ContentMask::rect(bounds),
                color: rgb(foreground).into(),
                transformation: gpui::TransformationMatrix::unit(),
                animation: gpui::SpriteAnimationId::NONE,
                pad: 0,
            });
        }
        scene.finish();
        let frame = size(DevicePixels(256), DevicePixels(cases.len() as i32));
        let sdr = renderer.render_scene_to_image(&scene, frame)?;
        assert!(renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: 1.0,
            content_headroom: 4.0,
        })));
        let texture =
            objc2::rc::autoreleasepool(|_| renderer.render_offscreen_texture(&scene, frame))?;
        let edr = halves_to_pixels(&read_texture_halves(&texture));
        assert!(renderer.set_hdr_output(None));

        let mut worst = 0.0f32;
        for (row, &(foreground, background)) in cases.iter().enumerate() {
            let channel = |color: u32, c: usize| ((color >> (16 - 8 * c)) & 0xff) as f32 / 255.0;
            let (mut sdr_max, mut sdr_sum, mut edr_max, mut edr_sum) = (0.0f32, 0.0, 0.0f32, 0.0);
            for coverage in 0..256u32 {
                let a = coverage as f32 / 255.0;
                for c in 0..3 {
                    let expected =
                        255.0 * (a * channel(foreground, c) + (1.0 - a) * channel(background, c));
                    let sdr_error =
                        (sdr.get_pixel(coverage, row as u32).0[c] as f32 - expected).abs();
                    let edr_error =
                        (edr[row * 256 + coverage as usize][c] * 255.0 - expected).abs();
                    sdr_max = sdr_max.max(sdr_error);
                    edr_max = edr_max.max(edr_error);
                    sdr_sum += sdr_error;
                    edr_sum += edr_error;
                }
            }
            eprintln!(
                "#{foreground:06x} on #{background:06x}: SDR mean {:.2} max {:.1} | EDR mean {:.2} max {:.1} (codes)",
                sdr_sum / 768.0,
                sdr_max,
                edr_sum / 768.0,
                edr_max
            );
            worst = worst.max(sdr_max).max(edr_max);
        }
        assert!(
            worst <= 1.0,
            "coverage is blended {worst} codes off `a F + (1 - a) dst`"
        );
        Ok(())
    }

    /// Colours above SDR white reach a half-float target as painted, and a gradient from white to
    /// one of them rises without a step, in sRGB and in Oklab. Clipped at white, they draw on an
    /// 8-bit target as the same colours clipped before the scene.
    #[test]
    fn colours_above_white_reach_a_half_float_target_and_ramp_smoothly() -> Result<()> {
        use gpui::hdr_test_scene as hdr_tests;
        use gpui::{
            ColorSpace, Hsla, Quad, Rgba, linear_color_stop, linear_gradient, vn_srgb_encode,
        };
        const W: usize = 64;
        let rgb = |r: f32, g: f32, b: f32| -> Hsla {
            Rgba {
                r: vn_srgb_encode(r),
                g: vn_srgb_encode(g),
                b: vn_srgb_encode(b),
                a: 1.0,
            }
            .into()
        };
        let quad = |row: usize, x: usize, w: usize, background: gpui::Background| {
            let b = Bounds::new(
                point(ScaledPixels(x as f32), ScaledPixels(8.0 * row as f32)),
                size(ScaledPixels(w as f32), ScaledPixels(8.0)),
            );
            Quad {
                bounds: b,
                background,
                content_mask: ContentMask::rect(b),
                ..Default::default()
            }
        };
        let solids = [rgb(3.0, 3.0, 3.0), rgb(3.0, 1.5, 0.5), rgb(0.5, 0.25, 0.75)];
        let mut scene = Scene::default();
        for (i, c) in solids.iter().enumerate() {
            scene.insert_primitive(quad(0, 8 * i, 8, (*c).into()));
        }
        for (row, space) in [(1, ColorSpace::Srgb), (2, ColorSpace::Oklab)] {
            let ramp = linear_gradient(
                90.,
                linear_color_stop(rgb(1.0, 1.0, 1.0), 0.),
                linear_color_stop(rgb(4.0, 4.0, 4.0), 1.),
            )
            .color_space(space);
            scene.insert_primitive(quad(row, 0, W, ramp));
        }
        let px = size(DevicePixels(W as i32), DevicePixels(24));
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        assert!(renderer.set_hdr_output(Some(HdrOutput {
            sdr_white: 1.0,
            content_headroom: 4.0
        })));
        let texture =
            objc2::rc::autoreleasepool(|_| renderer.render_offscreen_texture(&scene, px))?;
        let pixels = hdr_tests::halves_to_pixels(&read_texture_halves(&texture));
        let light = |x: usize, y: usize| pixels[y * W + x].map(hdr_tests::decode_signed);
        let near = |got: f32, want: f32| (got - want).abs() < 0.02 * want.max(0.05);
        for (i, want) in [[3.0, 3.0, 3.0], [3.0, 1.5, 0.5], [0.5, 0.25, 0.75]]
            .into_iter()
            .enumerate()
        {
            let got = light(8 * i + 4, 4);
            assert!(
                (0..3).all(|k| near(got[k], want[k])),
                "{got:?} for {want:?}"
            );
        }
        for row in [1, 2] {
            let ramp: Vec<f32> = (0..W).map(|x| light(x, 8 * row + 4)[0]).collect();
            // Dithered: each pixel moves by a little either way, eight in a row rise.
            let largest = ramp
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f32::max);
            let means: Vec<f32> = ramp.chunks(8).map(|c| c.iter().sum::<f32>() / 8.).collect();
            assert!(
                largest < 0.25 && means.windows(2).all(|w| w[1] > w[0]),
                "row {row} rises without a step: {ramp:?}"
            );
            assert!(
                (ramp[0] - 1.0).abs() < 0.05 && ramp[W - 1] > 3.8,
                "row {row}: {ramp:?}"
            );
        }
        assert!(renderer.set_hdr_output(None));
        let clipped: Vec<Hsla> = [(2.0, 1.2, 0.5), (1.5, 0.5, 0.5), (3.0, 3.0, 3.0)]
            .into_iter()
            .map(|(r, g, b)| Hsla::from(Rgba { r, g, b, a: 0.6 }))
            .collect();
        let mut painted = |colours: &[Hsla]| -> Result<image::RgbaImage> {
            let mut scene = Scene::default();
            for (i, c) in colours.iter().enumerate() {
                scene.insert_primitive(quad(0, 8 * i, 8, (*c).into()));
            }
            renderer.render_scene_to_image(&scene, size(DevicePixels(24), DevicePixels(8)))
        };
        let at_white: Vec<Hsla> = clipped.iter().map(|c| c.vn_clip_light(1.0)).collect();
        let before: Vec<Hsla> = [(1.0, 1.0, 0.5), (1.0, 0.5, 0.5), (1.0, 1.0, 1.0)]
            .into_iter()
            .map(|(r, g, b)| Hsla::from(Rgba { r, g, b, a: 0.6 }))
            .collect();
        let (now, then) = (painted(&at_white)?, painted(&before)?);
        // Bit for bit, the hued colour whose HSL lightness lands on 1 ([1.5, 0.5, 0.5]) too.
        for x in [4, 12, 20] {
            assert_eq!(
                now.get_pixel(x, 4),
                then.get_pixel(x, 4),
                "8-bit: clipped at white"
            );
        }
        Ok(())
    }

    /// gpui_wgpu's `a_blurred_text_shadow_composites_its_coverage_unaltered`.
    #[test]
    fn a_blurred_text_shadow_composites_its_coverage_unaltered() -> Result<()> {
        use gpui::{AtlasKey, MonochromeSprite, PlatformAtlas as _, Quad, RenderSvgParams, rgb};
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let glyph = size(DevicePixels(6), DevicePixels(6));
        let (tile_size, coverage) = gpui::blur_glyph_coverage(glyph, &[255; 36], 2.5);
        let tile = renderer
            .sprite_atlas()
            .get_or_insert_with(
                AtlasKey::Svg(RenderSvgParams {
                    path: "text-shadow-coverage".into(),
                    size: tile_size,
                }),
                &mut || {
                    Ok(Some((
                        tile_size,
                        std::borrow::Cow::Borrowed(coverage.as_slice()),
                    )))
                },
            )?
            .context("shadow tile was not allocated")?;
        let frame = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(32.0), ScaledPixels(32.0)),
        );
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            bounds: frame,
            background: rgb(0xffffff).into(),
            content_mask: ContentMask::rect(frame),
            ..Default::default()
        });
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            raw_coverage: true.into(),
            tile,
            bounds: Bounds::new(
                point(ScaledPixels(5.0), ScaledPixels(5.0)),
                tile_size.map(|side| ScaledPixels(side.0 as f32)),
            ),
            content_mask: ContentMask::rect(frame),
            color: rgb(0x000000).into(),
            transformation: gpui::TransformationMatrix::unit(),
            animation: gpui::SpriteAnimationId::NONE,
            pad: 0,
        });
        scene.finish();
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        let width = tile_size.width.0 as u32;
        for y in 0..tile_size.height.0 as u32 {
            for x in 0..width {
                let expected = 255 - coverage[(y * width + x) as usize];
                let actual = image.get_pixel(x + 5, y + 5).0;
                assert!(
                    actual[..3]
                        .iter()
                        .all(|channel| channel.abs_diff(expected) <= 2),
                    "({x}, {y}): {actual:?}, expected {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    #[test]
    fn drawable_readiness_requires_a_completed_frame_of_the_requested_size() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        let initial = size(DevicePixels(64), DevicePixels(64));
        let wanted = size(DevicePixels(48), DevicePixels(32));
        renderer.update_drawable_size(initial);
        let layer = renderer.layer().context("no layer")?.retain();
        let stale = layer.nextDrawable().context("old drawable")?;
        renderer.update_drawable_size(wanted);
        renderer.set_display_link_attached(true);
        let ready = renderer.next_drawable_ready(wanted);
        renderer.draw(&Scene::default());
        assert!(!ready.load(Ordering::Acquire));
        renderer.set_frame_drawable(Some(stale));
        renderer.draw(&Scene::default());
        let drain = renderer
            .command_queue
            .commandBuffer()
            .context("queue fence")?;
        drain.commit();
        drain.waitUntilCompleted();
        assert!(!ready.load(Ordering::Acquire));

        renderer.set_frame_drawable(Some(layer.nextDrawable().context("new drawable")?));
        renderer.draw(&Scene::default());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !ready.load(Ordering::Acquire) {
            anyhow::ensure!(
                std::time::Instant::now() < deadline,
                "matching drawable did not complete"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    }

    #[test]
    fn display_link_mode_consumes_and_clears_drawables() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        renderer.update_drawable_size(size(DevicePixels(64), DevicePixels(64)));
        let drawable = renderer
            .layer()
            .and_then(|layer| layer.nextDrawable())
            .context("window renderer must supply a drawable")?;

        renderer.set_display_link_attached(true);
        assert!(matches!(
            renderer.display_link_mode,
            DisplayLinkMode::Attached { drawable: None }
        ));
        assert!(
            renderer
                .set_frame_drawable(Some(drawable.clone()))
                .is_none()
        );
        assert!(matches!(
            renderer.display_link_mode,
            DisplayLinkMode::Attached { drawable: Some(_) }
        ));
        renderer.set_frame_target(current_media_time());
        renderer.draw(&Scene::default());
        assert!(matches!(
            renderer.display_link_mode,
            DisplayLinkMode::Attached { drawable: None }
        ));
        assert!(renderer.submitted_target.is_some());
        renderer.draw(&Scene::default());
        assert_eq!(
            renderer.take_frame_presentation_target(),
            None,
            "skipped draw"
        );
        // A frame that drew consumed its drawable; one that didn't hands it back.
        assert!(
            renderer
                .set_frame_drawable(Some(drawable.clone()))
                .is_none()
        );
        renderer.set_frame_target(current_media_time());
        assert!(renderer.set_frame_drawable(None).is_some());
        assert_eq!(renderer.frame_target, None, "unused drawable returned");

        renderer.set_frame_drawable(Some(drawable));
        renderer.set_frame_target(123.);
        renderer.set_display_link_attached(false);
        assert_eq!(renderer.frame_target, None);
        assert!(matches!(
            renderer.display_link_mode,
            DisplayLinkMode::Detached
        ));
        renderer.draw(&Scene::default());
        assert_eq!(
            renderer.take_frame_presentation_target(),
            None,
            "nextDrawable"
        );
        Ok(())
    }

    #[test]
    fn render_core_video_surface() {
        let surface_properties_key = unsafe { kCVPixelBufferIOSurfacePropertiesKey };
        let attributes = CFDictionary::from_slices(
            &[surface_properties_key],
            &[&*CFDictionary::<CFType, CFType>::empty()],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask::rect(bounds),
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for image::Rgba([red, green, blue, alpha]) in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(command_buffer.status(), MTLCommandBufferStatus::Completed);
        assert_eq!(read_texture_to_image(&target_texture).unwrap(), image);
    }
}
