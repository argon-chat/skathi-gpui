use std::{
    collections::HashMap,
    slice,
    sync::{Arc, OnceLock},
};

use anyhow::{Context, Result};
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::HWND,
        Graphics::{
            Direct3D::*,
            Direct3D11::*,
            DirectComposition::*,
            DirectWrite::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{HSTRING, Interface},
};

use crate::directx_renderer::shader_resources::{
    EffectShader, RawShaderBytes, ShaderModule, ShaderTarget,
};
use crate::*;
use crate::{directx_atlas::DirectXAtlas, directx_devices::DirectXDevices};
use gpui::*;

pub(crate) const DISABLE_DIRECT_COMPOSITION: &str = "GPUI_DISABLE_DIRECT_COMPOSITION";
const RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
/// vue-native fork: an HDR window's swap chain and the target its scene draws into.
const HDR_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
pub(crate) const HDR_OUTPUT_HLSL: &str = include_str!("hdr_output.hlsl");
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
const BLUR_TEXTURE_LEVELS: usize = MAX_BACKDROP_BLUR_KERNEL_LEVELS as usize;
/// vue-native fork: isolated layers nested deeper than this draw into their
/// parent's target, unclipped by their shape (one advisory).
const MAX_VN_LAYER_DEPTH: usize = 8;

pub(crate) struct FontInfo {
    pub gamma_ratios: [f32; 4],
    pub grayscale_enhanced_contrast: f32,
    pub subpixel_enhanced_contrast: f32,
    pub is_bgr: bool,
}

pub(crate) struct DirectXRenderer {
    hwnd: HWND,
    atlas: Arc<DirectXAtlas>,
    devices: Option<DirectXRendererDevices>,
    resources: Option<DirectXResources>,
    globals: DirectXGlobalElements,
    pipelines: DirectXRenderPipelines,
    direct_composition: Option<DirectComposition>,
    font_info: &'static FontInfo,

    width: u32,
    height: u32,

    /// Whether we want to skip drwaing due to device lost events.
    ///
    /// In that case we want to discard the first frame that we draw as we got reset in the middle of a frame
    /// meaning we lost all the allocated gpu textures and scene resources.
    skip_draws: bool,

    /// While the interactive size/move loop runs, `Present` must never block:
    /// DWM holds swapchain buffers longer while it composes a moving window
    /// (longer still for Mica/Acrylic backdrops, which re-sample the desktop
    /// behind the window every step), and a Present stalled inside the modal
    /// loop's WM_TIMER stops the loop from pumping its own mouse messages —
    /// the window then jumps after the cursor instead of tracking it. In this
    /// mode a busy compositor costs us the frame, not the drag.
    present_no_wait: bool,

    /// vue-native fork: the target the batches draw into while an isolated
    /// layer's group draws (`draw_vn_layer`); `None` is the swap chain's.
    vn_target: Option<VnLayerTarget>,

    /// vue-native fork: the `[SkHistory]` states, and this frame's effect
    /// layer draws (`prepare_vn_effects`).
    vn_histories: VnEffectHistories<HistoryTexture>,
    vn_effects: VnEffectFrame,

    /// vue-native fork: the snapshots captures keep (`Scene::vn_captures`),
    /// by id. They outlive a resize; a device loss drops them.
    vn_snapshots: HashMap<u64, VnSnapshot>,

    /// vue-native fork: the output `Window::set_hdr_output` asked for, applied
    /// at the next render.
    hdr_wanted: Option<HdrOutput>,
    /// vue-native fork: `Window::vn_set_live_headroom`, which the HDR output pass bounds the
    /// scene by.
    live_headroom: Option<f32>,
    hdr_pipeline: Option<HdrPipeline>,
}

/// vue-native fork: [`HDR_OUTPUT_HLSL`], the pass from an HDR window's scene
/// target to its swap chain.
struct HdrPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    params: Option<ID3D11Buffer>,
}

/// vue-native fork: an HDR window's swap-chain buffer, which the scene
/// target (`DirectXResources::render_target`, half float) is linearised into.
struct HdrResources {
    output: Option<ID3D11RenderTargetView>,
    scene: Option<ID3D11ShaderResourceView>,
    sdr_white: f32,
    /// The headroom the window asked for, the bound while no live headroom is known.
    content_headroom: f32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct HdrParams {
    sdr_white: f32,
    light_limit: f32,
    _pad: [f32; 2],
}

/// vue-native fork: `Window::vn_set_live_headroom` as the HDR output pass takes it, sRGB-encoded;
/// without one, the headroom the window asked for (`content_headroom`). Never below SDR white,
/// and SDR white for a headroom that is not a finite number.
pub(crate) fn hdr_light_limit(live_headroom: Option<f32>, asked: f32) -> f32 {
    let headroom = live_headroom.unwrap_or(asked);
    gpui::vn_srgb_encode(if headroom.is_finite() {
        headroom.max(1.0)
    } else {
        1.0
    })
}

/// vue-native fork: one `[SkHistory]` texture, RGBA 16-bit float.
#[derive(Clone)]
struct HistoryTexture {
    _texture: ID3D11Texture2D,
    rtv: Option<ID3D11RenderTargetView>,
    srv: Option<ID3D11ShaderResourceView>,
    viewport: D3D11_VIEWPORT,
}

/// vue-native fork: one frame's effect quads as uploaded: the scene's own,
/// then one per `Scene::vn_effect_draws` entry, then the history steps.
/// Empty when the scene has no effect layer.
#[derive(Default)]
struct VnEffectFrame {
    quads: Vec<EffectQuad>,
    histories: Vec<Option<DrawHistory>>,
}

struct DrawHistory {
    read: HistoryTexture,
    /// The texture this frame's step writes and the step's quad.
    step: Option<(HistoryTexture, u32)>,
    fresh: bool,
}

/// Direct3D objects
#[derive(Clone)]
pub(crate) struct DirectXRendererDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    pipeline_shaders: Arc<parking_lot::Mutex<PipelineShaders>>,
    dxgi_device: Option<IDXGIDevice>,
    annotation: Option<ID3DUserDefinedAnnotation>,
}

struct DirectXResources {
    // Direct3D rendering objects
    swap_chain: IDXGISwapChain1,
    render_target: Option<ID3D11Texture2D>,
    render_target_view: Option<ID3D11RenderTargetView>,
    /// vue-native fork: `render_target`'s format, which every target and
    /// snapshot copied to or from it shares.
    format: DXGI_FORMAT,
    hdr: Option<HdrResources>,

    // Backdrop blur textures are allocated lazily because most windows never
    // paint a `backdrop-filter`.
    backdrop_blur_resources: Option<BackdropBlurResources>,

    // vue-native fork: one isolated layer target per nesting depth, made the
    // first time a layer that deep draws.
    vn_layer_targets: Vec<VnLayerTarget>,

    // Cached viewport
    viewport: D3D11_VIEWPORT,
}

struct DirectXRenderPipelines {
    shadow_pipeline: PipelineState<Shadow>,
    quad_pipeline: PipelineState<Quad>,
    blur_downsample_pipeline: PipelineState<BlurPassSprite>,
    blur_upsample_pipeline: PipelineState<BlurPassSprite>,
    blur_rect_pipeline: PipelineState<BackdropBlurRect>,
    /// One entry per built-in effect, indexed by `EffectQuad::effect_id`.
    ///
    /// `None` when that effect's pipeline could not be built — a missing or
    /// broken `effects/*.hlsl`, or a GPU below D3D feature
    /// level 11. A broken effect must degrade to "this element renders without
    /// its shading", never to a dead window, so this is fallible per entry and
    /// the whole renderer still comes up.
    effect_pipelines: Vec<Option<PipelineState<EffectQuad>>>,
    /// The app's own effects, `effect_id::COUNT` on.
    app_effect_pipelines: AppEffectPipelines<AppEffectPipeline>,
    /// `effect_id::CONTENT`, compiled the first time an effect layer draws.
    content_pipeline: Option<Option<PipelineState<EffectQuad>>>,
    path_tile_pipeline: PipelineState<PathTile>,
    /// vue-native fork: bound at t11 and t12, as t2 is the backdrop snapshot.
    path_curves: VnStructuredBuffer,
    path_paints: VnStructuredBuffer,
    underline_pipeline: PipelineState<Underline>,
    mono_sprites: PipelineState<MonochromeSprite>,
    subpixel_sprites: PipelineState<SubpixelSprite>,
    poly_sprites: PipelineState<PolychromeSprite>,
    /// vue-native fork: the isolated layer composite, and the clip segments
    /// it reads at t9.
    vn_layer_pipeline: PipelineState<VnLayer>,
    vn_plus_lighter_blend: ID3D11BlendState,
    vn_clip_segments: VnStructuredBuffer,
    vn_text_backgrounds: VnStructuredBuffer,
    /// The images of `--shading` effects, bound at t3..t6.
    effect_textures: EffectTextureCache<ID3D11ShaderResourceView>,
}

struct AppEffectPipeline {
    shade: PipelineState<EffectQuad>,
    /// `[SkHistory]`: the step, into a history texture with blending off.
    history: Option<PipelineState<EffectQuad>>,
}

struct DirectXGlobalElements {
    global_params_buffer: Option<ID3D11Buffer>,
    batch_params_buffer: Option<ID3D11Buffer>,
    sampler: Option<ID3D11SamplerState>,
    /// Clamp-to-edge companion to `sampler`, bound at s1. The blur pyramid taps
    /// read outside [0,1] at the screen borders; with the wrapping sampler the
    /// opposite edge of the window bleeds into the blur.
    clamp_sampler: Option<ID3D11SamplerState>,
}

struct BlurTexture {
    _texture: ID3D11Texture2D,
    srv: Option<ID3D11ShaderResourceView>,
    rtv: Option<ID3D11RenderTargetView>,
    viewport: D3D11_VIEWPORT,
}

struct BackdropBlurResources {
    snapshot_texture: ID3D11Texture2D,
    snapshot_srv: Option<ID3D11ShaderResourceView>,
    textures: Vec<BlurTexture>,
}

/// vue-native fork: one isolated layer's offscreen target, the size and
/// format of the swap chain's, so a group draws into it at window
/// coordinates with every pipeline unchanged, and a backdrop snapshot inside
/// it copies it as it copies the swap chain's.
#[derive(Clone)]
struct VnLayerTarget {
    texture: ID3D11Texture2D,
    rtv: Option<ID3D11RenderTargetView>,
    srv: Option<ID3D11ShaderResourceView>,
}

/// vue-native fork: a capture's pixels, kept across frames until no frame
/// has captured or painted it for a while.
struct VnSnapshot {
    texture: ID3D11Texture2D,
    srv: Option<ID3D11ShaderResourceView>,
    width: u32,
    height: u32,
    idle: u32,
}

/// vue-native fork: a growable dynamic structured buffer the shaders read
/// through an SRV — the isolated layers' clip segments.
struct VnStructuredBuffer {
    buffer: ID3D11Buffer,
    view: Option<ID3D11ShaderResourceView>,
    len: usize,
    stride: usize,
}

struct Annotation<'a>(&'a ID3DUserDefinedAnnotation);

impl<'a> Annotation<'a> {
    fn new(annotation: &'a ID3DUserDefinedAnnotation, label: HSTRING) -> Self {
        unsafe { annotation.BeginEvent(&label) };
        Self(annotation)
    }
}

impl Drop for Annotation<'_> {
    fn drop(&mut self) {
        unsafe { self.0.EndEvent() };
    }
}

struct DirectComposition {
    comp_device: IDCompositionDevice,
    comp_target: IDCompositionTarget,
    comp_visual: IDCompositionVisual,
}

impl DirectXRendererDevices {
    pub(crate) fn new(
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let DirectXDevices {
            adapter,
            dxgi_factory,
            device,
            device_context,
            ..
        } = directx_devices;
        let dxgi_device = if disable_direct_composition {
            None
        } else {
            Some(device.cast().context("Creating DXGI device")?)
        };
        let annotation = device_context.cast().ok();

        Ok(Self {
            adapter: adapter.clone(),
            dxgi_factory: dxgi_factory.clone(),
            device: device.clone(),
            device_context: device_context.clone(),
            pipeline_shaders: directx_devices.pipeline_shaders.clone(),
            dxgi_device,
            annotation,
        })
    }
}

impl DirectXRenderer {
    pub(crate) fn vn_take_committed(&mut self) -> bool {
        false
    }

    pub(crate) fn new(
        hwnd: HWND,
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let started = std::time::Instant::now();
        if disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }

        let devices = DirectXRendererDevices::new(directx_devices, disable_direct_composition)
            .context("Creating DirectX devices")?;
        let atlas = Arc::new(DirectXAtlas::new(&devices.device, &devices.device_context));

        let resources = DirectXResources::new(&devices, 1, 1, hwnd, disable_direct_composition)
            .context("Creating DirectX resources")?;
        let globals =
            DirectXGlobalElements::new(&devices).context("Creating DirectX global elements")?;
        let pipelines =
            DirectXRenderPipelines::new(&devices).context("Creating DirectX render pipelines")?;

        let direct_composition = if disable_direct_composition {
            None
        } else {
            let composition = DirectComposition::new(devices.dxgi_device.as_ref().unwrap(), hwnd)
                .context("Creating DirectComposition")?;
            composition
                .set_swap_chain(&resources.swap_chain)
                .context("Setting swap chain for DirectComposition")?;
            Some(composition)
        };

        let renderer = DirectXRenderer {
            hwnd,
            atlas,
            devices: Some(devices),
            resources: Some(resources),
            globals,
            pipelines,
            direct_composition,
            font_info: Self::get_font_info(),
            width: 1,
            height: 1,
            skip_draws: false,
            present_no_wait: false,
            vn_target: None,
            vn_histories: VnEffectHistories::default(),
            vn_effects: VnEffectFrame::default(),
            vn_snapshots: HashMap::default(),
            hdr_wanted: None,
            live_headroom: None,
            hdr_pipeline: None,
        };
        log::debug!(
            "Created D3D11 window renderer for {hwnd:?} in {:?}",
            started.elapsed()
        );
        Ok(renderer)
    }

    pub(crate) fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    /// vue-native fork: `Window::set_hdr_output`; the swap chain changes at the
    /// next render. False without `IDXGISwapChain3`.
    pub(crate) fn set_hdr_output(&mut self, output: Option<HdrOutput>) -> bool {
        let supported = self
            .resources
            .as_ref()
            .is_some_and(|resources| resources.swap_chain.cast::<IDXGISwapChain3>().is_ok());
        self.hdr_wanted = output.filter(|_| supported);
        supported
    }

    /// vue-native fork: `Window::vn_set_live_headroom`, applied at the next render.
    pub(crate) fn vn_set_live_headroom(&mut self, headroom: Option<f32>) {
        self.live_headroom = headroom;
    }

    /// vue-native fork: puts the swap chain in the format and colour space
    /// [`Self::hdr_wanted`] asks for. A failed switch to HDR stays standard.
    fn apply_hdr_output(&mut self) -> Result<()> {
        let resources = self.resources.as_mut().context("resources missing")?;
        match (self.hdr_wanted, resources.hdr.as_mut()) {
            (Some(wanted), Some(hdr)) => {
                hdr.sdr_white = wanted.sdr_white;
                hdr.content_headroom = wanted.content_headroom;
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
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_mut().context("resources missing")?;
        unsafe { devices.device_context.OMSetRenderTargets(None, None) };
        resources.render_target.take();
        resources.render_target_view.take();
        resources.hdr = None;
        let (format, color_space) = match output {
            Some(_) => (HDR_FORMAT, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709),
            None => (
                RENDER_TARGET_FORMAT,
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            ),
        };
        unsafe {
            resources
                .swap_chain
                .ResizeBuffers(
                    BUFFER_COUNT as u32,
                    self.width,
                    self.height,
                    format,
                    DXGI_SWAP_CHAIN_FLAG(0),
                )
                .context("Failed to change the swap chain's format")?;
            resources
                .swap_chain
                .cast::<IDXGISwapChain3>()?
                .SetColorSpace1(color_space)
                .context("Setting the swap chain's colour space")?;
        }
        resources.recreate_resources(devices, self.width, self.height, output)?;
        // Their format was the old target's.
        self.vn_snapshots.clear();
        Ok(())
    }

    /// vue-native fork: linearises an HDR window's scene into its swap chain.
    fn draw_hdr_output(&mut self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(hdr) = self.resources.as_ref().and_then(|r| r.hdr.as_ref()) else {
            return Ok(());
        };
        if self.hdr_pipeline.is_none() {
            self.hdr_pipeline = Some(HdrPipeline::new(devices)?);
        }
        let pipeline = self.hdr_pipeline.as_ref().context("HDR pipeline missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let context = &devices.device_context;
        update_buffer(
            context,
            pipeline.params.as_ref().context("HDR params missing")?,
            &[HdrParams {
                sdr_white: hdr.sdr_white,
                light_limit: hdr_light_limit(self.live_headroom, hdr.content_headroom),
                _pad: [0.0; 2],
            }],
        )?;
        unsafe {
            unbind_shader_resources(context);
            context.OMSetRenderTargets(Some(slice::from_ref(&hdr.output)), None);
            context.RSSetViewports(Some(slice::from_ref(&resources.viewport)));
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.IASetInputLayout(None);
            context.VSSetShader(&pipeline.vertex, None);
            context.PSSetShader(&pipeline.fragment, None);
            context.PSSetConstantBuffers(1, Some(slice::from_ref(&pipeline.params)));
            context.PSSetShaderResources(0, Some(slice::from_ref(&hdr.scene)));
            context.OMSetBlendState(None, None, u32::MAX);
            context.Draw(3, 0);
            unbind_shader_resources(context);
            context.OMSetRenderTargets(Some(slice::from_ref(&resources.render_target_view)), None);
        }
        Ok(())
    }

    fn pre_draw(&self, clear_color: &[f32; 4]) -> Result<()> {
        let resources = self.resources.as_ref().expect("resources missing");
        let device_context = &self
            .devices
            .as_ref()
            .expect("devices missing")
            .device_context;
        update_buffer(
            device_context,
            self.globals.global_params_buffer.as_ref().unwrap(),
            &[GlobalParams {
                gamma_ratios: self.font_info.gamma_ratios,
                viewport_size: [resources.viewport.Width, resources.viewport.Height],
                grayscale_enhanced_contrast: self.font_info.grayscale_enhanced_contrast,
                subpixel_enhanced_contrast: self.font_info.subpixel_enhanced_contrast,
                is_bgr: self.font_info.is_bgr as u32,
                _pad: [0; 3],
            }],
        )?;
        unsafe {
            device_context.ClearRenderTargetView(
                resources
                    .render_target_view
                    .as_ref()
                    .context("missing render target view")?,
                clear_color,
            );
            device_context
                .OMSetRenderTargets(Some(slice::from_ref(&resources.render_target_view)), None);
            device_context.RSSetViewports(Some(slice::from_ref(&resources.viewport)));
            device_context
                .VSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
            device_context
                .VSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
            device_context
                .PSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
        }
        Ok(())
    }

    /// See [`DirectXRenderer::present_no_wait`].
    pub(crate) fn set_present_no_wait(&mut self, on: bool) {
        self.present_no_wait = on;
    }

    #[inline]
    fn present(&mut self) -> Result<bool> {
        let flags = if self.present_no_wait {
            DXGI_PRESENT_DO_NOT_WAIT
        } else {
            DXGI_PRESENT(0)
        };
        let result = unsafe {
            self.resources
                .as_ref()
                .expect("resources missing")
                .swap_chain
                .Present(0, flags)
        };
        if self.present_no_wait && result == DXGI_ERROR_WAS_STILL_DRAWING {
            // Compositor busy mid-drag: drop this frame, keep the loop live.
            return Ok(false);
        }
        result.ok().context("Presenting swap chain failed")?;
        if let Some(resources) = &self.resources {
            crate::present_feedback::presented(self.hwnd, &resources.swap_chain, None);
        }
        Ok(result.0 == 0)
    }

    /// D3D11 makes a new device while the removed one is referenced, so this keeps it.
    pub(crate) fn release_device(&mut self) {}

    pub(crate) fn without_device(_hwnd: HWND, _disable_direct_composition: bool) -> Result<Self> {
        anyhow::bail!("the GPU device was removed and no new one is ready yet")
    }

    pub(crate) fn handle_device_lost(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        try_to_recover_from_device_lost(|| {
            self.handle_device_lost_impl(directx_devices)
                .context("DirectXRenderer handling device lost")
        })
    }

    fn handle_device_lost_impl(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        let started = std::time::Instant::now();
        let disable_direct_composition = self.direct_composition.is_none();
        crate::present_feedback::forget(self.hwnd);

        unsafe {
            #[cfg(debug_assertions)]
            if let Some(devices) = &self.devices {
                report_live_objects(&devices.device)
                    .context("Failed to report live objects after device lost")
                    .log_err();
            }

            self.resources.take();
            self.vn_snapshots.clear();
            if let Some(devices) = &self.devices {
                devices.device_context.OMSetRenderTargets(None, None);
                devices.device_context.ClearState();
                devices.device_context.Flush();
                #[cfg(debug_assertions)]
                report_live_objects(&devices.device)
                    .context("Failed to report live objects after device lost")
                    .log_err();
            }

            self.direct_composition.take();
            self.devices.take();
        }

        let devices = DirectXRendererDevices::new(directx_devices, disable_direct_composition)
            .context("Recreating DirectX devices")?;
        let resources = DirectXResources::new(
            &devices,
            self.width,
            self.height,
            self.hwnd,
            disable_direct_composition,
        )
        .context("Creating DirectX resources")?;
        self.hdr_pipeline = None;
        let globals =
            DirectXGlobalElements::new(&devices).context("Creating DirectXGlobalElements")?;
        let pipelines =
            DirectXRenderPipelines::new(&devices).context("Creating DirectXRenderPipelines")?;

        let direct_composition = if disable_direct_composition {
            None
        } else {
            let composition =
                DirectComposition::new(devices.dxgi_device.as_ref().unwrap(), self.hwnd)?;
            composition.set_swap_chain(&resources.swap_chain)?;
            Some(composition)
        };

        self.atlas
            .handle_device_lost(&devices.device, &devices.device_context);

        unsafe {
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(&resources.render_target_view)), None);
        }
        self.devices = Some(devices);
        self.resources = Some(resources);
        self.globals = globals;
        self.pipelines = pipelines;
        self.direct_composition = direct_composition;
        self.vn_histories.clear();
        self.skip_draws = true;
        log::debug!(
            "Recreated D3D11 window renderer for {:?} in {:?}",
            self.hwnd,
            started.elapsed()
        );
        Ok(())
    }

    pub(crate) fn draw(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<bool> {
        if self.skip_draws {
            // skip drawing this frame, we just recovered from a device lost event
            // and so likely do not have the textures anymore that are required for drawing
            return Ok(false);
        }
        self.render(scene, background_appearance)?;
        self.present()
    }

    /// Clear the render target for `background_appearance` and encode every
    /// primitive batch of `scene` into it, without presenting. Shared by
    /// [`draw`](Self::draw) (which then presents) and
    /// [`render_to_image`](Self::render_to_image) (which reads the target back
    /// instead), so the two cannot drift.
    fn render(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<()> {
        if let Some(devices) = &self.devices {
            self.pipelines.sync_app_effects(devices);
        }
        self.apply_hdr_output()?;
        self.pre_draw(&match background_appearance {
            WindowBackgroundAppearance::Opaque => [1.0f32; 4],
            _ => [0.0f32; 4],
        })?;
        self.prepare_vn_effects(scene)?;
        self.upload_scene_buffers(scene)?;
        self.pipelines.effect_textures.begin_frame();

        // vue-native fork: captures first, so a composite later in this frame
        // samples what they hold now; then the root group, and through its
        // composites every isolated layer's (`Scene::vn_batches`).
        self.vn_target = None;
        self.vn_draw_captures(scene)?;
        self.vn_age_snapshots(scene);
        let result = self.draw_vn_group(scene, 0, 0);
        self.vn_target = None;
        self.vn_histories.finish_frame();
        result?;
        self.draw_hdr_output()
    }

    /// vue-native fork: draws each capture's group into a cleared target and
    /// copies its ink into the capture's snapshot.
    fn vn_draw_captures(&mut self, scene: &Scene) -> Result<()> {
        for capture in &scene.vn_captures {
            let ink = capture.ink;
            let left = ink.origin.x.0.max(0.) as u32;
            let top = ink.origin.y.0.max(0.) as u32;
            let right = ((ink.origin.x.0 + ink.size.width.0).max(0.) as u32).min(self.width);
            let bottom = ((ink.origin.y.0 + ink.size.height.0).max(0.) as u32).min(self.height);
            if right <= left || bottom <= top {
                self.vn_snapshots.remove(&capture.info.id);
                continue;
            }
            let target = self.draw_vn_group_offscreen(scene, capture.group as usize, 0)?;
            let (width, height) = (right - left, bottom - top);
            let devices = self.devices.as_ref().context("devices missing")?;
            let reuse = self
                .vn_snapshots
                .get(&capture.info.id)
                .is_some_and(|s| s.width == width && s.height == height);
            if !reuse {
                let format = self.resources.as_ref().context("resources missing")?.format;
                let (texture, srv) =
                    create_vn_snapshot_texture(&devices.device, format, width, height)?;
                self.vn_snapshots.insert(
                    capture.info.id,
                    VnSnapshot {
                        texture,
                        srv,
                        width,
                        height,
                        idle: 0,
                    },
                );
            }
            let snapshot = self
                .vn_snapshots
                .get_mut(&capture.info.id)
                .context("snapshot")?;
            snapshot.idle = 0;
            unsafe {
                unbind_shader_resources(&devices.device_context);
                devices.device_context.CopySubresourceRegion(
                    &snapshot.texture,
                    0,
                    0,
                    0,
                    0,
                    &target.texture,
                    0,
                    Some(&D3D11_BOX {
                        left,
                        top,
                        front: 0,
                        right,
                        bottom,
                        back: 1,
                    }),
                );
            }
        }
        self.bind_current_target()
    }

    /// vue-native fork: a snapshot no frame captured or painted for a few
    /// renders is freed.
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
        for snapshot in self.vn_snapshots.values_mut() {
            snapshot.idle += 1;
        }
        self.vn_snapshots
            .retain(|_, snapshot| snapshot.idle <= IDLE_RENDERS);
    }

    /// vue-native fork: draws one group's batches into the current target,
    /// each isolated layer's composite included (`draw_vn_layer`).
    fn draw_vn_group(&mut self, scene: &Scene, group: usize, depth: usize) -> Result<()> {
        for batch in scene.vn_batches(group) {
            match batch {
                VnBatch::Primitives(batch) => self.draw_batch(scene, batch)?,
                VnBatch::Layers(range) => {
                    for index in range {
                        self.draw_vn_layer(scene, index, depth)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn draw_batch(&mut self, scene: &Scene, batch: PrimitiveBatch) -> Result<()> {
        let annotation = self
            .devices
            .as_ref()
            .and_then(|devices| devices.annotation.clone())
            .filter(|annotation| unsafe { annotation.GetStatus().as_bool() });
        {
            let _annotation = annotation
                .as_ref()
                .map(|annotation| Annotation::new(annotation, HSTRING::from(batch.label())));
            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(range.start, range.len()),
                PrimitiveBatch::Quads(range) => self.draw_quads(range.start, range.len()),
                PrimitiveBatch::BackdropBlurRects(range) => self.draw_backdrop_blur_rects(
                    &scene.backdrop_blur_rects[range.clone()],
                    range.start,
                ),
                PrimitiveBatch::EffectQuads { effect_id, range } => self.draw_effect_quads(
                    effect_id,
                    &scene.effect_quads[range.clone()],
                    range.start,
                    scene.effect_quads[range.start]
                        .texture_set()
                        .and_then(|set| scene.effect_texture_sets.get(set))
                        .map(|set| &**set),
                ),
                PrimitiveBatch::Paths(range) => self.draw_paths(&scene.paths[range]),
                PrimitiveBatch::Underlines(range) => self.draw_underlines(range.start, range.len()),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    self.draw_monochrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    self.draw_subpixel_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    self.draw_polychrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(&scene.surfaces[range]),
                // Native views are only composited on macOS.
                PrimitiveBatch::NativeViews(_) => Ok(()),
            }
            .with_context(|| {
                format!(
                    "scene too large:\
                    {} paths, {} shadows, {} quads, {} backdrop blur rects, {} effect quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.backdrop_blur_rects.len(),
                    scene.effect_quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
        }
        Ok(())
    }

    /// vue-native fork: one isolated layer. Its group draws into the target
    /// one level deeper, cleared to transparent; the target is then
    /// composited over the current one through the layer's clip shape and
    /// content mask (`vn_layer_fragment`). A filter on the element's own
    /// painting would run on that target here, before the composite.
    fn draw_vn_layer(&mut self, scene: &Scene, index: usize, depth: usize) -> Result<()> {
        if let Some(effect) = scene.vn_effect_layer(index) {
            return self.draw_vn_effect_layer(scene, index, effect, depth);
        }
        let layer = scene.vn_layers[index];
        if let Some(id) = layer.snapshot_id() {
            let Some(srv) = self.vn_snapshots.get(&id).map(|s| s.srv.clone()) else {
                return Ok(());
            };
            return self.vn_composite(index, layer.flags, &srv, None);
        }
        let masked = layer.fill_rule >> 1 != 0;
        if depth + usize::from(masked) >= MAX_VN_LAYER_DEPTH {
            effects_advisory(&format!(
                "`clip-path` shapes and masks nested more than {MAX_VN_LAYER_DEPTH} deep are not \
                 applied below that depth — the content inside paints unclipped"
            ));
            return self.draw_vn_group(scene, layer.group as usize, depth);
        }
        let target = self.draw_vn_group_offscreen(scene, layer.group as usize, depth)?;
        let mask = if masked {
            Some(self.draw_vn_group_offscreen(scene, layer.group as usize + 1, depth + 1)?)
        } else {
            None
        };
        self.vn_composite(
            index,
            layer.flags,
            &target.srv,
            mask.as_ref().map(|mask| &mask.srv),
        )
    }

    /// vue-native fork: composites layer `index` from `source` over the
    /// current target, through `mask` (at t2) when it has one.
    fn vn_composite(
        &self,
        index: usize,
        flags: u32,
        source: &Option<ID3D11ShaderResourceView>,
        mask: Option<&Option<ID3D11ShaderResourceView>>,
    ) -> Result<()> {
        self.bind_current_target()?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let layer_texture = slice::from_ref(source);
        let mask_texture = slice::from_ref(mask.unwrap_or(source));
        let segments = slice::from_ref(&self.pipelines.vn_clip_segments.view);
        let text_backgrounds = slice::from_ref(&self.pipelines.vn_text_backgrounds.view);
        self.pipelines
            .vn_layer_pipeline
            .draw_range_with_texture_resources_blend(
                &devices.device_context,
                None,
                &[
                    (0, layer_texture),
                    (2, mask_texture),
                    (9, segments),
                    (10, text_backgrounds),
                ],
                self.globals
                    .batch_params_buffer
                    .as_ref()
                    .context("batch params buffer missing")?,
                &self.samplers(),
                index as u32,
                1,
                (flags & vn_layer_flags::PLUS_LIGHTER != 0)
                    .then_some(&self.pipelines.vn_plus_lighter_blend),
            )?;
        unsafe {
            unbind_shader_resources(&devices.device_context);
        }
        Ok(())
    }

    /// vue-native fork: the isolated layer target for `depth`, made on first
    /// use and dropped with the swap chain's size.
    fn vn_layer_target(&mut self, depth: usize) -> Result<VnLayerTarget> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_mut().context("resources missing")?;
        while resources.vn_layer_targets.len() <= depth {
            resources.vn_layer_targets.push(create_vn_layer_target(
                &devices.device,
                resources.format,
                self.width,
                self.height,
            )?);
        }
        Ok(resources.vn_layer_targets[depth].clone())
    }

    /// vue-native fork: renders `group` (an element's subtree) into the
    /// window-sized target of `depth`, cleared to transparent, and returns it;
    /// what draws inside sees that target as its Backdrop Root. The current
    /// target is left unbound.
    fn draw_vn_group_offscreen(
        &mut self,
        scene: &Scene,
        group: usize,
        depth: usize,
    ) -> Result<VnLayerTarget> {
        let target = self.vn_layer_target(depth)?;
        let parent = self.vn_target.replace(target.clone());
        {
            let devices = self.devices.as_ref().context("devices missing")?;
            unsafe {
                unbind_shader_resources(&devices.device_context);
                devices.device_context.ClearRenderTargetView(
                    target
                        .rtv
                        .as_ref()
                        .context("missing layer render target view")?,
                    &[0.0; 4],
                );
                devices
                    .device_context
                    .OMSetRenderTargets(Some(slice::from_ref(&target.rtv)), None);
                if let Some(resources) = self.resources.as_ref() {
                    devices
                        .device_context
                        .RSSetViewports(Some(slice::from_ref(&resources.viewport)));
                }
            }
        }
        let drawn = self.draw_vn_group(scene, group, depth + 1);
        self.vn_target = parent;
        drawn?;
        Ok(target)
    }

    /// vue-native fork: binds [`Self::target_view`] at the window's viewport,
    /// with no texture left bound.
    fn bind_current_target(&self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        unsafe {
            unbind_shader_resources(&devices.device_context);
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(self.target_view()?)), None);
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&resources.viewport)));
        }
        Ok(())
    }

    /// vue-native fork: this frame's effect layer quads and history steps
    /// (`VnEffectFrame`).
    fn prepare_vn_effects(&mut self, scene: &Scene) -> Result<()> {
        let frame = &mut self.vn_effects;
        frame.quads.clear();
        frame.histories.clear();
        if scene.vn_effect_draws.is_empty() || self.pipelines.effect_pipelines.is_empty() {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.ensure_content_pipeline(devices);
        let device = &devices.device;
        let first_step = scene.effect_quads.len() + scene.vn_effect_draws.len();
        frame.quads.extend_from_slice(&scene.effect_quads);
        let mut steps = Vec::new();
        for draw in &scene.vn_effect_draws {
            let mut quad = draw.quad;
            let history =
                if quad.has_history() && self.pipelines.history_effect(quad.effect_id).is_some() {
                    self.vn_histories.prepare(
                        draw.history,
                        quad.history_size(),
                        quad.time,
                        |width, height| create_history_texture(device, width, height).log_err(),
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
        Ok(())
    }

    /// vue-native fork: an effect layer. The group (when the effects read it)
    /// draws offscreen; each history steps; then each effect draws over the
    /// current target with the group at t7 and its history at t8.
    fn draw_vn_effect_layer(
        &mut self,
        scene: &Scene,
        index: usize,
        effect: VnEffectLayer,
        depth: usize,
    ) -> Result<()> {
        let group = scene.vn_layers[index].group as usize;
        if self.vn_effects.quads.is_empty() || depth >= MAX_VN_LAYER_DEPTH {
            if depth >= MAX_VN_LAYER_DEPTH {
                effects_advisory(&format!(
                    "`[SkContent]` effects nested more than {MAX_VN_LAYER_DEPTH} deep are not \
                     drawn below that depth — the element paints unshaded"
                ));
            }
            return match group {
                0 => Ok(()),
                group => self.draw_vn_group(scene, group, depth),
            };
        }
        let content = match group {
            0 => None,
            group => self.draw_vn_group_offscreen(scene, group, depth)?.srv,
        };
        self.bind_current_target()?;

        let base = scene.effect_quads.len();
        for draw in effect.draws() {
            let quad = self.vn_effects.quads[base + draw];
            let history = self.vn_effects.histories[draw]
                .as_ref()
                .map(|history| (history.read.clone(), history.step.clone(), history.fresh));
            let history_srv = history.as_ref().and_then(|(read, _, _)| read.srv.clone());
            let views = quad
                .texture_set()
                .and_then(|set| scene.effect_texture_sets.get(set))
                .map(|set| self.effect_texture_views(set))
                .unwrap_or_default();
            let layer = [
                (3, &views[..]),
                (7, slice::from_ref(&content)),
                (8, slice::from_ref(&history_srv)),
            ];
            let samplers = self.effect_samplers();
            let devices = self.devices.as_ref().context("devices missing")?;
            let batch_params = self
                .globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?;

            if let Some((read, step, fresh)) = &history {
                if *fresh && let Some(rtv) = &read.rtv {
                    unsafe { devices.device_context.ClearRenderTargetView(rtv, &[0.0; 4]) };
                }
                if let Some((write, step)) = step
                    && let Some(pipeline) = self.pipelines.history_effect(quad.effect_id)
                {
                    unsafe {
                        unbind_shader_resources(&devices.device_context);
                        devices
                            .device_context
                            .OMSetRenderTargets(Some(slice::from_ref(&write.rtv)), None);
                        devices
                            .device_context
                            .RSSetViewports(Some(slice::from_ref(&write.viewport)));
                    }
                    pipeline.draw_range_with_texture_resources(
                        &devices.device_context,
                        None,
                        &layer,
                        batch_params,
                        &samplers,
                        *step,
                        1,
                    )?;
                    self.bind_current_target()?;
                }
            }

            let instance = (base + draw) as u32;
            // An effect whose pipeline did not build leaves its share to the
            // content as it is.
            let effect_id = match self.pipelines.effect(quad.effect_id) {
                Some(_) => quad.effect_id,
                None if quad.needs_content() => effect_id::CONTENT,
                None => continue,
            };
            if quad.needs_backdrop() && effect_id == quad.effect_id {
                self.ensure_backdrop_blur_resources()?;
                let kernel_levels = quad.effective_kernel_levels() as usize;
                self.copy_backdrop_blur_snapshot()?;
                if kernel_levels > 0 {
                    self.build_backdrop_blur_texture(kernel_levels)?;
                }
                self.composite_effect_quads(
                    effect_id,
                    instance as usize,
                    1,
                    kernel_levels,
                    [&content, &history_srv],
                    &views,
                )?;
                continue;
            }
            let Some(pipeline) = self.pipelines.effect(effect_id) else {
                continue;
            };
            let devices = self.devices.as_ref().context("devices missing")?;
            pipeline.draw_range_with_texture_resources(
                &devices.device_context,
                None,
                &layer,
                batch_params,
                &samplers,
                instance,
                1,
            )?;
            unsafe { unbind_shader_resources(&devices.device_context) };
        }
        Ok(())
    }

    /// vue-native fork: the view the batches draw into now — an isolated
    /// layer's, or the swap chain's.
    fn target_view(&self) -> Result<&Option<ID3D11RenderTargetView>> {
        if let Some(target) = &self.vn_target {
            return Ok(&target.rtv);
        }
        Ok(&self
            .resources
            .as_ref()
            .context("resources missing")?
            .render_target_view)
    }

    /// vue-native fork: the texture behind [`Self::target_view`].
    fn target_texture(&self) -> Result<&ID3D11Texture2D> {
        if let Some(target) = &self.vn_target {
            return Ok(&target.texture);
        }
        self.resources
            .as_ref()
            .context("resources missing")?
            .render_target
            .as_ref()
            .context("missing render target")
    }

    /// Render `scene` to an offscreen CPU image **without presenting** so
    /// the window need never be shown or visible (the macOS headless path
    /// goes through MetalRenderer; this is the Windows analogue). Draws into
    /// the existing render target, copies it into a `D3D11_USAGE_STAGING`
    /// texture, maps it, and converts BGRA to RGBA.
    // vue-native: ungated, see `Window::render_to_image`.
    pub(crate) fn render_to_image(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<image::RgbaImage> {
        // A pending device-lost recovery (`skip_draws`) leaves the atlas holding
        // tile references from the previous device; drawing before the forced
        // re-render rebuilds them panics in `DirectXAtlasTextures::texture`.
        anyhow::ensure!(
            !self.skip_draws,
            "render_to_image unavailable while recovering from a lost device"
        );
        self.render(scene, background_appearance)?;

        let devices = self.devices.as_ref().context("devices missing")?;
        let device = &devices.device;
        let context = &devices.device_context;
        let resources = self.resources.as_ref().context("resources missing")?;
        let render_target = resources
            .render_target
            .as_ref()
            .context("render target missing")?;

        // A CPU-readable copy of the render target.
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { render_target.GetDesc(&mut desc) };
        let width = desc.Width;
        let height = desc.Height;
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            MipLevels: 1,
            ArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..desc
        };
        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe { device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
        let staging = staging.context("creating staging texture")?;
        unsafe { context.CopyResource(&staging, render_target) };

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe { context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))? };
        if desc.Format == HDR_FORMAT {
            // An HDR scene target holds what an 8-bit one would, sRGB-encoded,
            // plus values above 1.0, which an 8-bit image clips.
            let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
            for row in 0..height as usize {
                // SAFETY: as below; a half-float row is `width * 8` bytes.
                let halves = unsafe {
                    slice::from_raw_parts(
                        (mapped.pData as *const u8)
                            .add(row * mapped.RowPitch as usize)
                            .cast::<u16>(),
                        width as usize * 4,
                    )
                };
                pixels.extend(
                    halves
                        .iter()
                        .map(|&half| (half_to_f32(half).clamp(0.0, 1.0) * 255.0).round() as u8),
                );
            }
            unsafe { context.Unmap(&staging, 0) };
            return image::RgbaImage::from_raw(width, height, pixels)
                .context("Failed to build RgbaImage from staging readback");
        }
        let row_bytes = (width as usize) * 4;
        let mut pixels = vec![0u8; row_bytes * height as usize];
        // SAFETY: `Map` succeeded, so `pData` points at `RowPitch * height`
        // readable bytes for as long as the mapping is held, and `RowPitch >=
        // row_bytes` (it only ever adds trailing padding). `pixels` is sized
        // `row_bytes * height`, so every copy stays in bounds on both sides,
        // and the regions cannot overlap (`pixels` is a fresh allocation).
        unsafe {
            let src = mapped.pData as *const u8;
            for row in 0..height as usize {
                let s = src.add(row * mapped.RowPitch as usize);
                let d = pixels.as_mut_ptr().add(row * row_bytes);
                std::ptr::copy_nonoverlapping(s, d, row_bytes);
            }
            context.Unmap(&staging, 0);
        }
        // The render target is BGRA; image::RgbaImage expects RGBA.
        for px in pixels.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        image::RgbaImage::from_raw(width, height, pixels)
            .context("Failed to build RgbaImage from staging readback")
    }

    pub(crate) fn resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        let width = new_size.width.0.max(1) as u32;
        let height = new_size.height.0.max(1) as u32;
        if self.width == width && self.height == height {
            return Ok(());
        }
        self.width = width;
        self.height = height;

        // Clear the render target before resizing
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device_context.OMSetRenderTargets(None, None) };
        let resources = self.resources.as_mut().context("resources missing")?;
        resources.render_target.take();
        resources.render_target_view.take();
        let output = resources.hdr.take().map(|hdr| HdrOutput {
            sdr_white: hdr.sdr_white,
            content_headroom: hdr.content_headroom,
        });

        // Resizing the swap chain requires a call to the underlying DXGI adapter, which can return the device removed error.
        // The app might have moved to a monitor that's attached to a different graphics device.
        // When a graphics device is removed or reset, the desktop resolution often changes, resulting in a window size change.
        // But here we just return the error, because we are handling device lost scenarios elsewhere.
        unsafe {
            resources
                .swap_chain
                .ResizeBuffers(
                    BUFFER_COUNT as u32,
                    width,
                    height,
                    resources.format,
                    DXGI_SWAP_CHAIN_FLAG(0),
                )
                .context("Failed to resize swap chain")?;
        }

        resources.recreate_resources(devices, width, height, output)?;

        unsafe {
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(&resources.render_target_view)), None);
        }

        Ok(())
    }

    fn upload_scene_buffers(&mut self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;

        if !scene.shadows.is_empty() {
            self.pipelines.shadow_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.shadows,
            )?;
        }

        if !scene.quads.is_empty() {
            self.pipelines.quad_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.quads,
            )?;
        }

        if !scene.backdrop_blur_rects.is_empty() {
            self.pipelines.blur_rect_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.backdrop_blur_rects,
            )?;
        }

        // vue-native fork: with effect layers, the scene's quads and theirs.
        let effect_quads = if self.vn_effects.quads.is_empty() {
            &scene.effect_quads
        } else {
            &self.vn_effects.quads
        };
        if !effect_quads.is_empty() {
            // Every effect draws out of the SAME instance array — the batch
            // iterator only splits the *draw* on `effect_id`, and the vertex
            // shader indexes with `batch_start_index + SV_InstanceID`. Each
            // pipeline owns its own buffer, so upload to the ones this frame
            // actually uses and no further: a window with one frost panel must
            // not pay to upload the array three times.
            let mut used: Vec<u32> = effect_quads.iter().map(|quad| quad.effect_id).collect();
            // The content pipeline also stands in for an effect that did not build.
            if !self.vn_effects.quads.is_empty() {
                used.push(effect_id::CONTENT);
            }
            used.sort_unstable();
            used.dedup();
            for id in used {
                if let Some(pipeline) = self.pipelines.history_effect_mut(id) {
                    pipeline.update_buffer(
                        &devices.device,
                        &devices.device_context,
                        effect_quads,
                    )?;
                }
                let Some(pipeline) = self.pipelines.effect_mut(id) else {
                    continue;
                };
                pipeline.update_buffer(&devices.device, &devices.device_context, effect_quads)?;
            }
        }

        if !scene.underlines.is_empty() {
            self.pipelines.underline_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.underlines,
            )?;
        }

        if !scene.monochrome_sprites.is_empty() {
            self.pipelines.mono_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.monochrome_sprites,
            )?;
        }

        if !scene.subpixel_sprites.is_empty() {
            self.pipelines.subpixel_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.subpixel_sprites,
            )?;
        }

        if !scene.polychrome_sprites.is_empty() {
            self.pipelines.poly_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.polychrome_sprites,
            )?;
        }

        if !scene.vn_layers.is_empty() {
            self.pipelines.vn_layer_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.vn_layers,
            )?;
            self.pipelines.vn_clip_segments.update(
                &devices.device,
                &devices.device_context,
                &scene.vn_clip_segments,
            )?;
            self.pipelines.vn_text_backgrounds.update(
                &devices.device,
                &devices.device_context,
                &scene.vn_text_backgrounds,
            )?;
        }

        Ok(())
    }

    fn draw_shadows(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.shadow_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_quads(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.quad_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    /// CSS `backdrop-filter: blur()`.
    ///
    /// The batch is split into *groups*: a group shares one Dual-Kawase kernel
    /// depth and contains no two overlapping rects. Every group gets its own
    /// render-target snapshot, so a glass panel painted over another glass
    /// panel sees the first one's result instead of erasing it — the
    /// one-snapshot-per-batch defect in upstream PR #59026.
    ///
    /// Non-overlapping rects still share a snapshot and a single instanced
    /// draw, which is the common case (one glass surface, or several disjoint
    /// ones).
    fn draw_backdrop_blur_rects(
        &mut self,
        backdrop_blur_rects: &[BackdropBlurRect],
        start: usize,
    ) -> Result<()> {
        if backdrop_blur_rects.is_empty() {
            return Ok(());
        }

        self.ensure_backdrop_blur_resources()?;

        let mut group_start = 0;
        while group_start < backdrop_blur_rects.len() {
            let kernel_levels = backdrop_blur_rects[group_start].effective_kernel_levels() as usize;
            let mut group_end = group_start + 1;
            while group_end < backdrop_blur_rects.len() {
                let candidate = &backdrop_blur_rects[group_end];
                if candidate.effective_kernel_levels() as usize != kernel_levels {
                    break;
                }
                if backdrop_blur_rects[group_start..group_end]
                    .iter()
                    .any(|previous| previous.bounds.intersects(&candidate.bounds))
                {
                    break;
                }
                group_end += 1;
            }

            self.copy_backdrop_blur_snapshot()?;
            if kernel_levels > 0 {
                self.build_backdrop_blur_texture(kernel_levels)?;
            }
            self.composite_backdrop_blur_rects(
                start + group_start,
                group_end - group_start,
                kernel_levels,
            )?;
            group_start = group_end;
        }

        Ok(())
    }

    /// The `--shading` primitive family.
    ///
    /// The batch already holds one effect id (the batch iterator breaks a run
    /// when it changes), so this picks one pipeline and draws.
    ///
    /// An effect that reads the backdrop takes the *exact* path
    /// [`Self::draw_backdrop_blur_rects`] takes — grouped by kernel depth and
    /// mutual non-overlap, one render-target snapshot per group, the pyramid
    /// built from it, then a composite with blending disabled. That is what
    /// makes a frost panel over another frost panel see the first one's result
    /// instead of erasing it.
    ///
    /// An effect that does not is one ordinary instanced, blended draw with no
    /// snapshot at all — the fast path, and the reason the flag exists.
    fn draw_effect_quads(
        &mut self,
        effect_id: u32,
        effect_quads: &[EffectQuad],
        start: usize,
        textures: Option<&EffectTextureSet>,
    ) -> Result<()> {
        if effect_quads.is_empty() {
            return Ok(());
        }
        if self.pipelines.effect(effect_id).is_none() {
            // Building the pipeline already explained why, once. Skipping the
            // draw is the documented degradation: every other style on the
            // element still renders.
            return Ok(());
        }
        let views = textures
            .map(|set| self.effect_texture_views(set))
            .unwrap_or_default();

        if !effect_quads[0].needs_backdrop() {
            let devices = self.devices.as_ref().context("devices missing")?;
            let pipeline = self
                .pipelines
                .effect(effect_id)
                .context("effect pipeline missing")?;
            return pipeline.draw_range_with_texture_resources(
                &devices.device_context,
                None,
                &[(3, &views[..])],
                self.globals
                    .batch_params_buffer
                    .as_ref()
                    .context("batch params buffer missing")?,
                &self.effect_samplers(),
                start as u32,
                effect_quads.len() as u32,
            );
        }

        self.ensure_backdrop_blur_resources()?;

        let mut group_start = 0;
        while group_start < effect_quads.len() {
            let kernel_levels = effect_quads[group_start].effective_kernel_levels() as usize;
            let mut group_end = group_start + 1;
            while group_end < effect_quads.len() {
                let candidate = &effect_quads[group_end];
                if candidate.effective_kernel_levels() as usize != kernel_levels {
                    break;
                }
                if effect_quads[group_start..group_end]
                    .iter()
                    .any(|previous| previous.bounds.intersects(&candidate.bounds))
                {
                    break;
                }
                group_end += 1;
            }

            self.copy_backdrop_blur_snapshot()?;
            if kernel_levels > 0 {
                self.build_backdrop_blur_texture(kernel_levels)?;
            }
            self.composite_effect_quads(
                effect_id,
                start + group_start,
                group_end - group_start,
                kernel_levels,
                [&None, &None],
                &views,
            )?;
            group_start = group_end;
        }

        Ok(())
    }

    /// Binds the processed backdrop at t0 and the untouched snapshot at t2 —
    /// the same register contract the blur composite uses, which is exactly why
    /// a Slang effect module drops into it with no renderer changes — its
    /// images at t3..t6, and an effect layer's content and history at t7 and t8.
    fn composite_effect_quads(
        &self,
        effect_id: u32,
        start: usize,
        len: usize,
        kernel_levels: usize,
        [content, history]: [&Option<ID3D11ShaderResourceView>; 2],
        textures: &[Option<ID3D11ShaderResourceView>; EFFECT_TEXTURE_SLOTS],
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let blur_resources = resources
            .backdrop_blur_resources
            .as_ref()
            .context("missing backdrop blur resources")?;
        let backdrop_texture = if kernel_levels == 0 {
            &blur_resources.snapshot_srv
        } else {
            &blur_resources.textures[0].srv
        };
        let backdrop_texture = slice::from_ref(backdrop_texture);
        let original_texture = slice::from_ref(&blur_resources.snapshot_srv);
        let fragment_textures = [
            (0, backdrop_texture),
            (2, original_texture),
            (3, &textures[..]),
            (7, slice::from_ref(content)),
            (8, slice::from_ref(history)),
            (13, original_texture),
        ];

        unsafe {
            unbind_shader_resources(&devices.device_context);
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(self.target_view()?)), None);
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&resources.viewport)));
        }

        self.pipelines
            .effect(effect_id)
            .context("effect pipeline missing")?
            .draw_range_with_texture_resources(
                &devices.device_context,
                None,
                &fragment_textures,
                self.globals
                    .batch_params_buffer
                    .as_ref()
                    .context("batch params buffer missing")?,
                &self.effect_samplers(),
                start as u32,
                len as u32,
            )?;

        // Leave the pipeline the way the other batches expect to find it.
        unsafe {
            unbind_shader_resources(&devices.device_context);
        }
        Ok(())
    }

    fn ensure_backdrop_blur_resources(&mut self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_mut().context("resources missing")?;
        if resources.backdrop_blur_resources.is_none() {
            resources.backdrop_blur_resources = Some(create_backdrop_blur_resources(
                &devices.device,
                resources.format,
                self.width,
                self.height,
            )?);
        }
        Ok(())
    }

    fn copy_backdrop_blur_snapshot(&self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let blur_resources = resources
            .backdrop_blur_resources
            .as_ref()
            .context("missing backdrop blur resources")?;
        // vue-native fork: inside an isolated layer, its target (the layer
        // is a Backdrop Root).
        let render_target = self.target_texture()?;

        unsafe {
            unbind_shader_resources(&devices.device_context);
            devices.device_context.OMSetRenderTargets(None, None);
            devices
                .device_context
                .CopyResource(&blur_resources.snapshot_texture, render_target);
        }
        Ok(())
    }

    fn build_backdrop_blur_texture(&self, kernel_levels: usize) -> Result<()> {
        let levels = kernel_levels.clamp(1, BLUR_TEXTURE_LEVELS);
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let blur_resources = resources
            .backdrop_blur_resources
            .as_ref()
            .context("missing backdrop blur resources")?;

        self.draw_blur_pass(
            &self.pipelines.blur_downsample_pipeline,
            &blur_resources.snapshot_srv,
            &blur_resources.textures[0],
        )?;

        for level in 1..levels {
            self.draw_blur_pass(
                &self.pipelines.blur_downsample_pipeline,
                &blur_resources.textures[level - 1].srv,
                &blur_resources.textures[level],
            )?;
        }

        for level in (1..levels).rev() {
            self.draw_blur_pass(
                &self.pipelines.blur_upsample_pipeline,
                &blur_resources.textures[level].srv,
                &blur_resources.textures[level - 1],
            )?;
        }

        unsafe {
            unbind_shader_resources(&devices.device_context);
        }
        Ok(())
    }

    fn draw_blur_pass(
        &self,
        pipeline: &PipelineState<BlurPassSprite>,
        source: &Option<ID3D11ShaderResourceView>,
        target: &BlurTexture,
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;

        unsafe {
            unbind_shader_resources(&devices.device_context);
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(&target.rtv)), None);
            // Each pyramid level is a different size; the fragment shader derives
            // its texel size from the *source* dimensions, but the rasterizer
            // needs the destination viewport.
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&target.viewport)));
        }

        pipeline.draw_with_texture(
            &devices.device_context,
            slice::from_ref(source),
            &self.samplers(),
            1,
        )
    }

    fn composite_backdrop_blur_rects(
        &self,
        start: usize,
        len: usize,
        kernel_levels: usize,
    ) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let blur_resources = resources
            .backdrop_blur_resources
            .as_ref()
            .context("missing backdrop blur resources")?;
        let backdrop_texture = if kernel_levels == 0 {
            &blur_resources.snapshot_srv
        } else {
            &blur_resources.textures[0].srv
        };
        let backdrop_texture = slice::from_ref(backdrop_texture);
        let original_texture = slice::from_ref(&blur_resources.snapshot_srv);
        // No underlay sources here: the page-only snapshot (t13) is the original.
        let fragment_textures = [
            (0, backdrop_texture),
            (2, original_texture),
            (13, original_texture),
        ];

        unsafe {
            unbind_shader_resources(&devices.device_context);
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(self.target_view()?)), None);
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&resources.viewport)));
        }

        self.pipelines
            .blur_rect_pipeline
            .draw_range_with_texture_resources(
                &devices.device_context,
                None,
                &fragment_textures,
                self.globals
                    .batch_params_buffer
                    .as_ref()
                    .context("batch params buffer missing")?,
                &self.samplers(),
                start as u32,
                len as u32,
            )?;

        // Leave the pipeline the way the other batches expect to find it.
        unsafe {
            unbind_shader_resources(&devices.device_context);
        }
        Ok(())
    }

    /// s0 = the wrapping global sampler every other pipeline uses,
    /// s1 = clamp-to-edge for the blur taps.
    fn samplers(&self) -> [Option<ID3D11SamplerState>; 2] {
        [
            self.globals.sampler.clone(),
            self.globals.clamp_sampler.clone(),
        ]
    }

    /// [`Self::samplers`], plus the wrapping one at s2 for an effect's images.
    fn effect_samplers(&self) -> [Option<ID3D11SamplerState>; 3] {
        let [wrap, clamp] = self.samplers();
        [wrap.clone(), clamp, wrap]
    }

    /// The views for t3..t6, uploading images seen for the first time. A
    /// missing image binds nothing, which reads zero; the shader reads its
    /// fallback before it would sample one.
    fn effect_texture_views(
        &mut self,
        set: &EffectTextureSet,
    ) -> [Option<ID3D11ShaderResourceView>; EFFECT_TEXTURE_SLOTS] {
        let Some(device) = self.devices.as_ref().map(|d| d.device.clone()) else {
            return Default::default();
        };
        let cache = &mut self.pipelines.effect_textures;
        std::array::from_fn(|slot| {
            let texture = set[slot].as_ref()?;
            cache
                .get(texture, |width, height, texels| {
                    create_effect_texture(&device, width, height, texels)
                })
                .cloned()
        })
    }

    /// vue-native fork: uploads the batch's own tiles rather than the whole
    /// scene's, as isolated groups draw their batches out of scene order.
    fn draw_paths(&mut self, paths: &[PaintedPath]) -> Result<()> {
        let mut paints = Vec::with_capacity(paths.len());
        let mut curves = Vec::new();
        let mut tiles = Vec::new();
        for path in paths {
            path.append_to(&mut paints, &mut curves, &mut tiles);
        }
        if tiles.is_empty() {
            return Ok(());
        }

        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.path_tile_pipeline.update_buffer(
            &devices.device,
            &devices.device_context,
            &tiles,
        )?;
        self.pipelines
            .path_curves
            .update(&devices.device, &devices.device_context, &curves)?;
        self.pipelines
            .path_paints
            .update(&devices.device, &devices.device_context, &paints)?;
        let buffers = [
            self.pipelines.path_curves.view.clone(),
            self.pipelines.path_paints.view.clone(),
        ];
        unsafe {
            devices
                .device_context
                .VSSetShaderResources(11, Some(&buffers));
            devices
                .device_context
                .PSSetShaderResources(11, Some(&buffers));
        }
        self.pipelines.path_tile_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            0,
            tiles.len() as u32,
        )
    }

    fn draw_underlines(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.underline_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_monochrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.mono_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_subpixel_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.subpixel_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_polychrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.poly_sprites.draw_range_with_texture(
            &devices.device_context,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_surfaces(&mut self, surfaces: &[PaintSurface]) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }
        Ok(())
    }

    pub(crate) fn gpu_specs(&self) -> Result<GpuSpecs> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let desc = unsafe { devices.adapter.GetDesc1() }?;
        let is_software_emulated = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
        let device_name = String::from_utf16_lossy(&desc.Description)
            .trim_matches(char::from(0))
            .to_string();
        let driver_name = match desc.VendorId {
            0x10DE => "NVIDIA Corporation".to_string(),
            0x1002 => "AMD Corporation".to_string(),
            0x8086 => "Intel Corporation".to_string(),
            id => format!("Unknown Vendor (ID: {:#X})", id),
        };
        let driver_version = unsafe { devices.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|version| {
                format!(
                    "{}.{}.{}.{}",
                    version >> 48,
                    (version >> 32) & 0xFFFF,
                    (version >> 16) & 0xFFFF,
                    version & 0xFFFF
                )
            })
            .context("Failed to get gpu driver info")
            .log_err()
            .unwrap_or("Unknown Driver".to_string());
        Ok(GpuSpecs {
            is_software_emulated,
            device_name,
            driver_name,
            driver_info: driver_version,
        })
    }

    pub(crate) fn get_font_info() -> &'static FontInfo {
        static CACHED_FONT_INFO: OnceLock<FontInfo> = OnceLock::new();
        CACHED_FONT_INFO.get_or_init(|| unsafe {
            let factory: IDWriteFactory5 = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
            let render_params: IDWriteRenderingParams1 =
                factory.CreateRenderingParams().unwrap().cast().unwrap();
            if gpui::text_experiment().log {
                log::info!(
                    "SK_TEXT_EXPERIMENT: gamma {}, enhanced contrast {}, grayscale enhanced contrast {}, \
                     ClearType level {}, pixel geometry {}, rendering mode {}",
                    render_params.GetGamma(),
                    render_params.GetEnhancedContrast(),
                    render_params.GetGrayscaleEnhancedContrast(),
                    render_params.GetClearTypeLevel(),
                    render_params.GetPixelGeometry().0,
                    render_params.GetRenderingMode().0
                );
            }
            FontInfo {
                gamma_ratios: gpui::get_gamma_correction_ratios(render_params.GetGamma()),
                grayscale_enhanced_contrast: render_params.GetGrayscaleEnhancedContrast(),
                subpixel_enhanced_contrast: render_params.GetEnhancedContrast(),
                is_bgr: render_params.GetPixelGeometry() == DWRITE_PIXEL_GEOMETRY_BGR,
            }
        })
    }

    pub(crate) fn mark_drawable(&mut self) {
        self.skip_draws = false;
    }
}

impl DirectXResources {
    pub fn new(
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        hwnd: HWND,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let swap_chain = if disable_direct_composition {
            create_swap_chain(&devices.dxgi_factory, &devices.device, hwnd, width, height)
                .context("Creating the window swap chain")?
        } else {
            create_swap_chain_for_composition(&devices.dxgi_factory, &devices.device, width, height)
                .context("Creating the composition swap chain")?
        };

        let (render_target, render_target_view, viewport, hdr) =
            create_resources(devices, &swap_chain, width, height, None)?;
        set_rasterizer_state(devices).context("Setting the rasterizer state")?;

        Ok(Self {
            swap_chain,
            render_target: Some(render_target),
            render_target_view,
            format: RENDER_TARGET_FORMAT,
            hdr,
            backdrop_blur_resources: None,
            vn_layer_targets: Vec::new(),
            viewport,
        })
    }

    #[inline]
    fn recreate_resources(
        &mut self,
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        output: Option<HdrOutput>,
    ) -> Result<()> {
        let (render_target, render_target_view, viewport, hdr) =
            create_resources(devices, &self.swap_chain, width, height, output)?;
        self.render_target = Some(render_target);
        self.render_target_view = render_target_view;
        self.format = if hdr.is_some() {
            HDR_FORMAT
        } else {
            RENDER_TARGET_FORMAT
        };
        self.hdr = hdr;
        // The pyramid is sized from the swap chain; drop it and re-allocate
        // lazily on the next frame that actually paints a blur.
        self.backdrop_blur_resources = None;
        self.vn_layer_targets.clear();
        self.viewport = viewport;
        Ok(())
    }
}

impl DirectXRenderPipelines {
    pub fn new(devices: &DirectXRendererDevices) -> Result<Self> {
        #[cfg(debug_assertions)]
        devices.pipeline_shaders.lock().refresh_debug_sources(
            &shader_resources::source_dir(),
            &shader_resources::effects_generated_dir(),
        );
        let device = &devices.device;
        let shadow_pipeline = PipelineState::new(
            devices,
            "shadow_pipeline",
            ShaderModule::Shadow,
            4,
            PipelineBlend::Alpha,
        )?;
        let quad_pipeline = PipelineState::new(
            devices,
            "quad_pipeline",
            ShaderModule::Quad,
            64,
            PipelineBlend::Alpha,
        )?;
        let blur_downsample_pipeline = PipelineState::new(
            devices,
            "blur_downsample_pipeline",
            ShaderModule::BlurDownsample,
            1,
            PipelineBlend::Replace,
        )?;
        let blur_upsample_pipeline = PipelineState::new(
            devices,
            "blur_upsample_pipeline",
            ShaderModule::BlurUpsample,
            1,
            PipelineBlend::Replace,
        )?;
        let blur_rect_pipeline = PipelineState::new(
            devices,
            "blur_rect_pipeline",
            ShaderModule::BlurRect,
            8,
            PipelineBlend::Replace,
        )?;
        let effect_pipelines = build_builtin_effect_pipelines(devices);
        let path_tile_pipeline = PipelineState::new(
            devices,
            "path_tile_pipeline",
            ShaderModule::PathTile,
            64,
            PipelineBlend::Alpha,
        )?;
        let path_curves = VnStructuredBuffer::new(device, 256, std::mem::size_of::<PathCurve>())?;
        let path_paints = VnStructuredBuffer::new(device, 64, std::mem::size_of::<PathPaint>())?;
        let underline_pipeline = PipelineState::new(
            devices,
            "underline_pipeline",
            ShaderModule::Underline,
            4,
            PipelineBlend::Alpha,
        )?;
        let mono_sprites = PipelineState::new(
            devices,
            "monochrome_sprite_pipeline",
            ShaderModule::MonochromeSprite,
            512,
            PipelineBlend::Alpha,
        )?;
        let subpixel_sprites = PipelineState::new(
            devices,
            "subpixel_sprite_pipeline",
            ShaderModule::SubpixelSprite,
            512,
            PipelineBlend::Subpixel,
        )?;
        let poly_sprites = PipelineState::new(
            devices,
            "polychrome_sprite_pipeline",
            ShaderModule::PolychromeSprite,
            16,
            PipelineBlend::Alpha,
        )?;
        // Premultiplied over premultiplied.
        let vn_layer_pipeline = PipelineState::new(
            devices,
            "vn_layer_pipeline",
            ShaderModule::VnLayer,
            4,
            PipelineBlend::Premultiplied,
        )?;
        let vn_clip_segments =
            VnStructuredBuffer::new(device, 64, std::mem::size_of::<[f32; 4]>())?;
        let vn_text_backgrounds =
            VnStructuredBuffer::new(device, 16, std::mem::size_of::<VnTextBackground>())?;

        let mut pipelines = Self {
            shadow_pipeline,
            quad_pipeline,
            blur_downsample_pipeline,
            blur_upsample_pipeline,
            blur_rect_pipeline,
            effect_pipelines,
            app_effect_pipelines: AppEffectPipelines::default(),
            content_pipeline: None,
            path_tile_pipeline,
            path_curves,
            path_paints,
            underline_pipeline,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            vn_layer_pipeline,
            vn_plus_lighter_blend: devices
                .pipeline_shaders
                .lock()
                .blend(device, PipelineBlend::PlusLighter)?,
            vn_clip_segments,
            vn_text_backgrounds,
            effect_textures: EffectTextureCache::default(),
        };
        pipelines.sync_app_effects(devices);
        Ok(pipelines)
    }

    /// Rebuilds the app's effect pipelines after `gpui::reload_app_effects`.
    fn sync_app_effects(&mut self, devices: &DirectXRendererDevices) {
        // Empty only below feature level 11, where no effect can run.
        if self.effect_pipelines.is_empty() {
            return;
        }
        if self
            .app_effect_pipelines
            .sync(|effect| app_effect_pipeline(devices, effect))
        {
            devices.pipeline_shaders.lock().prune_app_fragments();
        }
    }

    /// The pipeline `EffectQuad::effect_id` names: a built-in, then the app's.
    fn effect(&self, effect_id: u32) -> Option<&PipelineState<EffectQuad>> {
        if effect_id == effect_id::CONTENT {
            return self.content_pipeline.as_ref()?.as_ref();
        }
        match effect_id.checked_sub(effect_id::COUNT) {
            None => self.effect_pipelines.get(effect_id as usize)?.as_ref(),
            Some(index) => Some(&self.app_effect_pipelines.get(index as usize)?.shade),
        }
    }

    fn effect_mut(&mut self, effect_id: u32) -> Option<&mut PipelineState<EffectQuad>> {
        if effect_id == effect_id::CONTENT {
            return self.content_pipeline.as_mut()?.as_mut();
        }
        match effect_id.checked_sub(effect_id::COUNT) {
            None => self.effect_pipelines.get_mut(effect_id as usize)?.as_mut(),
            Some(index) => Some(&mut self.app_effect_pipelines.get_mut(index as usize)?.shade),
        }
    }

    /// The `[SkHistory]` step of app effect `effect_id`.
    fn history_effect(&self, effect_id: u32) -> Option<&PipelineState<EffectQuad>> {
        let index = effect_id.checked_sub(effect_id::COUNT)?;
        self.app_effect_pipelines
            .get(index as usize)?
            .history
            .as_ref()
    }

    fn history_effect_mut(&mut self, effect_id: u32) -> Option<&mut PipelineState<EffectQuad>> {
        let index = effect_id.checked_sub(effect_id::COUNT)?;
        self.app_effect_pipelines
            .get_mut(index as usize)?
            .history
            .as_mut()
    }

    fn ensure_content_pipeline(&mut self, devices: &DirectXRendererDevices) {
        if self.content_pipeline.is_none() {
            self.content_pipeline = Some(
                content_pipeline(devices)
                    .inspect_err(|error| {
                        effects_advisory(&format!(
                            "elements with an `[SkContent]` effect cannot cross-fade it — the \
                             content pipeline failed to build: {error:#}"
                        ))
                    })
                    .ok(),
            );
        }
    }
}

/// vue-native fork: `effect_id::CONTENT`, an effect layer's content as it is.
fn content_pipeline(devices: &DirectXRendererDevices) -> Result<PipelineState<EffectQuad>> {
    let source = concat!(
        "#define SK_CONTENT_FRAGMENT\n",
        include_str!("effects.hlsl")
    );
    let device = &devices.device;
    let mut shaders = devices.pipeline_shaders.lock();
    let vertex = shaders.effect_vertex(device)?;
    let fragment = match &shaders.content_fragment {
        Some(shader) => shader.clone(),
        None => {
            let shader = compile_fragment(
                device,
                source,
                "effects.hlsl",
                "content_fragment\0",
                "ps_5_0\0",
            )?;
            shaders.content_fragment.insert(shader).clone()
        }
    };
    PipelineState::from_shaders(
        device,
        "effect_content_pipeline",
        ShaderStages { vertex, fragment },
        8,
        shaders.blend(device, PipelineBlend::Premultiplied)?,
    )
}

/// vue-native fork: an `[SkHistory]` texture, cleared before its first use.
fn create_history_texture(
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<HistoryTexture> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.context("creating an effect history texture")?
    };
    let mut srv = None;
    let mut rtv = None;
    unsafe {
        device.CreateShaderResourceView(&texture, None, Some(&mut srv))?;
        device.CreateRenderTargetView(&texture, None, Some(&mut rtv))?;
    }
    Ok(HistoryTexture {
        _texture: texture,
        rtv,
        srv,
        viewport: D3D11_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        },
    })
}

fn effect_blend(needs_backdrop: bool) -> PipelineBlend {
    if needs_backdrop {
        // A backdrop effect rewrites every pixel of its quad from its own
        // snapshot — the same reason blur_rect disables blending.
        PipelineBlend::Replace
    } else {
        // `sk_finish` outputs premultiplied colour: premultiplied over
        // premultiplied.
        PipelineBlend::Premultiplied
    }
}

/// An app's effect: its fragment stage is compiled from HLSL here, in debug and
/// release alike, since an app is not part of the Rust build. The vertex stage
/// is the one every effect shares.
fn app_effect_pipeline(
    devices: &DirectXRendererDevices,
    effect: &gpui::AppEffect,
) -> Result<AppEffectPipeline> {
    let device = &devices.device;
    let mut shaders = devices.pipeline_shaders.lock();
    let stages = ShaderStages {
        vertex: shaders.effect_vertex(device)?,
        fragment: shaders.app_fragment(device, effect)?,
    };
    let shade = PipelineState::from_shaders(
        device,
        "app_effect_pipeline",
        stages.clone(),
        8,
        shaders.blend(device, effect_blend(effect.needs_backdrop))?,
    )?;
    let history = effect
        .history
        .then(|| {
            PipelineState::from_shaders(
                device,
                "app_effect_history_pipeline",
                stages,
                8,
                shaders.blend(device, PipelineBlend::Replace)?,
            )
        })
        .transpose()?;
    Ok(AppEffectPipeline { shade, history })
}

/// The built-in `--shading` pipelines in `gpui::effect_id` order; the index IS
/// the `EffectQuad::effect_id` the CSS layer wrote.
///
/// Deliberately infallible as a whole: an effect that does not build leaves a
/// `None` and a one-shot advisory, rather than a window that never opens.
fn build_builtin_effect_pipelines(
    devices: &DirectXRendererDevices,
) -> Vec<Option<PipelineState<EffectQuad>>> {
    // Below feature level 11 the effect fragment shaders (ps_5_0) cannot be
    // created at all, so do not even try — and say so exactly once. Everything
    // else in gpui stays at 4_1 and renders normally.
    if unsafe { devices.device.GetFeatureLevel() }.0 < D3D_FEATURE_LEVEL_11_0.0 {
        effects_advisory(
            "`--shading` requires a Direct3D 11 GPU (feature level 11_0); effects are disabled \
             and every other style renders normally",
        );
        return Vec::new();
    }

    EffectShader::ALL
        .iter()
        .map(|effect| {
            let pipeline = PipelineState::new(
                devices,
                effect.pipeline_label(),
                ShaderModule::Effect(*effect),
                8,
                effect_blend(effect.needs_backdrop()),
            );
            match pipeline {
                Ok(pipeline) => Some(pipeline),
                Err(error) => {
                    effects_advisory(&format!(
                        "`--shading: {}(…)` is unavailable — its pipeline failed to build: \
                         {error:#}",
                        effect.name()
                    ));
                    None
                }
            }
        })
        .collect()
}

/// One-shot advisory channel for the effect system.
///
/// House policy is compat-first: degraded behaviour is announced, never
/// silent. Repeating it every frame would bury everything else, so each
/// distinct message is printed once for the life of the process.
fn effects_advisory(message: &str) {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<Vec<String>>> = Mutex::new(None);
    let mut seen = match SEEN.lock() {
        Ok(seen) => seen,
        Err(poisoned) => poisoned.into_inner(),
    };
    let seen = seen.get_or_insert_with(Vec::new);
    if seen.iter().any(|m| m == message) {
        return;
    }
    seen.push(message.to_string());
    log::warn!("{message}");
    eprintln!("vue-native: {message}");
}

impl DirectComposition {
    pub fn new(dxgi_device: &IDXGIDevice, hwnd: HWND) -> Result<Self> {
        let comp_device = get_comp_device(dxgi_device)?;
        let comp_target = unsafe { comp_device.CreateTargetForHwnd(hwnd, false) }?;
        let comp_visual = unsafe { comp_device.CreateVisual() }?;

        Ok(Self {
            comp_device,
            comp_target,
            comp_visual,
        })
    }

    pub fn set_swap_chain(&self, swap_chain: &IDXGISwapChain1) -> Result<()> {
        unsafe {
            self.comp_visual.SetContent(swap_chain)?;
            self.comp_target.SetRoot(&self.comp_visual)?;
            self.comp_device.Commit()?;
        }
        Ok(())
    }
}

#[cfg(test)]
impl DirectXRenderer {
    /// vue-native fork: the HDR swap chain's buffer, linear RGBA.
    pub(crate) fn read_hdr_output(&self) -> Result<Vec<[f32; 4]>> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let buffer: ID3D11Texture2D = unsafe { resources.swap_chain.GetBuffer(0) }?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { buffer.GetDesc(&mut desc) };
        anyhow::ensure!(
            desc.Format == HDR_FORMAT,
            "the swap chain is not half float"
        );
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        unsafe {
            devices
                .device
                .CreateTexture2D(&staging_desc, None, Some(&mut staging))?
        };
        let staging = staging.context("creating staging texture")?;
        let context = &devices.device_context;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let mut halves = Vec::with_capacity(desc.Width as usize * desc.Height as usize * 4);
        unsafe {
            context.CopyResource(&staging, &buffer);
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            for row in 0..desc.Height as usize {
                halves.extend_from_slice(slice::from_raw_parts(
                    (mapped.pData as *const u8)
                        .add(row * mapped.RowPitch as usize)
                        .cast::<u16>(),
                    desc.Width as usize * 4,
                ));
            }
            context.Unmap(&staging, 0);
        }
        Ok(gpui::hdr_test_scene::halves_to_pixels(&halves))
    }
}

impl HdrPipeline {
    fn new(devices: &DirectXRendererDevices) -> Result<Self> {
        let device = &devices.device;
        let mut shaders = devices.pipeline_shaders.lock();
        let stages = match &shaders.hdr {
            Some(stages) => stages,
            None => {
                let blob = shader_resources::compile_hlsl_source(
                    HDR_OUTPUT_HLSL,
                    "hdr_output.hlsl",
                    "hdr_output_vertex\0",
                    "vs_4_0\0",
                )?;
                let vertex = create_vertex_shader(device, blob_bytes(&blob))?;
                let fragment = compile_fragment(
                    device,
                    HDR_OUTPUT_HLSL,
                    "hdr_output.hlsl",
                    "hdr_output_fragment\0",
                    "ps_4_0\0",
                )?;
                shaders.hdr.insert(ShaderStages { vertex, fragment })
            }
        };
        Ok(Self {
            vertex: stages.vertex.clone(),
            fragment: stages.fragment.clone(),
            params: create_constant_buffer::<HdrParams>(device)?,
        })
    }
}

impl DirectXGlobalElements {
    pub fn new(devices: &DirectXRendererDevices) -> Result<Self> {
        let device = &devices.device;
        let global_params_buffer = create_constant_buffer::<GlobalParams>(device)?;
        let batch_params_buffer = create_constant_buffer::<BatchParams>(device)?;
        let mut shaders = devices.pipeline_shaders.lock();
        let [sampler, clamp_sampler] = match &shaders.samplers {
            Some(samplers) => samplers.clone(),
            None => shaders
                .samplers
                .insert([
                    create_sampler(device, D3D11_TEXTURE_ADDRESS_WRAP)?,
                    create_sampler(device, D3D11_TEXTURE_ADDRESS_CLAMP)?,
                ])
                .clone(),
        };

        Ok(Self {
            global_params_buffer,
            batch_params_buffer,
            sampler,
            clamp_sampler,
        })
    }
}

#[derive(Debug, Default)]
#[repr(C)]
struct GlobalParams {
    gamma_ratios: [f32; 4],
    viewport_size: [f32; 2],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct BatchParams {
    start_index: u32,
    _padding: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<BatchParams>() == 16);

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum PipelineBlend {
    Alpha,
    Premultiplied,
    Subpixel,
    Replace,
    PlusLighter,
}

#[derive(Clone)]
struct ShaderStages {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
}

#[derive(Default)]
pub(crate) struct PipelineShaders {
    modules: HashMap<ShaderModule, ShaderStages>,
    #[cfg(debug_assertions)]
    debug_sources: HashMap<shader_resources::ShaderFile, Vec<u8>>,
    blends: HashMap<PipelineBlend, ID3D11BlendState>,
    samplers: Option<[Option<ID3D11SamplerState>; 2]>,
    rasterizer: Option<ID3D11RasterizerState>,
    effect_vertex: Option<ID3D11VertexShader>,
    content_fragment: Option<ID3D11PixelShader>,
    hdr: Option<ShaderStages>,
    app_fragments: HashMap<String, (AppEffectSource, ID3D11PixelShader)>,
    app_generation: u64,
}

impl PipelineShaders {
    #[cfg(debug_assertions)]
    fn refresh_debug_sources(&mut self, src: &std::path::Path, effects: &std::path::Path) {
        use shader_resources::ShaderFile;
        let files = [ShaderFile::Core, ShaderFile::EffectVertex]
            .into_iter()
            .chain(EffectShader::ALL.map(ShaderFile::EffectFragment));
        for file in files {
            let source = shader_resources::preprocessed_source(&file.path(src, effects));
            if let Ok(source) = source {
                if self.debug_sources.get(&file) == Some(&source) {
                    continue;
                }
                self.debug_sources.insert(file, source);
            } else {
                // Let the compiler report missing or broken sources on the next build.
                self.debug_sources.remove(&file);
            }
            self.modules.retain(|module, _| {
                module.file(ShaderTarget::Vertex) != file
                    && module.file(ShaderTarget::Fragment) != file
            });
            if file == ShaderFile::EffectVertex {
                self.effect_vertex = None;
            }
        }
    }

    fn blend(&mut self, device: &ID3D11Device, mode: PipelineBlend) -> Result<ID3D11BlendState> {
        if let Some(state) = self.blends.get(&mode) {
            return Ok(state.clone());
        }
        let state = match mode {
            PipelineBlend::Alpha => create_blend_state(device),
            PipelineBlend::Premultiplied => create_blend_state_premultiplied(device),
            PipelineBlend::Subpixel => create_blend_state_for_subpixel_rendering(device),
            PipelineBlend::Replace => create_blend_state_for_replace(device),
            PipelineBlend::PlusLighter => create_blend_state_for_plus_lighter(device),
        }?;
        self.blends.insert(mode, state.clone());
        Ok(state)
    }

    fn effect_vertex(&mut self, device: &ID3D11Device) -> Result<ID3D11VertexShader> {
        if let Some(vertex) = &self.effect_vertex {
            return Ok(vertex.clone());
        }
        let bytes = RawShaderBytes::new(
            ShaderModule::Effect(EffectShader::ALL[0]),
            ShaderTarget::Vertex,
        )?;
        let vertex = create_vertex_shader(device, bytes.as_bytes())?;
        Ok(self.effect_vertex.insert(vertex).clone())
    }

    fn module(&mut self, device: &ID3D11Device, module: ShaderModule) -> Result<ShaderStages> {
        if let Some(stages) = self.modules.get(&module) {
            return Ok(stages.clone());
        }
        let vertex = if matches!(module, ShaderModule::Effect(_)) {
            self.effect_vertex(device)?
        } else {
            let bytes = RawShaderBytes::new(module, ShaderTarget::Vertex)?;
            create_vertex_shader(device, bytes.as_bytes())?
        };
        let bytes = RawShaderBytes::new(module, ShaderTarget::Fragment)?;
        let fragment = create_fragment_shader(device, bytes.as_bytes())?;
        let stages = ShaderStages { vertex, fragment };
        self.modules.insert(module, stages.clone());
        Ok(stages)
    }

    fn prune_app_fragments(&mut self) {
        let generation = app_effects_generation();
        if self.app_generation == generation {
            return;
        }
        self.app_generation = generation;
        let mut previous = std::mem::take(&mut self.app_fragments);
        let Some(app) = app_effects() else { return };
        for effect in app.effects() {
            if let Some((name, cached)) = previous.remove_entry(&effect.name)
                && cached.0 == effect.hlsl
            {
                self.app_fragments.insert(name, cached);
            }
        }
    }

    fn app_fragment(
        &mut self,
        device: &ID3D11Device,
        effect: &AppEffect,
    ) -> Result<ID3D11PixelShader> {
        if let Some((hlsl, shader)) = self.app_fragments.get(&effect.name)
            && *hlsl == effect.hlsl
        {
            return Ok(shader.clone());
        }
        let (file, source) = effect.hlsl.get("HLSL")?;
        let bytecode =
            crate::shader_cache::compile_hlsl(source, file, "effect_fragment\0", "ps_5_0\0")
                .with_context(|| format!("compiling {file} failed"))?;
        let shader = create_fragment_shader(device, &bytecode)?;
        self.app_fragments
            .insert(effect.name.clone(), (effect.hlsl.clone(), shader.clone()));
        Ok(shader)
    }
}

fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: a compiler blob owns its bytecode for the duration of the borrow.
    unsafe { slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()) }
}

fn compile_fragment(
    device: &ID3D11Device,
    source: &str,
    file: &str,
    entry: &str,
    target: &str,
) -> Result<ID3D11PixelShader> {
    let blob = shader_resources::compile_hlsl_source(source, file, entry, target)?;
    create_fragment_shader(device, blob_bytes(&blob))
}

struct PipelineState<T> {
    label: &'static str,
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    buffer: ID3D11Buffer,
    buffer_size: usize,
    view: Option<ID3D11ShaderResourceView>,
    blend_state: ID3D11BlendState,
    _marker: std::marker::PhantomData<T>,
}

impl<T> PipelineState<T> {
    fn new(
        devices: &DirectXRendererDevices,
        label: &'static str,
        shader_module: ShaderModule,
        buffer_size: usize,
        blend: PipelineBlend,
    ) -> Result<Self> {
        let device = &devices.device;
        let mut shaders = devices.pipeline_shaders.lock();
        Self::from_shaders(
            device,
            label,
            shaders.module(device, shader_module)?,
            buffer_size,
            shaders.blend(device, blend)?,
        )
    }

    fn from_shaders(
        device: &ID3D11Device,
        label: &'static str,
        stages: ShaderStages,
        buffer_size: usize,
        blend_state: ID3D11BlendState,
    ) -> Result<Self> {
        let buffer = create_buffer(device, std::mem::size_of::<T>(), buffer_size)?;
        let view = create_buffer_view(device, &buffer)?;

        Ok(PipelineState {
            label,
            vertex: stages.vertex,
            fragment: stages.fragment,
            buffer,
            buffer_size,
            view,
            blend_state,
            _marker: std::marker::PhantomData,
        })
    }

    fn update_buffer(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        if self.buffer_size < data.len() {
            let element_size = std::mem::size_of::<T>();
            let required_size = std::mem::size_of_val(data);
            anyhow::ensure!(
                required_size <= MAX_INSTANCE_BUFFER_SIZE,
                "{} buffer needs {required_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}",
                self.label
            );
            let new_buffer_size = data
                .len()
                .next_power_of_two()
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            log::debug!(
                "Updating {} buffer size from {} to {}",
                self.label,
                self.buffer_size,
                new_buffer_size
            );
            let buffer = create_buffer(device, std::mem::size_of::<T>(), new_buffer_size)?;
            let view = create_buffer_view(device, &buffer)?;
            self.buffer = buffer;
            self.view = view;
            self.buffer_size = new_buffer_size;
        }
        update_buffer(device_context, &self.buffer, data)
    }

    fn draw(
        &self,
        device_context: &ID3D11DeviceContext,
        topology: D3D_PRIMITIVE_TOPOLOGY,
        vertex_count: u32,
        instance_count: u32,
    ) -> Result<()> {
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.view),
            topology,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
        );
        unsafe {
            device_context.DrawInstanced(vertex_count, instance_count, 0, 0);
        }
        Ok(())
    }

    fn draw_with_texture(
        &self,
        device_context: &ID3D11DeviceContext,
        texture: &[Option<ID3D11ShaderResourceView>],
        sampler: &[Option<ID3D11SamplerState>],
        instance_count: u32,
    ) -> Result<()> {
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
        );
        unsafe {
            device_context.PSSetSamplers(0, Some(sampler));
            device_context.VSSetShaderResources(0, Some(texture));
            device_context.PSSetShaderResources(0, Some(texture));

            device_context.DrawInstanced(4, instance_count, 0, 0);
        }
        Ok(())
    }

    fn draw_range(
        &self,
        device_context: &ID3D11DeviceContext,
        batch_params_buffer: &ID3D11Buffer,
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.buffer_size,
            "DirectX instance range exceeds the {} buffer",
            self.label
        );
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
        );
        unsafe {
            device_context.DrawInstanced(4, instance_count, 0, 0);
        }
        Ok(())
    }

    fn draw_range_with_texture(
        &self,
        device_context: &ID3D11DeviceContext,
        texture: &[Option<ID3D11ShaderResourceView>],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        let fragment_textures = [(0, texture)];
        self.draw_range_with_texture_resources(
            device_context,
            Some(texture),
            &fragment_textures,
            batch_params_buffer,
            sampler,
            first_instance,
            instance_count,
        )
    }

    /// Like [`Self::draw_range_with_texture`], but able to bind several
    /// fragment-stage textures at explicit `t` registers (and optionally none
    /// at the vertex stage).
    ///
    /// The backdrop blur composite needs the blurred pyramid at t0 *and* the
    /// untouched snapshot at t2; t1 is always the instance buffer.
    fn draw_range_with_texture_resources(
        &self,
        device_context: &ID3D11DeviceContext,
        vertex_texture: Option<&[Option<ID3D11ShaderResourceView>]>,
        fragment_textures: &[(u32, &[Option<ID3D11ShaderResourceView>])],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.draw_range_with_texture_resources_blend(
            device_context,
            vertex_texture,
            fragment_textures,
            batch_params_buffer,
            sampler,
            first_instance,
            instance_count,
            None,
        )
    }

    /// [`Self::draw_range_with_texture_resources`] with `blend` in place of
    /// the pipeline's own blend state.
    #[allow(clippy::too_many_arguments)]
    fn draw_range_with_texture_resources_blend(
        &self,
        device_context: &ID3D11DeviceContext,
        vertex_texture: Option<&[Option<ID3D11ShaderResourceView>]>,
        fragment_textures: &[(u32, &[Option<ID3D11ShaderResourceView>])],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
        blend: Option<&ID3D11BlendState>,
    ) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.buffer_size,
            "DirectX instance range exceeds the {} buffer",
            self.label
        );
        update_batch_start(device_context, batch_params_buffer, first_instance)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            blend.unwrap_or(&self.blend_state),
        );
        unsafe {
            device_context.PSSetSamplers(0, Some(sampler));
            if let Some(texture) = vertex_texture {
                device_context.VSSetShaderResources(0, Some(texture));
            }
            for (slot, texture) in fragment_textures {
                device_context.PSSetShaderResources(*slot, Some(*texture));
            }
            device_context.DrawInstanced(4, instance_count, 0, 0);
        }
        Ok(())
    }
}

/// The blur pyramid passes draw one full-target triangle strip from
/// `SV_VertexID` alone; the instance buffer exists only because
/// `PipelineState` always binds one at t1.
#[derive(Clone, Copy)]
#[repr(C)]
struct BlurPassSprite {
    _pad: u32,
}

impl Drop for DirectXRenderer {
    fn drop(&mut self) {
        crate::present_feedback::forget(self.hwnd);
        #[cfg(debug_assertions)]
        if let Some(devices) = &self.devices {
            report_live_objects(&devices.device).ok();
        }
    }
}

#[inline]
fn get_comp_device(dxgi_device: &IDXGIDevice) -> Result<IDCompositionDevice> {
    Ok(unsafe { DCompositionCreateDevice(dxgi_device)? })
}

fn create_swap_chain_for_composition(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        // Composition SwapChains only support the DXGI_SCALING_STRETCH Scaling.
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
        Flags: 0,
    };
    Ok(unsafe { dxgi_factory.CreateSwapChainForComposition(device, &desc, None)? })
}

/// vue-native: whether `devices` can make the swap chain DirectComposition
/// presents (see `WindowsPlatform::attach_gpu`).
pub(crate) fn probe_composition_swap_chain(devices: &DirectXDevices) -> Result<()> {
    create_swap_chain_for_composition(&devices.dxgi_factory, &devices.device, 1, 1).map(drop)
}

fn create_swap_chain(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    hwnd: HWND,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    use windows::Win32::Graphics::Dxgi::DXGI_MWA_NO_ALT_ENTER;

    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        Scaling: DXGI_SCALING_NONE,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        Flags: 0,
    };
    let swap_chain =
        unsafe { dxgi_factory.CreateSwapChainForHwnd(device, hwnd, &desc, None, None) }?;
    unsafe { dxgi_factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) }?;
    Ok(swap_chain)
}

/// The scene's target and its view, and with `output` the HDR swap-chain
/// buffer the scene is linearised into.
#[inline]
fn create_resources(
    devices: &DirectXRendererDevices,
    swap_chain: &IDXGISwapChain1,
    width: u32,
    height: u32,
    output: Option<HdrOutput>,
) -> Result<(
    ID3D11Texture2D,
    Option<ID3D11RenderTargetView>,
    D3D11_VIEWPORT,
    Option<HdrResources>,
)> {
    let (buffer, buffer_view) = create_render_target_and_its_view(swap_chain, &devices.device)
        .context("Creating the render target")?;
    let viewport = D3D11_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: width as f32,
        Height: height as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let Some(output) = output else {
        return Ok((buffer, buffer_view, viewport, None));
    };
    let scene = create_vn_layer_target(&devices.device, HDR_FORMAT, width, height)
        .context("Creating the HDR scene target")?;
    let hdr = HdrResources {
        output: buffer_view,
        scene: scene.srv,
        sdr_white: output.sdr_white,
        content_headroom: output.content_headroom,
    };
    Ok((scene.texture, scene.rtv, viewport, Some(hdr)))
}

#[inline]
fn create_render_target_and_its_view(
    swap_chain: &IDXGISwapChain1,
    device: &ID3D11Device,
) -> Result<(ID3D11Texture2D, Option<ID3D11RenderTargetView>)> {
    let render_target: ID3D11Texture2D = unsafe { swap_chain.GetBuffer(0) }?;
    let mut render_target_view = None;
    unsafe { device.CreateRenderTargetView(&render_target, None, Some(&mut render_target_view))? };
    Ok((render_target, render_target_view))
}

fn create_backdrop_blur_resources(
    device: &ID3D11Device,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Result<BackdropBlurResources> {
    let (snapshot_texture, snapshot_srv) =
        create_vn_snapshot_texture(device, format, width, height)?;
    let textures = create_blur_textures(device, format, width, height)?;
    Ok(BackdropBlurResources {
        snapshot_texture,
        snapshot_srv,
        textures,
    })
}

/// vue-native fork: a snapshot's texture (a capture's, the backdrop's): the
/// scene target's format, sampled only.
fn create_vn_snapshot_texture(
    device: &ID3D11Device,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11ShaderResourceView>)> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.context("creating a snapshot texture")?
    };
    let mut srv = None;
    unsafe { device.CreateShaderResourceView(&texture, None, Some(&mut srv))? };
    Ok((texture, srv))
}

/// vue-native fork: an isolated layer's target: the scene target's format
/// and size, a render target and a shader resource.
fn create_vn_layer_target(
    device: &ID3D11Device,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Result<VnLayerTarget> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.context("creating an isolated layer target")?
    };
    let mut srv = None;
    let mut rtv = None;
    unsafe {
        device.CreateShaderResourceView(&texture, None, Some(&mut srv))?;
        device.CreateRenderTargetView(&texture, None, Some(&mut rtv))?;
    }
    Ok(VnLayerTarget { texture, rtv, srv })
}

impl VnStructuredBuffer {
    fn new(device: &ID3D11Device, len: usize, stride: usize) -> Result<Self> {
        let buffer = create_buffer(device, stride, len)?;
        let view = create_buffer_view(device, &buffer)?;
        Ok(Self {
            buffer,
            view,
            len,
            stride,
        })
    }

    /// Uploads `data`, growing the buffer to the next power of two first
    /// when it does not fit.
    fn update<T: Copy>(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        anyhow::ensure!(
            self.stride == std::mem::size_of::<T>(),
            "structured buffer stride mismatch"
        );
        if data.is_empty() {
            return Ok(());
        }
        if self.len < data.len() {
            let len = data.len().next_power_of_two();
            anyhow::ensure!(
                len * self.stride <= MAX_INSTANCE_BUFFER_SIZE,
                "isolated layer buffer needs {len} items, above the maximum"
            );
            *self = Self::new(device, len, self.stride)?;
        }
        update_buffer(device_context, &self.buffer, data)
    }
}

fn create_blur_textures(
    device: &ID3D11Device,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Result<Vec<BlurTexture>> {
    let mut textures = Vec::with_capacity(BLUR_TEXTURE_LEVELS);
    for level in 0..BLUR_TEXTURE_LEVELS {
        let divisor = 2u32.saturating_pow((level + 1) as u32);
        let texture_width = (width / divisor).max(1);
        let texture_height = (height / divisor).max(1);
        textures.push(create_blur_texture(
            device,
            format,
            texture_width,
            texture_height,
        )?);
    }
    Ok(textures)
}

fn create_blur_texture(
    device: &ID3D11Device,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Result<BlurTexture> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };

    let mut srv = None;
    let mut rtv = None;
    unsafe {
        device.CreateShaderResourceView(&texture, None, Some(&mut srv))?;
        device.CreateRenderTargetView(&texture, None, Some(&mut rtv))?;
    }

    Ok(BlurTexture {
        _texture: texture,
        srv,
        rtv,
        viewport: D3D11_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        },
    })
}

#[inline]
fn set_rasterizer_state(devices: &DirectXRendererDevices) -> Result<()> {
    let mut shaders = devices.pipeline_shaders.lock();
    if shaders.rasterizer.is_none() {
        shaders.rasterizer = Some(create_rasterizer_state(&devices.device)?);
    }
    unsafe {
        devices
            .device_context
            .RSSetState(shaders.rasterizer.as_ref())
    };
    Ok(())
}

fn create_rasterizer_state(device: &ID3D11Device) -> Result<ID3D11RasterizerState> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        ScissorEnable: false.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: false.into(),
    };
    let mut state = None;
    unsafe { device.CreateRasterizerState(&desc, Some(&mut state))? };
    state.context("Creating rasterizer state")
}

fn create_sampler(
    device: &ID3D11Device,
    address: D3D11_TEXTURE_ADDRESS_MODE,
) -> Result<Option<ID3D11SamplerState>> {
    let desc = D3D11_SAMPLER_DESC {
        Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: address,
        AddressV: address,
        AddressW: address,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D11_COMPARISON_ALWAYS,
        BorderColor: [0.0; 4],
        MinLOD: 0.0,
        MaxLOD: D3D11_FLOAT32_MAX,
    };
    let mut state = None;
    unsafe { device.CreateSamplerState(&desc, Some(&mut state))? };
    Ok(state)
}

// https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_blend_desc
#[inline]
fn create_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// vue-native fork: CSS `plus-lighter` over premultiplied colour: both
/// factors one, saturating in the unorm target.
fn create_blend_state_for_plus_lighter(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// No blending at all: the shader is responsible for every channel it writes.
///
/// Used by the backdrop blur passes — the composite rewrites the whole quad
/// from its own snapshot, restoring the untouched pixels outside the rounded
/// rect, which is what keeps the edge antialiasing correct without the blurred
/// texture having to carry the shape.
#[inline]
fn create_blend_state_for_replace(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_blend_state_for_subpixel_rendering(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC1_COLOR;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC1_COLOR;
    // vue-native fork: alpha is the strongest channel's coverage, source-over, so subpixel text
    // over a see-through backdrop leaves a valid premultiplied pixel; an opaque one stays opaque.
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;

    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_blend_state_premultiplied(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    // If the feature level is set to greater than D3D_FEATURE_LEVEL_9_3, the display
    // device performs the blend in linear space, which is ideal.
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_vertex_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11VertexShader> {
    unsafe {
        let mut shader = None;
        device.CreateVertexShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_fragment_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11PixelShader> {
    unsafe {
        let mut shader = None;
        device.CreatePixelShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_constant_buffer<T>(device: &ID3D11Device) -> Result<Option<ID3D11Buffer>> {
    const { assert!(std::mem::size_of::<T>() != 0 && std::mem::size_of::<T>().is_multiple_of(16)) };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of::<T>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer)
}

#[inline]
fn create_buffer(
    device: &ID3D11Device,
    element_size: usize,
    buffer_size: usize,
) -> Result<ID3D11Buffer> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: (element_size * buffer_size) as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: element_size as u32,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer.unwrap())
}

#[inline]
fn create_buffer_view(
    device: &ID3D11Device,
    buffer: &ID3D11Buffer,
) -> Result<Option<ID3D11ShaderResourceView>> {
    let mut view = None;
    unsafe { device.CreateShaderResourceView(buffer, None, Some(&mut view)) }?;
    Ok(view)
}

#[inline]
fn update_buffer<T>(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    data: &[T],
) -> Result<()> {
    unsafe {
        let mut dest = std::mem::zeroed();
        device_context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut dest))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), dest.pData as _, data.len());
        device_context.Unmap(buffer, 0);
    }
    Ok(())
}

#[inline]
fn update_batch_start(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    first_instance: u32,
) -> Result<()> {
    update_buffer(
        device_context,
        buffer,
        &[BatchParams {
            start_index: first_instance,
            _padding: [0; 3],
        }],
    )
}

#[inline]
fn set_pipeline_state(
    device_context: &ID3D11DeviceContext,
    buffer_view: &[Option<ID3D11ShaderResourceView>],
    topology: D3D_PRIMITIVE_TOPOLOGY,
    vertex_shader: &ID3D11VertexShader,
    fragment_shader: &ID3D11PixelShader,
    blend_state: &ID3D11BlendState,
) {
    unsafe {
        device_context.VSSetShaderResources(1, Some(buffer_view));
        device_context.PSSetShaderResources(1, Some(buffer_view));
        device_context.IASetPrimitiveTopology(topology);
        device_context.VSSetShader(vertex_shader, None);
        device_context.PSSetShader(fragment_shader, None);
        device_context.OMSetBlendState(blend_state, None, 0xFFFFFFFF);
    }
}

fn create_effect_texture(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    bgra: &[u8],
) -> Result<ID3D11ShaderResourceView> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let data = D3D11_SUBRESOURCE_DATA {
        pSysMem: bgra.as_ptr().cast(),
        SysMemPitch: width * 4,
        SysMemSlicePitch: 0,
    };
    let mut texture = None;
    let mut view = None;
    // SAFETY: `bgra` holds `width * height` BGRA8 texels (`EffectTexture::texels`), which
    // `CreateTexture2D` copies before returning.
    unsafe {
        device.CreateTexture2D(&desc, Some(&data), Some(&mut texture))?;
        let texture = texture.context("CreateTexture2D returned no texture")?;
        device.CreateShaderResourceView(&texture, None, Some(&mut view))?;
    }
    view.context("CreateShaderResourceView returned no view")
}

/// D3D11 refuses to bind a texture as a render target while it is still bound
/// as a shader resource. The blur passes ping-pong between the two roles, so
/// every transition clears t0..t2 first.
#[inline]
unsafe fn unbind_shader_resources(device_context: &ID3D11DeviceContext) {
    let empty = [None, None, None];
    unsafe {
        device_context.VSSetShaderResources(0, Some(&empty));
        device_context.PSSetShaderResources(0, Some(&empty));
        // vue-native fork: an effect layer's content and history.
        device_context.PSSetShaderResources(7, Some(&empty[..2]));
        device_context.PSSetShaderResources(13, Some(&empty[..1]));
    }
}

#[cfg(debug_assertions)]
fn report_live_objects(device: &ID3D11Device) -> Result<()> {
    let debug_device: ID3D11Debug = device.cast()?;
    unsafe {
        debug_device.ReportLiveDeviceObjects(D3D11_RLDO_DETAIL)?;
    }
    Ok(())
}

const BUFFER_COUNT: usize = 3;

pub(crate) mod shader_resources {
    use anyhow::{Context, Result};

    use windows::{
        Win32::Graphics::Direct3D::{
            Fxc::{
                D3DCOMPILE_DEBUG, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCOMPILE_SKIP_OPTIMIZATION,
                D3DCompile,
            },
            ID3DBlob,
        },
        core::PCSTR,
    };

    #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
    pub(crate) enum ShaderModule {
        Quad,
        Shadow,
        BlurDownsample,
        BlurUpsample,
        BlurRect,
        Underline,
        PathTile,
        MonochromeSprite,
        SubpixelSprite,
        PolychromeSprite,
        /// vue-native fork: an isolated layer's composite through its clip
        /// shape (`vn_layer_*` in shaders.hlsl).
        VnLayer,
        /// vue-native fork: an underlay source drawn under a backdrop snapshot
        /// (`vn_underlay_*`); the D3D12 renderer's only, D3D11 composites none.
        VnUnderlay,
        /// vue-native fork: a backdrop snapshot as linear light (`backdrop_linear_*`),
        /// for `gpui::BackdropEncoding::Linear`; the D3D12 renderer's only.
        BackdropLinear,
        /// A `--shading` effect. Its two halves come from two different files:
        /// the shared engine vertex stage from `src/effects.hlsl`, the
        /// per-effect fragment stage from the checked-in slangc output under
        /// `effects/`.
        Effect(EffectShader),
    }

    /// The built-in effects, in `gpui::effect_id` order. That numbering is the
    /// contract between this table, `gpui::effect_id` and the CSS registry in
    /// `crates/sk-effects` — all three have to agree.
    #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
    pub(crate) enum EffectShader {
        Frost,
        Noise,
        Glow,
    }

    impl EffectShader {
        pub(crate) const ALL: [EffectShader; gpui::effect_id::COUNT as usize] =
            [EffectShader::Frost, EffectShader::Noise, EffectShader::Glow];

        pub(crate) fn name(self) -> &'static str {
            match self {
                EffectShader::Frost => "frost",
                EffectShader::Noise => "noise",
                EffectShader::Glow => "glow",
            }
        }

        pub(crate) fn pipeline_label(self) -> &'static str {
            match self {
                EffectShader::Frost => "effect_frost_pipeline",
                EffectShader::Noise => "effect_noise_pipeline",
                EffectShader::Glow => "effect_glow_pipeline",
            }
        }

        /// Whether this effect samples the render-target snapshot, which
        /// decides its blend state (replace vs source-over) and whether the
        /// renderer has to break the pass for it.
        ///
        /// Duplicated from the `sk-effects` registry rather than shared,
        /// because gpui sits below it in the dependency graph. The two are
        /// tied together by `crates/sk-effects/generated/effects.json`, whose
        /// `backdrop` field comes from slangc's reflection of the `[VnBackdrop]`
        /// / `[VnBackdropRadius]` attributes on the effect struct. An APP effect
        /// reads that field at runtime instead — see `gpui::AppEffect`.
        pub(crate) fn needs_backdrop(self) -> bool {
            matches!(self, EffectShader::Frost)
        }
    }

    const _: () = {
        assert!(EffectShader::ALL.len() == gpui::effect_id::COUNT as usize);
        assert!(gpui::effect_id::FROST == 0);
        assert!(gpui::effect_id::NOISE == 1);
        assert!(gpui::effect_id::GLOW == 2);
    };

    /// Where Skathi's `bun run shaders` writes the compiled effect fragments
    /// (checked in, so `cargo build` needs no slangc); a debug build reads them
    /// from there at runtime, so a regenerated effect needs no rebuild.
    /// `SK_EFFECTS_GENERATED_DIR` overrides it.
    #[cfg(debug_assertions)]
    pub(super) fn effects_generated_dir() -> std::path::PathBuf {
        if let Ok(dir) = std::env::var("SK_EFFECTS_GENERATED_DIR") {
            return std::path::PathBuf::from(dir);
        }
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("effects")
    }

    #[cfg(debug_assertions)]
    pub(super) fn source_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
    }

    #[cfg(debug_assertions)]
    #[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
    pub(super) enum ShaderFile {
        Core,
        EffectVertex,
        EffectFragment(EffectShader),
    }

    #[cfg(debug_assertions)]
    impl ShaderFile {
        pub(super) fn path(
            self,
            src: &std::path::Path,
            effects: &std::path::Path,
        ) -> std::path::PathBuf {
            match self {
                Self::Core => src.join("shaders.hlsl"),
                Self::EffectVertex => src.join("effects.hlsl"),
                Self::EffectFragment(effect) => effects.join(format!("{}.hlsl", effect.name())),
            }
        }
    }

    /// The flags every runtime compile passes to `D3DCompile`.
    pub(crate) fn compile_flags() -> u32 {
        if cfg!(debug_assertions) {
            D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION
        } else {
            D3DCOMPILE_OPTIMIZATION_LEVEL3
        }
    }

    fn compile_error(
        result: windows::core::Result<()>,
        error_blob: Option<ID3DBlob>,
    ) -> anyhow::Error {
        let Some(error_blob) = error_blob else {
            return anyhow::anyhow!("{result:?}");
        };
        // SAFETY: fxc's error blob is a NUL-terminated string it owns until the blob drops.
        let message = unsafe {
            std::ffi::CStr::from_ptr(error_blob.GetBufferPointer() as *const i8)
                .to_string_lossy()
                .into_owned()
        };
        anyhow::anyhow!("{}", message.trim())
    }

    /// Compiles HLSL source at runtime; `name` is what fxc's messages call it.
    ///
    /// `entry` and `target` must be NUL-terminated. Optimisation follows the
    /// build profile: a debug build keeps the shader debuggable (and matches
    /// what the built-in hot-reload path does), a release build optimises.
    ///
    /// `#line` directives in the generated HLSL name the author's `.slang`, so
    /// an fxc diagnostic here points at their source, not at Slang's output.
    ///
    /// `shader_cache` keys its entries on these arguments and `compile_flags()`.
    /// Anything else that changes fxc's output (defines, an include handler,
    /// the secondary flags) must join its `EntryKey` or bump its
    /// `FORMAT_VERSION`, or the cache serves bytecode compiled without it.
    pub(crate) fn compile_hlsl_source(
        source: &str,
        name: &str,
        entry: &str,
        target: &str,
    ) -> Result<ID3DBlob> {
        let name = std::ffi::CString::new(name).context("shader name contains NUL")?;
        let mut compile_blob = None;
        let mut error_blob = None;
        // SAFETY: every pointer outlives the call; entry and target are NUL-terminated.
        let result = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                PCSTR::from_raw(name.as_ptr().cast()),
                None,
                None,
                PCSTR::from_raw(entry.as_ptr()),
                PCSTR::from_raw(target.as_ptr()),
                compile_flags(),
                0,
                &mut compile_blob,
                Some(&mut error_blob),
            )
        };
        if result.is_err() {
            return Err(compile_error(result, error_blob));
        }
        compile_blob.context("D3DCompile returned no bytecode")
    }

    #[cfg(debug_assertions)]
    fn standard_file_include() -> windows::Win32::Graphics::Direct3D::ID3DInclude {
        use windows::Win32::Graphics::{
            Direct3D::ID3DInclude, Hlsl::D3D_COMPILE_STANDARD_FILE_INCLUDE,
        };
        use windows::core::Interface;

        // SAFETY: fxc recognizes this sentinel in the include-handler argument.
        unsafe { ID3DInclude::from_raw(D3D_COMPILE_STANDARD_FILE_INCLUDE as usize as _) }
    }

    #[cfg(debug_assertions)]
    pub(super) fn preprocessed_source(path: &std::path::Path) -> Result<Vec<u8>> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DPreprocess;

        let path = dunce::canonicalize(path)?;
        let source = std::fs::read(&path)?;
        let name = std::ffi::CString::new(path.to_str().context("shader path is not UTF-8")?)?;
        let mut output = None;
        // SAFETY: the source and its filename live through preprocessing and the compiler owns the output.
        unsafe {
            D3DPreprocess(
                source.as_ptr().cast(),
                source.len(),
                PCSTR(name.as_ptr().cast()),
                None,
                &standard_file_include(),
                &mut output,
                None,
            )?;
        }
        Ok(super::blob_bytes(&output.context("D3DPreprocess returned no source")?).to_vec())
    }

    /// Compiles one HLSL file at runtime, resolving its `#include`s beside it:
    /// the debug build's hot-reload path for gpui's own shaders.
    #[cfg(debug_assertions)]
    pub(crate) fn compile_hlsl_file(
        path: &std::path::Path,
        entry: &str,
        target: &str,
    ) -> Result<ID3DBlob> {
        unsafe {
            use windows::Win32::Graphics::Direct3D::Fxc::D3DCompileFromFile;
            use windows::core::HSTRING;

            let path = path
                .canonicalize()
                .with_context(|| format!("locating shader source {}", path.display()))?;
            let mut compile_blob = None;
            let mut error_blob = None;

            let result = D3DCompileFromFile(
                &HSTRING::from(path.to_str().context("shader path is not UTF-8")?),
                None,
                &standard_file_include(),
                PCSTR::from_raw(entry.as_ptr()),
                PCSTR::from_raw(target.as_ptr()),
                compile_flags(),
                0,
                &mut compile_blob,
                Some(&mut error_blob),
            );
            if result.is_err() {
                return Err(compile_error(result, error_blob));
            }
            compile_blob.context("D3DCompileFromFile returned no bytecode")
        }
    }

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderTarget {
        Vertex,
        Fragment,
    }

    pub(crate) struct RawShaderBytes<'t> {
        inner: &'t [u8],

        #[cfg(debug_assertions)]
        _blob: ID3DBlob,
    }

    impl<'t> RawShaderBytes<'t> {
        pub(crate) fn new(module: ShaderModule, target: ShaderTarget) -> Result<Self> {
            #[cfg(not(debug_assertions))]
            {
                Ok(Self::from_bytes(module, target))
            }
            #[cfg(debug_assertions)]
            {
                let blob = build_shader_blob(module, target)?;
                let inner = unsafe {
                    std::slice::from_raw_parts(
                        blob.GetBufferPointer() as *const u8,
                        blob.GetBufferSize(),
                    )
                };
                Ok(Self { inner, _blob: blob })
            }
        }

        pub(crate) fn as_bytes(&'t self) -> &'t [u8] {
            self.inner
        }

        #[cfg(not(debug_assertions))]
        fn from_bytes(module: ShaderModule, target: ShaderTarget) -> Self {
            let bytes = match module {
                ShaderModule::Quad => match target {
                    ShaderTarget::Vertex => QUAD_VERTEX_BYTES,
                    ShaderTarget::Fragment => QUAD_FRAGMENT_BYTES,
                },
                ShaderModule::Shadow => match target {
                    ShaderTarget::Vertex => SHADOW_VERTEX_BYTES,
                    ShaderTarget::Fragment => SHADOW_FRAGMENT_BYTES,
                },
                ShaderModule::BlurDownsample => match target {
                    ShaderTarget::Vertex => BLUR_DOWNSAMPLE_VERTEX_BYTES,
                    ShaderTarget::Fragment => BLUR_DOWNSAMPLE_FRAGMENT_BYTES,
                },
                ShaderModule::BlurUpsample => match target {
                    ShaderTarget::Vertex => BLUR_UPSAMPLE_VERTEX_BYTES,
                    ShaderTarget::Fragment => BLUR_UPSAMPLE_FRAGMENT_BYTES,
                },
                ShaderModule::BlurRect => match target {
                    ShaderTarget::Vertex => BLUR_RECT_VERTEX_BYTES,
                    ShaderTarget::Fragment => BLUR_RECT_FRAGMENT_BYTES,
                },
                ShaderModule::Underline => match target {
                    ShaderTarget::Vertex => UNDERLINE_VERTEX_BYTES,
                    ShaderTarget::Fragment => UNDERLINE_FRAGMENT_BYTES,
                },
                ShaderModule::PathTile => match target {
                    ShaderTarget::Vertex => PATH_TILE_VERTEX_BYTES,
                    ShaderTarget::Fragment => PATH_TILE_FRAGMENT_BYTES,
                },
                ShaderModule::MonochromeSprite => match target {
                    ShaderTarget::Vertex => MONOCHROME_SPRITE_VERTEX_BYTES,
                    ShaderTarget::Fragment => MONOCHROME_SPRITE_FRAGMENT_BYTES,
                },
                ShaderModule::SubpixelSprite => match target {
                    ShaderTarget::Vertex => SUBPIXEL_SPRITE_VERTEX_BYTES,
                    ShaderTarget::Fragment => SUBPIXEL_SPRITE_FRAGMENT_BYTES,
                },
                ShaderModule::PolychromeSprite => match target {
                    ShaderTarget::Vertex => POLYCHROME_SPRITE_VERTEX_BYTES,
                    ShaderTarget::Fragment => POLYCHROME_SPRITE_FRAGMENT_BYTES,
                },
                ShaderModule::VnLayer => match target {
                    ShaderTarget::Vertex => VN_LAYER_VERTEX_BYTES,
                    ShaderTarget::Fragment => VN_LAYER_FRAGMENT_BYTES,
                },
                ShaderModule::VnUnderlay => match target {
                    ShaderTarget::Vertex => VN_UNDERLAY_VERTEX_BYTES,
                    ShaderTarget::Fragment => VN_UNDERLAY_FRAGMENT_BYTES,
                },
                ShaderModule::BackdropLinear => match target {
                    ShaderTarget::Vertex => BACKDROP_LINEAR_VERTEX_BYTES,
                    ShaderTarget::Fragment => BACKDROP_LINEAR_FRAGMENT_BYTES,
                },
                // One vertex shader serves every effect; only the fragment
                // half differs.
                ShaderModule::Effect(effect) => match target {
                    ShaderTarget::Vertex => EFFECT_VERTEX_BYTES,
                    ShaderTarget::Fragment => match effect {
                        EffectShader::Frost => EFFECT_FROST_FRAGMENT_BYTES,
                        EffectShader::Noise => EFFECT_NOISE_FRAGMENT_BYTES,
                        EffectShader::Glow => EFFECT_GLOW_FRAGMENT_BYTES,
                    },
                },
            };
            Self { inner: bytes }
        }
    }

    #[cfg(debug_assertions)]
    pub(super) fn build_shader_blob(entry: ShaderModule, target: ShaderTarget) -> Result<ID3DBlob> {
        {
            // Which FILE, which ENTRY POINT and which PROFILE. Effects are the
            // only module family that answers all three differently per
            // target, and the only one compiled above Shader Model 4:
            // `ps_5_0`/`vs_5_0` for effects, `4_1` for every core shader
            // (owner decision 1 — the D3D11 requirement then exists only for
            // apps that actually use `--shading`).
            let shader_path = entry
                .file(target)
                .path(&source_dir(), &effects_generated_dir());
            let (entry, target) = match entry {
                ShaderModule::Effect(_) => match target {
                    ShaderTarget::Vertex => ("effect_vertex\0".to_string(), "vs_5_0\0"),
                    ShaderTarget::Fragment => ("effect_fragment\0".to_string(), "ps_5_0\0"),
                },
                _ => (
                    format!(
                        "{}_{}\0",
                        entry.as_str(),
                        match target {
                            ShaderTarget::Vertex => "vertex",
                            ShaderTarget::Fragment => "fragment",
                        }
                    ),
                    match target {
                        ShaderTarget::Vertex => "vs_4_1\0",
                        ShaderTarget::Fragment => "ps_4_1\0",
                    },
                ),
            };

            // The same runtime compile an app-supplied effect goes through —
            // this path just exists only in debug builds, where every gpui
            // shader is read from disk so a shader edit needs no rebuild.
            compile_hlsl_file(&shader_path, &entry, target).inspect_err(|error| {
                log::error!("Shader compile error: {error:#}");
            })
        }
    }

    #[cfg(not(debug_assertions))]
    include!(concat!(env!("OUT_DIR"), "/shaders_bytes.rs"));

    #[cfg(debug_assertions)]
    impl ShaderModule {
        pub(super) fn file(self, target: ShaderTarget) -> ShaderFile {
            match (self, target) {
                (Self::Effect(_), ShaderTarget::Vertex) => ShaderFile::EffectVertex,
                (Self::Effect(effect), ShaderTarget::Fragment) => {
                    ShaderFile::EffectFragment(effect)
                }
                _ => ShaderFile::Core,
            }
        }

        /// The `shaders.hlsl` entry-point PREFIX. Effects do not have one —
        /// their entry points are fixed (`effect_vertex`/`effect_fragment`) and
        /// live in different files — so this is unreachable for them.
        pub fn as_str(self) -> &'static str {
            match self {
                ShaderModule::Effect(effect) => effect.name(),
                ShaderModule::Quad => "quad",
                ShaderModule::Shadow => "shadow",
                ShaderModule::BlurDownsample => "blur_downsample",
                ShaderModule::BlurUpsample => "blur_upsample",
                ShaderModule::BlurRect => "blur_rect",
                ShaderModule::Underline => "underline",
                ShaderModule::PathTile => "path_tile",
                ShaderModule::MonochromeSprite => "monochrome_sprite",
                ShaderModule::SubpixelSprite => "subpixel_sprite",
                ShaderModule::PolychromeSprite => "polychrome_sprite",
                ShaderModule::VnLayer => "vn_layer",
                ShaderModule::VnUnderlay => "vn_underlay",
                ShaderModule::BackdropLinear => "backdrop_linear",
            }
        }
    }
}

#[cfg(test)]
mod app_effect_tests {
    use super::shader_resources::compile_hlsl_source;

    /// An app's effects reach fxc from memory, as from a payload; the built-ins' generated HLSL
    /// stands in for an app's, since the compiler makes both the same way.
    #[test]
    fn app_effects_compile_from_memory_for_d3d11_and_d3d12() -> anyhow::Result<()> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("effects");
        let app = gpui::AppEffects::from_dir(&dir).map_err(anyhow::Error::msg)?;
        let effects = app.effects();
        let names: Vec<_> = effects.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["frost", "noise", "glow"]);
        assert!(effects[0].needs_backdrop && !effects[1].needs_backdrop);
        for effect in effects {
            let (file, source) = effect.hlsl.get("HLSL")?;
            for target in ["ps_5_0\0", "ps_5_1\0"] {
                compile_hlsl_source(source, file, "effect_fragment\0", target)?;
            }
        }
        Ok(())
    }

    #[test]
    fn the_effect_vertex_stage_and_the_content_fragment_compile() -> anyhow::Result<()> {
        let source = concat!(
            "#define SK_CONTENT_FRAGMENT\n",
            include_str!("effects.hlsl")
        );
        for (vertex, fragment) in [("vs_5_0\0", "ps_5_0\0"), ("vs_5_1\0", "ps_5_1\0")] {
            compile_hlsl_source(source, "effects.hlsl", "effect_vertex\0", vertex)?;
            compile_hlsl_source(source, "effects.hlsl", "content_fragment\0", fragment)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod pipeline_tests {
    use super::*;

    #[cfg(debug_assertions)]
    #[::core::prelude::v1::test]
    fn new_windows_invalidate_only_shaders_whose_debug_sources_changed() -> Result<()> {
        use std::fs;

        let src = std::env::temp_dir().join(format!("gpui-shaders-{:016x}", rand::random::<u64>()));
        fs::create_dir(&src)?;
        let _cleanup = gpui_util::defer(|| {
            let _ = fs::remove_dir_all(&src);
        });
        let effects = src.join("generated");
        fs::create_dir(&effects)?;
        fs::write(src.join("shaders.hlsl"), "#include \"alpha.hlsl\"\n")?;
        fs::write(src.join("alpha.hlsl"), "float alpha = 1;\n")?;
        fs::write(src.join("effects.hlsl"), "float vertex;\n")?;
        for effect in EffectShader::ALL {
            fs::write(
                effects.join(format!("{}.hlsl", effect.name())),
                "float fragment;\n",
            )?;
        }

        let device = DirectXDevices::warp_for_test()?.device;
        let mut shaders = PipelineShaders::default();
        let frost = ShaderModule::Effect(EffectShader::Frost);
        let glow = ShaderModule::Effect(EffectShader::Glow);
        shaders.refresh_debug_sources(&src, &effects);
        for module in [ShaderModule::Quad, frost, glow] {
            shaders.module(&device, module)?;
        }
        shaders.refresh_debug_sources(&src, &effects);
        assert_eq!(shaders.modules.len(), 3);

        fs::write(src.join("alpha.hlsl"), "float alpha = 2;\n")?;
        fs::write(effects.join("frost.hlsl"), "float updated;\n")?;
        shaders.refresh_debug_sources(&src, &effects);
        assert_eq!(shaders.modules.len(), 1);
        assert!(shaders.modules.contains_key(&glow));
        assert!(shaders.effect_vertex.is_some());

        fs::write(src.join("effects.hlsl"), "float changed;\n")?;
        shaders.refresh_debug_sources(&src, &effects);
        assert!(shaders.modules.is_empty());
        assert!(shaders.effect_vertex.is_none());
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn windows_share_shaders_but_have_their_own_instance_buffers() -> Result<()> {
        let generation = DirectXDevices::warp_for_test()?;
        let window_pipeline = |devices: &DirectXDevices| {
            let window = DirectXRendererDevices::new(devices, true)?;
            PipelineState::<Quad>::new(&window, "quad", ShaderModule::Quad, 1, PipelineBlend::Alpha)
        };
        let first = window_pipeline(&generation)?;
        assert_eq!(
            generation.pipeline_shaders.lock().modules[&ShaderModule::Quad].fragment,
            first.fragment
        );
        let second = window_pipeline(&generation.clone())?;
        assert_eq!(first.vertex, second.vertex);
        assert_eq!(first.fragment, second.fragment);
        assert_eq!(first.blend_state, second.blend_state);
        assert_ne!(first.buffer, second.buffer);
        assert_ne!(first.view, second.view);

        let recovered = DirectXDevices::warp_for_test()?;
        assert!(recovered.pipeline_shaders.lock().modules.is_empty());
        let third = window_pipeline(&recovered)?;
        assert_ne!(first.vertex, third.vertex);
        assert_ne!(first.fragment, third.fragment);
        Ok(())
    }
}

/// vue-native fork: effect layers drawn by D3D11 (and, through the fixtures,
/// by D3D12): the same effects as gpui_wgpu's tests.
#[cfg(test)]
pub(crate) mod effect_layer_tests {
    use anyhow::Result;
    use gpui::*;

    /// `swap` shows its content with the channels rotated (green turns blue),
    /// or with its first parameter set, its first image where the content is;
    /// `count` shows the red of its history, and each step adds 0.25 to it.
    const LAYER_EFFECTS_HLSL: &str = r#"
        cbuffer GlobalParams: register(b0) {
            float4 gamma_ratios;
            float2 viewport_size;
            float2 contrast;
            uint4 pad;
        };
        struct Quad {
            uint order;
            uint effect_id;
            float4 bounds;
            float4 content_mask;
            float4 content_mask_radii;
            uint4 content_mask_shapes;
            float4 corner_radii;
            float params[32];
            float opacity;
            float time;
            float bleed;
            float backdrop_blur_radius;
            float scale;
            uint flags;
            uint4 corner_shapes;
            float backdrop_reach;
            uint pad;
        };
        StructuredBuffer<Quad> quads: register(t1);
        Texture2D<float4> image: register(t3);
        Texture2D<float4> content: register(t7);
        Texture2D<float4> history: register(t8);
        SamplerState clamp_sampler: register(s1);

        float4 effect_fragment(nointerpolation uint id: TEXCOORD0, float4 position: SV_Position): SV_Target {
            Quad quad = quads[id];
            bool step = (quad.flags & 8u) != 0u;
            float2 origin = quad.bounds.xy;
            float2 p = step ? origin + position.xy : position.xy;
            float4 last = float4(0.0, 0.0, 0.0, 0.0);
            if ((quad.flags & 4u) != 0u) {
                last = history.Load(int3(int2(p - origin), 0));
            }
            if (step) {
                return last + float4(0.25, 0.0, 0.0, 0.0);
            }
            if ((quad.flags & 4u) != 0u) {
                return float4(last.r, 0.0, 0.0, 1.0) * quad.opacity;
            }
            float4 shown = content.SampleLevel(clamp_sampler, p / viewport_size, 0.0);
            if (quad.params[0] > 0.5) {
                return image.Load(int3(0, 0, 0)) * shown.a * quad.opacity;
            }
            return float4(shown.b, shown.r, shown.g, shown.a) * quad.opacity;
        }
    "#;

    /// Installs `swap` as app effect 0 and `count` as app effect 1.
    pub(crate) fn install_layer_effects() -> Result<()> {
        reload_app_effects(
            AppEffects::new(
                "test",
                r#"{"schema": 14, "effects": [
                    {"name": "swap", "backdrop": false, "hlsl": "fx.hlsl"},
                    {"name": "count", "backdrop": false, "history": true, "hlsl": "fx.hlsl"}
                ]}"#,
                [("fx.hlsl".to_string(), LAYER_EFFECTS_HLSL.to_string())],
            )
            .map_err(anyhow::Error::msg)?,
        );
        Ok(())
    }

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    pub(crate) fn layer_effect(
        effect_id: u32,
        area: Bounds<ScaledPixels>,
        opacity: f32,
        flags: u32,
    ) -> EffectQuad {
        EffectQuad {
            effect_id,
            bounds: area,
            content_mask: ContentMask {
                bounds: rect(0., 0., 64., 64.),
                ..Default::default()
            },
            opacity,
            scale: 1.,
            flags,
            ..Default::default()
        }
    }

    /// A black page and an element, a green box and a white corner, that
    /// `swap` replaces with a yellow image on the left half and a magenta
    /// one on the right; with `images` false neither draw has one.
    pub(crate) fn stamped_element(images: bool) -> Scene {
        let mask = ContentMask {
            bounds: rect(0., 0., 64., 64.),
            ..Default::default()
        };
        let quad = |area, color: Rgba| Quad {
            bounds: area,
            background: color.into(),
            content_mask: mask.clone(),
            ..Default::default()
        };
        let stamp = |area, bgra: [u8; 4]| {
            let textures = images.then(|| {
                let buffer = image::RgbaImage::from_raw(1, 1, bgra.to_vec()).unwrap();
                let mut set = EffectTextureSet::default();
                set[0] = Some(EffectTexture {
                    image: std::sync::Arc::new(RenderImage::new(vec![image::Frame::new(buffer)])),
                    linear: false,
                });
                std::sync::Arc::new(set)
            });
            VnEffectDraw {
                quad: EffectQuad {
                    params: EffectQuad::params_from(&[1.]),
                    ..layer_effect(effect_id::COUNT, area, 1., EFFECT_FLAG_NEEDS_CONTENT)
                },
                history: 0,
                textures,
            }
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., 64., 64.), rgb(0x000000)));
        scene.vn_push_effect(VnEffectPaint {
            draws: vec![
                stamp(rect(0., 0., 32., 64.), [0, 255, 255, 255]),
                stamp(rect(32., 0., 32., 64.), [255, 0, 255, 255]),
            ],
            content: true,
            content_mask: mask.clone(),
        });
        scene.insert_primitive(quad(rect(16., 16., 32., 32.), rgb(0x00ff00)));
        scene.insert_primitive(quad(rect(0., 0., 8., 8.), rgb(0xffffff)));
        scene.vn_pop_isolation();
        scene.finish();
        scene
    }

    #[cfg(not(feature = "native-dx12"))]
    mod d3d11 {
        use super::*;
        use crate::directx_renderer::*;
        use std::sync::Arc;

        /// A renderer drawing into a composition swap chain no window shows.
        fn offscreen(width: u32, height: u32) -> Result<DirectXRenderer> {
            let devices = DirectXRendererDevices::new(&crate::DirectXDevices::new()?, true)?;
            let resources = DirectXResources::new(
                &devices,
                width,
                height,
                crate::HWND(std::ptr::null_mut()),
                false,
            )?;
            Ok(DirectXRenderer {
                hwnd: crate::HWND(std::ptr::null_mut()),
                atlas: Arc::new(DirectXAtlas::new(&devices.device, &devices.device_context)),
                globals: DirectXGlobalElements::new(&devices)?,
                pipelines: DirectXRenderPipelines::new(&devices)?,
                devices: Some(devices),
                resources: Some(resources),
                direct_composition: None,
                font_info: DirectXRenderer::get_font_info(),
                width,
                height,
                skip_draws: false,
                present_no_wait: false,
                vn_target: None,
                vn_histories: VnEffectHistories::default(),
                vn_effects: VnEffectFrame::default(),
                vn_snapshots: HashMap::default(),
                hdr_wanted: None,
                live_headroom: None,
                hdr_pipeline: None,
            })
        }

        fn mask() -> ContentMask<ScaledPixels> {
            ContentMask {
                bounds: rect(0., 0., 64., 64.),
                ..Default::default()
            }
        }

        fn quad(area: Bounds<ScaledPixels>, color: Rgba) -> Quad {
            Quad {
                bounds: area,
                background: color.into(),
                content_mask: mask(),
                ..Default::default()
            }
        }

        fn close(actual: [u8; 4], expected: [u8; 4], what: &str) {
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(actual, expected)| actual.abs_diff(expected) <= 2),
                "{what}: {actual:?}, expected {expected:?}"
            );
        }

        #[::core::prelude::v1::test]
        #[ignore = "requires a D3D11 adapter; run explicitly for renderer qualification"]
        fn d3d11_content_effect_draws_its_element_in_its_place_and_cross_fades_with_it()
        -> Result<()> {
            install_layer_effects()?;
            let scene = |draws: Vec<VnEffectDraw>| {
                let mut scene = Scene::default();
                scene.insert_primitive(quad(rect(0., 0., 64., 64.), rgb(0x000000)));
                scene.vn_push_effect(VnEffectPaint {
                    draws,
                    content: true,
                    content_mask: mask(),
                });
                scene.insert_primitive(quad(rect(16., 16., 32., 32.), rgb(0x00ff00)));
                scene.insert_primitive(quad(rect(0., 0., 8., 8.), rgb(0xffffff)));
                scene.vn_pop_isolation();
                scene.finish();
                scene
            };
            let swap = |opacity| VnEffectDraw {
                quad: layer_effect(
                    effect_id::COUNT,
                    rect(16., 16., 32., 32.),
                    opacity,
                    EFFECT_FLAG_NEEDS_CONTENT,
                ),
                history: 0,
                textures: None,
            };
            let mut renderer = offscreen(64, 64)?;
            let transparent = WindowBackgroundAppearance::Transparent;
            let image = renderer.render_to_image(&scene(vec![swap(1.)]), transparent)?;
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
                    rect(0., 0., 64., 64.),
                    0.5,
                    EFFECT_FLAG_NEEDS_CONTENT,
                ),
                history: 0,
                textures: None,
            };
            let image = renderer.render_to_image(&scene(vec![plain, swap(0.5)]), transparent)?;
            close(
                image.get_pixel(32, 32).0,
                [0, 64, 128, 255],
                "the shaded half over the plain half",
            );
            close(
                image.get_pixel(4, 4).0,
                [128, 128, 128, 255],
                "the plain half shows all of the content",
            );
            Ok(())
        }

        #[::core::prelude::v1::test]
        #[ignore = "requires a D3D11 adapter; run explicitly for renderer qualification"]
        fn d3d11_history_steps_at_most_at_the_step_rate_and_starts_over() -> Result<()> {
            install_layer_effects()?;
            let scene = |area: Bounds<ScaledPixels>, time: f32| {
                let mut scene = Scene::default();
                scene.insert_primitive(quad(rect(0., 0., 64., 64.), rgb(0x000000)));
                scene.vn_push_effect(VnEffectPaint {
                    draws: vec![VnEffectDraw {
                        quad: EffectQuad {
                            time,
                            ..layer_effect(effect_id::COUNT + 1, area, 1., EFFECT_FLAG_HISTORY)
                        },
                        history: 7,
                        textures: None,
                    }],
                    content: false,
                    content_mask: mask(),
                });
                scene.vn_pop_isolation();
                scene.finish();
                scene
            };
            let mut renderer = offscreen(64, 64)?;
            let mut shows = |scene: Scene, red: u8, what: &str| -> Result<()> {
                let image =
                    renderer.render_to_image(&scene, WindowBackgroundAppearance::Transparent)?;
                assert_eq!(image.get_pixel(8, 8).0, [0, 0, 0, 255], "outside the quad");
                close(image.get_pixel(32, 32).0, [red, 0, 0, 255], what);
                Ok(())
            };
            let area = rect(16., 16., 32., 32.);
            shows(scene(area, 0.), 0, "starts at zero")?;
            shows(scene(area, 1.), 64, "one step")?;
            shows(scene(area, 1.001), 128, "two")?;
            shows(scene(area, 1.002), 128, "too soon for a third")?;
            shows(
                scene(rect(16., 16., 30., 32.), 2.),
                0,
                "a new size starts over",
            )?;
            renderer.render_to_image(&Scene::default(), WindowBackgroundAppearance::Transparent)?;
            assert!(
                renderer.vn_histories.is_empty(),
                "a frame without it frees it"
            );
            Ok(())
        }

        #[::core::prelude::v1::test]
        #[ignore = "requires a D3D11 adapter; run explicitly for renderer qualification"]
        fn d3d11_hdr_output_preserves_signed_surfaces() -> Result<()> {
            use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, SIGNED_WIDTH};
            let mut renderer = offscreen(SIGNED_WIDTH, HEIGHT)?;
            let scene = hdr_tests::signed_scene(&*renderer.atlas)?;
            let opaque = WindowBackgroundAppearance::Opaque;
            let sdr = renderer.render_to_image(&scene, opaque)?;
            assert!(renderer.set_hdr_output(Some(HdrOutput {
                sdr_white: SDR_WHITE,
                content_headroom: 5.0,
            })));
            renderer.render(&scene, opaque)?;
            hdr_tests::check_signed(&sdr, &renderer.read_hdr_output()?)?;
            renderer.set_hdr_output(None);
            assert_eq!(renderer.render_to_image(&scene, opaque)?, sdr);
            Ok(())
        }

        #[::core::prelude::v1::test]
        #[ignore = "requires a D3D11 adapter; run explicitly for renderer qualification"]
        fn d3d11_hdr_output_keeps_sdr_at_sdr_white_and_passes_hdr_tiles_to_their_headroom()
        -> Result<()> {
            use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, WIDTH};
            let mut renderer = offscreen(WIDTH, HEIGHT)?;
            let scene = hdr_tests::scene(&*renderer.atlas)?;
            let opaque = WindowBackgroundAppearance::Opaque;
            let sdr = renderer.render_to_image(&scene, opaque)?;
            assert!(renderer.set_hdr_output(Some(HdrOutput {
                sdr_white: SDR_WHITE,
                content_headroom: 4.0,
            })));
            let encoded = renderer.render_to_image(&scene, opaque)?;
            hdr_tests::check(&sdr, &encoded, &renderer.read_hdr_output()?)?;
            renderer.set_hdr_output(None);
            let again = renderer.render_to_image(&scene, opaque)?;
            assert!(again == sdr, "back on SDR, every pixel is as before");
            Ok(())
        }

        #[::core::prelude::v1::test]
        #[ignore = "requires a D3D11 adapter; run explicitly for renderer qualification"]
        fn d3d11_hdr_output_is_bounded_by_the_live_headroom() -> Result<()> {
            use gpui::hdr_test_scene::{self as hdr_tests, HEIGHT, SDR_WHITE, WIDTH};
            let mut renderer = offscreen(WIDTH, HEIGHT)?;
            let scene = hdr_tests::scene(&*renderer.atlas)?;
            let opaque = WindowBackgroundAppearance::Opaque;
            assert!(renderer.set_hdr_output(Some(HdrOutput {
                sdr_white: SDR_WHITE,
                content_headroom: 4.0,
            })));
            renderer.vn_set_live_headroom(Some(2.0));
            renderer.render(&scene, opaque)?;
            hdr_tests::check_live_bound(&renderer.read_hdr_output()?, 2.0)?;
            // Without a live headroom the bound is the one asked for, through a resize too.
            renderer.vn_set_live_headroom(None);
            assert!(renderer.set_hdr_output(Some(HdrOutput {
                sdr_white: SDR_WHITE,
                content_headroom: 2.0,
            })));
            renderer.render(&scene, opaque)?;
            hdr_tests::check_live_bound(&renderer.read_hdr_output()?, 2.0)?;
            let px = |w: u32, h: u32| size(DevicePixels(w as i32), DevicePixels(h as i32));
            renderer.resize(px(WIDTH + 8, HEIGHT))?;
            renderer.resize(px(WIDTH, HEIGHT))?;
            renderer.render(&scene, opaque)?;
            hdr_tests::check_live_bound(&renderer.read_hdr_output()?, 2.0)?;
            // A new headroom asked for while HDR stays on moves the bound.
            assert!(renderer.set_hdr_output(Some(HdrOutput {
                sdr_white: SDR_WHITE,
                content_headroom: 1.5,
            })));
            renderer.render(&scene, opaque)?;
            hdr_tests::check_live_bound(&renderer.read_hdr_output()?, 1.5)
        }

        #[::core::prelude::v1::test]
        #[ignore = "requires a D3D11 adapter; run explicitly for renderer qualification"]
        fn d3d11_content_effect_samples_its_own_images() -> Result<()> {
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
    }
}
