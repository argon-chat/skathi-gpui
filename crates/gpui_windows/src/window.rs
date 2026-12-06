#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    cell::{Cell, RefCell},
    num::NonZeroIsize,
    path::PathBuf,
    rc::{Rc, Weak},
    sync::{Arc, Once, atomic::AtomicBool},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result};
use futures::channel::oneshot::{self, Receiver};
use gpui_util::ResultExt;
use raw_window_handle as rwh;
use smallvec::SmallVec;
use windows::{
    Win32::{
        Foundation::*,
        Graphics::Dwm::*,
        Graphics::Gdi::*,
        System::{
            Com::*, Diagnostics::Debug::MessageBeep, LibraryLoader::*, Ole::*, SystemServices::*,
        },
        UI::{Controls::*, HiDpi::*, Input::KeyboardAndMouse::*, Shell::*, WindowsAndMessaging::*},
    },
    core::*,
};

use crate::direct_manipulation::DirectManipulationHandler;
use crate::*;
use gpui::*;

pub(crate) struct WindowsWindow(pub Rc<WindowsWindowInner>);

impl std::ops::Deref for WindowsWindow {
    type Target = WindowsWindowInner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub struct WindowsWindowState {
    pub origin: Cell<Point<Pixels>>,
    pub logical_size: Cell<Size<Pixels>>,
    pub size_constraints: Cell<WindowSizeConstraints>,
    pub(crate) haptics: RefCell<crate::haptics::WindowHaptics>,
    opacity_layer: Cell<bool>,
    pub fullscreen_restore_bounds: Cell<Bounds<Pixels>>,
    pub border_offset: WindowBorderOffset,
    pub appearance: Cell<WindowAppearance>,
    pub background_appearance: Cell<WindowBackgroundAppearance>,
    pub scale_factor: Cell<f32>,
    pub restore_from_minimized: Cell<Option<Box<dyn FnMut(RequestFrameOptions)>>>,

    pub callbacks: Callbacks,
    pub frame_signal: Arc<PlatformFrameSignal>,
    pub input_handler: Cell<Option<PlatformInputHandler>>,
    pub ime_enabled: Cell<bool>,
    pub pending_surrogate: Cell<Option<u16>>,
    pub last_reported_modifiers: Cell<Option<Modifiers>>,
    pub last_reported_capslock: Cell<Option<Capslock>>,
    pub dead_keys: RefCell<Vec<(gpui::NativeKeyCode, Modifiers)>>,
    pub hovered: Cell<bool>,
    pub last_visibility: Cell<Option<WindowVisibility>>,
    pub direct_manipulation: DirectManipulationHandler,

    pub renderer: RefCell<DirectXRenderer>,
    /// Set when the next `draw_window` call must be treated as a forced
    /// render. Used after a GPU device-lost recovery, where the next frame
    /// must both re-enable drawing (via `mark_drawable`) and bypass the GPUI
    /// view cache (which would otherwise replay stale atlas tile references
    /// from the previous frame and panic in `DirectXAtlasTextures::texture`),
    /// and when a forced render was requested while another draw was in
    /// progress and had to be deferred.
    pub force_render_pending: Cell<bool>,

    pub click_state: ClickState,
    pub(crate) mouse_press: crate::mouse::MousePressState,
    pub current_cursor: Cell<Option<HCURSOR>>,
    /// Shared with [`WindowsPlatformState::cursor_visible`].
    pub cursor_visible: Arc<AtomicBool>,
    pub nc_button_pressed: Cell<Option<u32>>,
    pub(crate) maximizable: Cell<bool>,

    pub display: Cell<WindowsDisplay>,
    /// Flag to instruct the `VSyncProvider` thread to invalidate the directx devices
    /// as resizing them has failed, causing us to have lost at least the render target.
    pub invalidate_devices: Arc<AtomicBool>,
    /// Shared with [`WindowsPlatformState::draw_coordinator`] and every other window.
    pub(crate) draw_coordinator: Rc<DrawCoordinator>,
    fullscreen: Cell<Option<StyleAndBounds>>,
    initial_placement: Cell<Option<WindowOpenStatus>>,
    hwnd: HWND,
    pub(crate) a11y: RefCell<Option<A11yState>>,
    pub(crate) mouse_position: Cell<Option<Point<Pixels>>>,
    pub(crate) pointer_lock: crate::pointer_lock::PointerLock,
    pub(crate) pen: crate::pen::PenTracker,
    pub(crate) touch: crate::touch::TouchTracker,
    /// The placement read as `WM_DESTROY` arrived, once the window is being destroyed.
    pub(crate) destroyed: Cell<Option<(Bounds<Pixels>, bool)>>,
}

pub(crate) struct WindowsWindowInner {
    hwnd: HWND,
    pub(crate) document_drag:
        RefCell<Option<(crate::drag_source::DragData, Box<dyn FnOnce(DropOperation)>)>>,
    pub(crate) window_move_pending: Cell<bool>,
    pub(crate) size_move_loop: Cell<bool>,
    pub(crate) dialog_owner: Rc<crate::dialog::DialogOwner>,
    drop_target_helper: IDropTargetHelper,
    pub(crate) state: WindowsWindowState,
    system_settings: WindowsSystemSettings,
    pub(crate) handle: AnyWindowHandle,
    pub(crate) hide_title_bar: bool,
    pub(crate) is_popup: bool,
    pub(crate) is_movable: bool,
    pub(crate) is_resizable: bool,
    pub(crate) is_minimizable: bool,
    pub(crate) executor: ForegroundExecutor,
    pub(crate) validation_number: usize,
    pub(crate) main_receiver: PriorityQueueReceiver<RunnableVariant>,
    pub(crate) platform_window_handle: HWND,
    pub(crate) parent_hwnd: Option<HWND>,
    pub(crate) touch_keyboard: crate::touch_keyboard::TouchKeyboard,
}

impl WindowsWindowState {
    fn new(
        hwnd: HWND,
        directx_devices: Option<&DirectXDevices>,
        window_params: &CREATESTRUCTW,
        current_cursor: Option<HCURSOR>,
        cursor_visible: Arc<AtomicBool>,
        display: WindowsDisplay,
        min_size: Option<Size<Pixels>>,
        appearance: WindowAppearance,
        disable_direct_composition: bool,
        invalidate_devices: Arc<AtomicBool>,
        draw_coordinator: Rc<DrawCoordinator>,
    ) -> Result<Self> {
        let scale_factor = {
            let monitor_dpi = unsafe { GetDpiForWindow(hwnd) } as f32;
            crate::util::dpi_scale_factor(monitor_dpi)
        };
        let origin = logical_point(window_params.x as f32, window_params.y as f32, scale_factor);
        let logical_size = {
            let physical_size = size(
                DevicePixels(window_params.cx),
                DevicePixels(window_params.cy),
            );
            physical_size.to_pixels(scale_factor)
        };
        let fullscreen_restore_bounds = Bounds {
            origin,
            size: logical_size,
        };
        let border_offset = WindowBorderOffset::default();
        let restore_from_minimized = None;
        let renderer = match directx_devices {
            Some(devices) => DirectXRenderer::new(hwnd, devices, disable_direct_composition),
            None => DirectXRenderer::without_device(hwnd, disable_direct_composition),
        }
        .context("Creating DirectX renderer")?;
        let callbacks = Callbacks::default();
        let input_handler = None;
        let pending_surrogate = None;
        let last_reported_modifiers = None;
        let last_reported_capslock = None;
        let hovered = false;
        let click_state = ClickState::new();
        let nc_button_pressed = None;
        let fullscreen = None;
        let initial_placement = None;

        let direct_manipulation = DirectManipulationHandler::new(hwnd, scale_factor)
            .context("initializing Direct Manipulation")?;

        Ok(Self {
            origin: Cell::new(origin),
            logical_size: Cell::new(logical_size),
            fullscreen_restore_bounds: Cell::new(fullscreen_restore_bounds),
            border_offset,
            appearance: Cell::new(appearance),
            background_appearance: Cell::new(WindowBackgroundAppearance::Opaque),
            scale_factor: Cell::new(scale_factor),
            restore_from_minimized: Cell::new(restore_from_minimized),
            size_constraints: Cell::new(WindowSizeConstraints {
                min: min_size,
                ..Default::default()
            }),
            haptics: RefCell::default(),
            opacity_layer: Cell::new(false),
            callbacks,
            frame_signal: Arc::new(PlatformFrameSignal::new()),
            input_handler: Cell::new(input_handler),
            ime_enabled: Cell::new(true),
            pending_surrogate: Cell::new(pending_surrogate),
            last_reported_modifiers: Cell::new(last_reported_modifiers),
            last_reported_capslock: Cell::new(last_reported_capslock),
            dead_keys: RefCell::default(),
            hovered: Cell::new(hovered),
            last_visibility: Cell::new(None),
            renderer: RefCell::new(renderer),
            force_render_pending: Cell::new(false),
            click_state,
            mouse_press: Default::default(),
            current_cursor: Cell::new(current_cursor),
            cursor_visible,
            nc_button_pressed: Cell::new(nc_button_pressed),
            maximizable: Cell::new(true),
            display: Cell::new(display),
            fullscreen: Cell::new(fullscreen),
            initial_placement: Cell::new(initial_placement),
            hwnd,
            invalidate_devices,
            draw_coordinator,
            direct_manipulation,
            a11y: RefCell::new(None),
            mouse_position: Cell::new(None),
            pointer_lock: Default::default(),
            pen: Default::default(),
            touch: Default::default(),
            destroyed: Cell::new(None),
        })
    }

    #[inline]
    pub(crate) fn is_fullscreen(&self) -> bool {
        self.fullscreen.get().is_some()
    }

    pub(crate) fn is_maximized(&self) -> bool {
        !self.is_fullscreen() && unsafe { IsZoomed(self.hwnd) }.as_bool()
    }

    fn bounds(&self) -> Bounds<Pixels> {
        Bounds {
            origin: self.origin.get(),
            size: self.logical_size.get(),
        }
    }

    // Calculate the bounds used for saving and whether the window is maximized.
    pub(crate) fn calculate_window_bounds(&self) -> (Bounds<Pixels>, bool) {
        if let Some(last) = self.destroyed.get() {
            return last;
        }
        let placement = unsafe {
            let mut placement = WINDOWPLACEMENT {
                length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
                ..Default::default()
            };
            GetWindowPlacement(self.hwnd, &mut placement)
                .context("failed to get window placement")
                .log_err();
            placement
        };
        (
            calculate_client_rect(
                placement.rcNormalPosition,
                &self.border_offset,
                self.scale_factor.get(),
            ),
            placement.showCmd == SW_SHOWMAXIMIZED.0 as u32,
        )
    }

    fn window_bounds(&self) -> WindowBounds {
        let (bounds, maximized) = self.calculate_window_bounds();

        if self.is_fullscreen() {
            WindowBounds::Fullscreen(self.fullscreen_restore_bounds.get())
        } else if maximized {
            WindowBounds::Maximized(bounds)
        } else {
            WindowBounds::Windowed(bounds)
        }
    }

    /// get the logical size of the app's drawable area.
    ///
    /// Currently, GPUI uses the logical size of the app to handle mouse interactions (such as
    /// whether the mouse collides with other elements of GPUI).
    fn content_size(&self) -> Size<Pixels> {
        self.logical_size.get()
    }
}

impl WindowsWindowInner {
    /// Whether the window is being presented: shown and not minimized. Windows
    /// has no notification for a window fully covered by other windows, so
    /// that case reports `Visible`.
    pub(crate) fn visibility(&self) -> WindowVisibility {
        if is_window_presentable(self.hwnd) {
            WindowVisibility::Visible
        } else {
            WindowVisibility::Hidden
        }
    }

    fn new(context: &mut WindowCreateContext, hwnd: HWND, cs: &CREATESTRUCTW) -> Result<Rc<Self>> {
        let state = WindowsWindowState::new(
            hwnd,
            context.directx_devices.as_ref(),
            cs,
            context.current_cursor,
            context.cursor_visible.clone(),
            context.display,
            context.min_size,
            context.appearance,
            context.disable_direct_composition,
            context.invalidate_devices.clone(),
            context.draw_coordinator.clone(),
        )?;

        Ok(Rc::new(Self {
            hwnd,
            dialog_owner: crate::dialog::DialogOwner::new(hwnd),
            drop_target_helper: context.drop_target_helper.clone(),
            document_drag: RefCell::new(None),
            window_move_pending: Cell::new(false),
            size_move_loop: Cell::new(false),
            state,
            handle: context.handle,
            hide_title_bar: context.hide_title_bar,
            is_popup: context.is_popup,
            is_movable: context.is_movable,
            is_resizable: context.is_resizable,
            is_minimizable: context.is_minimizable,
            executor: context.executor.clone(),
            validation_number: context.validation_number,
            main_receiver: context.main_receiver.clone(),
            platform_window_handle: context.platform_window_handle,
            system_settings: WindowsSystemSettings::new(),
            parent_hwnd: context.parent_hwnd,
            touch_keyboard: crate::touch_keyboard::TouchKeyboard::new(
                hwnd,
                context.validation_number,
            ),
        }))
    }

    fn toggle_fullscreen(self: &Rc<Self>) {
        let this = self.clone();
        self.executor
            .spawn(async move {
                let StyleAndBounds {
                    style,
                    x,
                    y,
                    cx,
                    cy,
                } = match this.state.fullscreen.take() {
                    Some(state) => state,
                    None => {
                        let (window_bounds, _) = this.state.calculate_window_bounds();
                        this.state.fullscreen_restore_bounds.set(window_bounds);

                        let style =
                            WINDOW_STYLE(unsafe { get_window_long(this.hwnd, GWL_STYLE) } as _);
                        let mut rc = RECT::default();
                        unsafe { GetWindowRect(this.hwnd, &mut rc) }
                            .context("failed to get window rect")
                            .log_err();
                        let _ = this.state.fullscreen.set(Some(StyleAndBounds {
                            style,
                            x: rc.left,
                            y: rc.top,
                            cx: rc.right - rc.left,
                            cy: rc.bottom - rc.top,
                        }));
                        let style = style
                            & !(WS_THICKFRAME
                                | WS_SYSMENU
                                | WS_MAXIMIZEBOX
                                | WS_MINIMIZEBOX
                                | WS_CAPTION);
                        let physical_bounds = this.state.display.get().physical_bounds();
                        StyleAndBounds {
                            style,
                            x: physical_bounds.left().0,
                            y: physical_bounds.top().0,
                            cx: physical_bounds.size.width.0,
                            cy: physical_bounds.size.height.0,
                        }
                    }
                };
                set_non_rude_hwnd(this.hwnd, !this.state.is_fullscreen());
                unsafe { set_window_long(this.hwnd, GWL_STYLE, style.0 as isize) };
                unsafe {
                    SetWindowPos(
                        this.hwnd,
                        None,
                        x,
                        y,
                        cx,
                        cy,
                        SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOZORDER,
                    )
                }
                .log_err();
            })
            .detach();
    }

    fn set_window_placement(self: &Rc<Self>) -> Result<()> {
        let Some(open_status) = self.state.initial_placement.take() else {
            return Ok(());
        };
        match open_status.state {
            WindowOpenState::Maximized => unsafe {
                SetWindowPlacement(self.hwnd, &open_status.placement)
                    .context("failed to set window placement")?;
                ShowWindowAsync(self.hwnd, SW_MAXIMIZE).ok()?;
            },
            WindowOpenState::Fullscreen => {
                unsafe {
                    SetWindowPlacement(self.hwnd, &open_status.placement)
                        .context("failed to set window placement")?
                };
                self.toggle_fullscreen();
            }
            WindowOpenState::Windowed => unsafe {
                SetWindowPlacement(self.hwnd, &open_status.placement)
                    .context("failed to set window placement")?;
            },
        }
        Ok(())
    }

    pub(crate) fn system_settings(&self) -> &WindowsSystemSettings {
        &self.system_settings
    }
}

#[derive(Default)]
pub(crate) struct Callbacks {
    pub(crate) request_frame: Cell<Option<Box<dyn FnMut(RequestFrameOptions)>>>,
    pub(crate) input: crate::mouse::WindowInput,
    pub(crate) active_status_change: Cell<Option<Box<dyn FnMut(bool)>>>,
    pub(crate) visibility_change: Cell<Option<Box<dyn FnMut(WindowVisibility)>>>,
    pub(crate) hovered_status_change: Cell<Option<Box<dyn FnMut(bool)>>>,
    pub(crate) resize: Cell<Option<Box<dyn FnMut(Size<Pixels>, f32)>>>,
    pub(crate) moved: Cell<Option<Box<dyn FnMut()>>>,
    pub(crate) display_changed: Cell<Option<Box<dyn FnMut()>>>,
    pub(crate) should_close: Cell<Option<Box<dyn FnMut() -> bool>>>,
    pub(crate) close: Cell<Option<Box<dyn FnOnce()>>>,
    pub(crate) hit_test_window_control:
        Cell<Option<Box<dyn FnMut(Option<Point<Pixels>>) -> Option<WindowControlArea>>>>,
    pub(crate) appearance_changed: Cell<Option<Box<dyn FnMut()>>>,
    pub(crate) vn_composition_committed: Cell<Option<Box<dyn FnMut()>>>,
}

struct WindowCreateContext {
    inner: Option<Result<Rc<WindowsWindowInner>>>,
    handle: AnyWindowHandle,
    hide_title_bar: bool,
    is_popup: bool,
    display: WindowsDisplay,
    is_movable: bool,
    is_resizable: bool,
    is_minimizable: bool,
    min_size: Option<Size<Pixels>>,
    executor: ForegroundExecutor,
    current_cursor: Option<HCURSOR>,
    cursor_visible: Arc<AtomicBool>,
    drop_target_helper: IDropTargetHelper,
    validation_number: usize,
    main_receiver: PriorityQueueReceiver<RunnableVariant>,
    platform_window_handle: HWND,
    appearance: WindowAppearance,
    disable_direct_composition: bool,
    directx_devices: Option<DirectXDevices>,
    invalidate_devices: Arc<AtomicBool>,
    draw_coordinator: Rc<DrawCoordinator>,
    parent_hwnd: Option<HWND>,
}

impl WindowsWindow {
    fn queue_drag(
        &self,
        data: crate::drag_source::DragData,
        done: Box<dyn FnOnce(DropOperation)>,
    ) -> bool {
        if !self.can_start_document_drag() {
            return false;
        }
        self.document_drag.replace(Some((data, done)));
        // OLE's nested loop may dispatch a drop back to this window.
        if unsafe {
            PostMessageW(
                Some(self.hwnd),
                crate::events::WM_GPUI_DOCUMENT_DRAG,
                WPARAM(0),
                LPARAM(0),
            )
        }
        .is_err()
        {
            self.document_drag.take();
            return false;
        }
        true
    }

    fn vn_composition_committed(&self) {
        let callbacks = &self.state.callbacks.vn_composition_committed;
        if let Some(mut callback) = callbacks.take() {
            callback();
            if let Some(newer) = callbacks.take() {
                callbacks.set(Some(newer));
            } else {
                callbacks.set(Some(callback));
            }
        }
    }

    pub(crate) fn new(
        handle: AnyWindowHandle,
        params: WindowParams,
        creation_info: WindowCreationInfo,
    ) -> Result<Self> {
        // Native popups are not implemented on Windows yet. Rejecting lets callers fall back to
        // gpui's in-window popovers.
        if let WindowKind::AnchoredPopup(_) = params.kind {
            return Err(popup::PopupNotSupportedError.into());
        }

        let WindowCreationInfo {
            icon,
            executor,
            current_cursor,
            cursor_visible,
            drop_target_helper,
            validation_number,
            main_receiver,
            platform_window_handle,
            disable_direct_composition,
            directx_devices,
            invalidate_devices,
            draw_coordinator,
        } = creation_info;
        register_window_class(icon);
        let parent_hwnd = if params.kind == WindowKind::Dialog {
            let parent_window = unsafe { GetActiveWindow() };
            if parent_window.is_invalid() {
                None
            } else {
                // Disable the parent window to make this dialog modal
                unsafe {
                    EnableWindow(parent_window, false).as_bool();
                };
                Some(parent_window)
            }
        } else {
            None
        };
        let hide_title_bar = params
            .titlebar
            .as_ref()
            .map(|titlebar| titlebar.appears_transparent)
            .unwrap_or(true);
        let window_name = HSTRING::from(
            params
                .titlebar
                .as_ref()
                .and_then(|titlebar| titlebar.title.as_ref())
                .map(|title| title.as_ref())
                .unwrap_or(""),
        );

        let (mut dwexstyle, dwstyle) = if params.kind == WindowKind::PopUp {
            (WS_EX_TOOLWINDOW | WS_EX_TOPMOST, WINDOW_STYLE(0x0))
        } else {
            let mut dwstyle = WS_SYSMENU;

            if params.is_resizable {
                dwstyle |= WS_THICKFRAME | WS_MAXIMIZEBOX;
            }

            if params.is_minimizable {
                dwstyle |= WS_MINIMIZEBOX;
            }
            let dwexstyle = if params.kind == WindowKind::Dialog {
                dwstyle |= WS_POPUP | WS_CAPTION;
                WS_EX_DLGMODALFRAME
            } else {
                WS_EX_APPWINDOW
            };

            // OS-drawn chrome. `TitlebarOptions::appears_transparent == false`
            // means "the OS owns the caption", but until now nothing acted on
            // that for a normal window: `WS_CAPTION` appeared only in the
            // Dialog branch, so `appears_transparent: false` produced a thick
            // resize frame with NO titlebar at all — strictly worse than either
            // real mode.
            //
            // The rest of the plumbing was already conditional on
            // `hide_title_bar` and already does the right thing here:
            // `handle_calc_client_size` falls through to `DefWindowProcW` (so
            // the caption gets its own non-client band), and
            // `handle_hit_test_msg` stops synthesising the top resize strip and
            // lets `DefWindowProcW` answer HTCAPTION / HTMINBUTTON /
            // HTMAXBUTTON / HTCLOSE. `WindowBorderOffset::update` measures
            // `GetWindowRect - GetClientRect` at runtime, so the caption band
            // is accounted for in the bounds without a constant anywhere.
            if !hide_title_bar {
                dwstyle |= WS_CAPTION;
            }

            (dwexstyle, dwstyle)
        };
        if !disable_direct_composition {
            dwexstyle |= WS_EX_NOREDIRECTIONBITMAP;
        }

        let hinstance = get_module_handle();
        let display = if let Some(display_id) = params.display_id {
            WindowsDisplay::new(display_id)
        } else {
            WindowsDisplay::containing(params.bounds)
        }
        .or_else(WindowsDisplay::primary_monitor)
        .context("failed to find any monitor")?;
        let appearance = system_appearance().unwrap_or_default();
        let mut context = WindowCreateContext {
            inner: None,
            handle,
            hide_title_bar,
            is_popup: params.kind == WindowKind::PopUp,
            display,
            is_movable: params.is_movable,
            is_resizable: params.is_resizable,
            is_minimizable: params.is_minimizable,
            min_size: params.window_min_size,
            executor,
            current_cursor,
            cursor_visible,
            drop_target_helper,
            validation_number,
            main_receiver,
            platform_window_handle,
            appearance,
            disable_direct_composition,
            directx_devices,
            invalidate_devices,
            draw_coordinator,
            parent_hwnd,
        };
        let creation_result = unsafe {
            CreateWindowExW(
                dwexstyle,
                WINDOW_CLASS_NAME,
                &window_name,
                dwstyle,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                parent_hwnd,
                None,
                Some(hinstance.into()),
                Some(&context as *const _ as *const _),
            )
        };

        // Failure to create a `WindowsWindowState` can cause window creation to fail,
        // so check the inner result first.
        let this = context.inner.take().transpose()?;
        let hwnd = creation_result?;
        let this = this.unwrap();

        register_drag_drop(&this)?;
        set_non_rude_hwnd(hwnd, true);
        crate::pen::disable_feedback(hwnd);
        configure_dwm_dark_mode(hwnd, appearance);
        this.state.border_offset.update(hwnd)?;
        let placement =
            retrieve_window_placement(hwnd, display, params.bounds, &this.state.border_offset)?;
        if params.show {
            let mut placement = placement;
            if !params.focus {
                placement.showCmd = SW_SHOWNOACTIVATE.0 as u32;
            }
            unsafe { SetWindowPlacement(hwnd, &placement)? };
        } else {
            // CW_USEDEFAULT chose the creation geometry. Apply the requested
            // restore rectangle while still hidden, before GPUI registers its
            // resize callback and reads content_size for the first scene.
            // Retain the original show command/mode for the eventual reveal.
            unsafe { SetWindowPlacement(hwnd, &hidden_initial_placement(placement))? };
            this.state.initial_placement.set(Some(WindowOpenStatus {
                placement,
                state: WindowOpenState::Windowed,
            }));
        }

        Ok(Self(this))
    }

    pub(crate) fn get_raw_handle(&self) -> HWND {
        self.0.hwnd
    }
}

impl rwh::HasWindowHandle for WindowsWindow {
    fn window_handle(&self) -> std::result::Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let raw = rwh::Win32WindowHandle::new(unsafe {
            NonZeroIsize::new_unchecked(self.0.hwnd.0 as isize)
        })
        .into();
        Ok(unsafe { rwh::WindowHandle::borrow_raw(raw) })
    }
}

impl rwh::HasDisplayHandle for WindowsWindow {
    fn display_handle(&self) -> std::result::Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::windows())
    }
}

impl Drop for WindowsWindow {
    fn drop(&mut self) {
        self.0.state.callbacks.input.take();
        if let Some((_, done)) = self.document_drag.take() {
            done(DropOperation::None);
        }
        self.0.dialog_owner.close();
        // gpui has let go of the window: what destroying it reports has nothing to notify.
        let callbacks = &self.0.state.callbacks;
        callbacks.request_frame.take();
        callbacks.active_status_change.take();
        callbacks.visibility_change.take();
        callbacks.hovered_status_change.take();
        callbacks.resize.take();
        callbacks.moved.take();
        callbacks.display_changed.take();
        callbacks.appearance_changed.take();
        if self.0.state.destroyed.get().is_some() {
            return;
        }
        unsafe { ShowWindowAsync(self.0.hwnd, SW_HIDE).ok().log_err() };
        // clone this `Rc` to prevent early release of the pointer
        let this = self.0.clone();
        self.0
            .executor
            .spawn(async move {
                this.dialog_owner.when_idle().await;
                if this.state.destroyed.get().is_none() {
                    unsafe { DestroyWindow(this.hwnd).log_err() };
                }
            })
            .detach();
    }
}

impl PlatformWindow for WindowsWindow {
    fn is_external_drag_point_covered(&self, position: Point<Pixels>) -> bool {
        let scale = self.scale_factor();
        let mut at = POINT {
            x: (f32::from(position.x) * scale).round() as i32,
            y: (f32::from(position.y) * scale).round() as i32,
        };
        unsafe {
            ClientToScreen(self.hwnd, &mut at).as_bool()
                && GetAncestor(WindowFromPoint(at), GA_ROOT) != self.hwnd
        }
    }

    fn can_start_external_drag(&self) -> bool {
        self.can_start_document_drag()
    }

    fn start_external_drag(&self, payload: &ExternalDragPayload) -> bool {
        let ExternalDragPayload::Files(paths) = payload;
        if paths.entries().is_empty() {
            return false;
        }
        let window = Rc::downgrade(&self.0);
        self.queue_drag(
            crate::drag_source::DragData::Files(paths.clone()),
            Box::new(move |_| {
                if let Some(window) = window.upgrade()
                    && let Some(mut input) = window.state.callbacks.input.take()
                {
                    input(PlatformInput::FileDrop(FileDropEvent::Ended));
                    window.state.callbacks.input.set(Some(input));
                }
            }),
        )
    }

    fn can_start_document_drag(&self) -> bool {
        crate::mouse::primary_button_down()
            && self.document_drag.borrow().is_none()
            && !self.size_move_loop.get()
    }

    fn start_document_drag(
        &self,
        data: PlatformDragData,
        done: Box<dyn FnOnce(DropOperation)>,
    ) -> bool {
        data.allowed != 0 && self.queue_drag(crate::drag_source::DragData::Document(data), done)
    }

    fn start_window_move(&self) {
        // The system move loop is modal. Entered from here it would run inside the caller's input
        // dispatch or frame, and the window could not draw until the button came up.
        if !self.is_movable || self.window_move_pending.replace(true) {
            return;
        }
        if unsafe {
            PostMessageW(
                Some(self.hwnd),
                crate::events::WM_GPUI_WINDOW_MOVE,
                WPARAM(0),
                LPARAM(0),
            )
        }
        .is_err()
        {
            self.window_move_pending.set(false);
        }
    }

    fn start_window_resize(&self, edge: ResizeEdge) {
        // Modal like the move loop, so it starts from the posted message too.
        if !self.is_resizable || self.window_move_pending.replace(true) {
            return;
        }
        let wmsz = match edge {
            ResizeEdge::Left => WMSZ_LEFT,
            ResizeEdge::Right => WMSZ_RIGHT,
            ResizeEdge::Top => WMSZ_TOP,
            ResizeEdge::TopLeft => WMSZ_TOPLEFT,
            ResizeEdge::TopRight => WMSZ_TOPRIGHT,
            ResizeEdge::Bottom => WMSZ_BOTTOM,
            ResizeEdge::BottomLeft => WMSZ_BOTTOMLEFT,
            ResizeEdge::BottomRight => WMSZ_BOTTOMRIGHT,
        };
        if unsafe {
            PostMessageW(
                Some(self.hwnd),
                crate::events::WM_GPUI_WINDOW_RESIZE,
                WPARAM(wmsz as usize),
                LPARAM(0),
            )
        }
        .is_err()
        {
            self.window_move_pending.set(false);
        }
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.state.bounds()
    }

    fn is_maximized(&self) -> bool {
        self.state.is_maximized()
    }

    fn window_bounds(&self) -> WindowBounds {
        self.state.window_bounds()
    }

    /// get the logical size of the app's drawable area.
    ///
    /// Currently, GPUI uses the logical size of the app to handle mouse interactions (such as
    /// whether the mouse collides with other elements of GPUI).
    fn content_size(&self) -> Size<Pixels> {
        self.state.content_size()
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let hwnd = self.0.hwnd;
        let bounds = gpui::bounds(self.bounds().origin, size).to_device_pixels(self.scale_factor());
        let rect = calculate_window_rect(bounds, &self.state.border_offset);

        self.0
            .executor
            .spawn(async move {
                unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        bounds.origin.x.0,
                        bounds.origin.y.0,
                        rect.right - rect.left,
                        rect.bottom - rect.top,
                        SWP_NOMOVE,
                    )
                    .context("unable to set window content size")
                    .log_err();
                }
            })
            .detach();
    }

    fn scale_factor(&self) -> f32 {
        self.state.scale_factor.get()
    }

    fn appearance(&self) -> WindowAppearance {
        self.state.appearance.get()
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(Rc::new(self.state.display.get()))
    }

    fn mouse_position(&self) -> Point<Pixels> {
        let scale_factor = self.scale_factor();
        let point = unsafe {
            let mut point: POINT = std::mem::zeroed();
            GetCursorPos(&mut point)
                .context("unable to get cursor position")
                .log_err();
            if self.0.state.destroyed.get().is_none() {
                ScreenToClient(self.0.hwnd, &mut point).ok().log_err();
            }
            point
        };
        logical_point(point.x as f32, point.y as f32, scale_factor)
    }

    fn modifiers(&self) -> Modifiers {
        current_modifiers()
    }

    fn capslock(&self) -> Capslock {
        current_capslock()
    }

    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        self.state.input_handler.set(Some(input_handler));
    }

    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.state.input_handler.take()
    }

    fn set_text_input_configuration(&mut self, configuration: gpui::TextInputConfiguration) {
        self.0.touch_keyboard.set_configuration(&configuration);
    }

    fn show_soft_keyboard(&self) {
        self.0.touch_keyboard.request(true);
    }

    fn hide_soft_keyboard(&self) {
        self.0.touch_keyboard.request(false);
    }

    fn insets(&self) -> gpui::WindowInsets {
        let height = self.state.logical_size.get().height.as_f32();
        self.0.touch_keyboard.insets(height)
    }

    fn on_insets_changed(&self, callback: Box<dyn FnMut(gpui::WindowInsets)>) {
        self.0.touch_keyboard.insets_changed.set(Some(callback));
    }

    fn prompt(
        &self,
        level: PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> Option<Receiver<usize>> {
        let (mut done_tx, done_rx) = oneshot::channel();
        let msg = msg.to_string();
        let detail_string = detail.map(|detail| detail.to_string());
        let answers = answers.to_vec();
        let dialog = crate::dialog::show_dialog(
            Some(self.0.dialog_owner.clone()),
            &self.0.executor,
            move |handle| {
                unsafe {
                    let mut config = TASKDIALOGCONFIG::default();
                    config.cbSize = std::mem::size_of::<TASKDIALOGCONFIG>() as _;
                    config.hwndParent = handle;
                    config.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION;
                    let title;
                    let main_icon;
                    match level {
                        PromptLevel::Info => {
                            title = windows::core::w!("Info");
                            main_icon = TD_INFORMATION_ICON;
                        }
                        PromptLevel::Warning => {
                            title = windows::core::w!("Warning");
                            main_icon = TD_WARNING_ICON;
                        }
                        PromptLevel::Critical => {
                            title = windows::core::w!("Critical");
                            main_icon = TD_ERROR_ICON;
                        }
                    };
                    config.pszWindowTitle = title;
                    config.Anonymous1.pszMainIcon = main_icon;
                    let instruction = HSTRING::from(msg);
                    config.pszMainInstruction = PCWSTR::from_raw(instruction.as_ptr());
                    let hints_encoded;
                    if let Some(ref hints) = detail_string {
                        hints_encoded = HSTRING::from(hints);
                        config.pszContent = PCWSTR::from_raw(hints_encoded.as_ptr());
                    };
                    let mut button_id_map = Vec::with_capacity(answers.len());
                    let mut buttons = Vec::new();
                    let mut btn_encoded = Vec::new();
                    for (index, btn) in answers.iter().enumerate() {
                        let encoded = HSTRING::from(btn.label().as_ref());
                        let button_id = match btn {
                            PromptButton::Ok(_) => IDOK.0,
                            PromptButton::Cancel(_) => IDCANCEL.0,
                            // the first few low integer values are reserved for known buttons
                            // so for simplicity we just go backwards from -1
                            PromptButton::Other(_) => -(index as i32) - 1,
                        };
                        button_id_map.push(button_id);
                        buttons.push(TASKDIALOG_BUTTON {
                            nButtonID: button_id,
                            pszButtonText: PCWSTR::from_raw(encoded.as_ptr()),
                        });
                        btn_encoded.push(encoded);
                    }
                    config.cButtons = buttons.len() as _;
                    config.pButtons = buttons.as_ptr();

                    config.pfCallback = Some(crate::dialog::task_dialog_callback);
                    config.lpCallbackData = button_id_map.contains(&IDCANCEL.0) as isize;
                    let mut res = std::mem::zeroed();
                    TaskDialogIndirect(&config, Some(&mut res), None, None)
                        .context("unable to create task dialog")?;
                    Ok(button_id_map.iter().position(|&button_id| button_id == res))
                }
            },
        );
        self.0
            .executor
            .spawn(async move {
                if let futures::future::Either::Left((result, _)) =
                    futures::future::select(dialog, done_tx.cancellation()).await
                    && let Some(Some(clicked)) = result
                        .context("native dialog thread stopped")
                        .and_then(|result| result)
                        .log_err()
                {
                    done_tx.send(clicked).ok();
                }
            })
            .detach();

        Some(done_rx)
    }

    fn show_window(
        &self,
        activate: bool,
        should_show: Box<dyn FnOnce() -> bool>,
        completed: Box<dyn FnOnce(bool)>,
    ) -> bool {
        if !unsafe { IsWindow(Some(self.0.hwnd)) }.as_bool() {
            return false;
        }
        // Placement can synchronously send WM_SIZE. Run outside the caller's
        // App update so GPUI can accept those callbacks, just like activate.
        // A queued reveal must not keep a closed window alive or revive its HWND.
        let window = Rc::downgrade(&self.0);
        self.0
            .executor
            .spawn(async move {
                let Some(window) = window.upgrade() else {
                    completed(false);
                    return;
                };
                if !unsafe { IsWindow(Some(window.hwnd)) }.as_bool() || !should_show() {
                    completed(false);
                    return;
                }
                if let Some(mut status) = window.state.initial_placement.take() {
                    let Some(command) =
                        initial_show_command(status.state, status.placement.showCmd, activate)
                    else {
                        // Win32 has no nonactivating maximize command. Keep the
                        // requested placement intact instead of silently showing
                        // a maximized/fullscreen window as an ordinary one.
                        window.state.initial_placement.set(Some(status));
                        completed(false);
                        return;
                    };
                    status.placement.showCmd = command.0 as u32;
                    if let Err(error) =
                        unsafe { SetWindowPlacement(window.hwnd, &status.placement) }
                    {
                        window.state.initial_placement.set(Some(status));
                        log::error!("failed to show prepared window: {error}");
                        completed(false);
                        return;
                    }
                    if matches!(status.state, WindowOpenState::Fullscreen) {
                        window.toggle_fullscreen();
                    }
                } else {
                    // This task already runs on the HWND's foreground thread. Use
                    // the synchronous call so completion really follows visibility.
                    unsafe {
                        let _ = ShowWindow(window.hwnd, if activate { SW_SHOW } else { SW_SHOWNA });
                    }
                }
                completed(unsafe { IsWindowVisible(window.hwnd) }.as_bool());
                if activate && !unsafe { IsIconic(window.hwnd) }.as_bool() {
                    // Unlike activate(), this path never injects a synthetic key.
                    // Windows may decline the foreground request; showing is still valid.
                    win32_call(|| unsafe { SetForegroundWindow(window.hwnd) }.ok()).log_err();
                }
            })
            .detach();
        true
    }

    fn activate(&self) {
        let hwnd = self.0.hwnd;
        let this = self.0.clone();
        self.0
            .executor
            .spawn(async move {
                this.set_window_placement().log_err();

                unsafe {
                    // If the window is minimized, restore it.
                    if IsIconic(hwnd).as_bool() {
                        ShowWindowAsync(hwnd, SW_RESTORE).ok().log_err();
                    }

                    SetActiveWindow(hwnd).ok();
                    SetFocus(Some(hwnd)).ok();
                }

                // premium ragebait by windows, this is needed because the window
                // must have received an input event to be able to set itself to foreground
                // so let's just simulate user input as that seems to be the most reliable way
                // some more info: https://gist.github.com/Aetopia/1581b40f00cc0cadc93a0e8ccb65dc8c
                // bonus: this bug also doesn't manifest if you have vs attached to the process
                let inputs = [
                    INPUT {
                        r#type: INPUT_KEYBOARD,
                        Anonymous: INPUT_0 {
                            ki: KEYBDINPUT {
                                wVk: VK_MENU,
                                dwFlags: KEYBD_EVENT_FLAGS(0),
                                ..Default::default()
                            },
                        },
                    },
                    INPUT {
                        r#type: INPUT_KEYBOARD,
                        Anonymous: INPUT_0 {
                            ki: KEYBDINPUT {
                                wVk: VK_MENU,
                                dwFlags: KEYEVENTF_KEYUP,
                                ..Default::default()
                            },
                        },
                    },
                ];
                unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };

                // todo(windows)
                // crate `windows 0.56` reports true as Err
                unsafe { SetForegroundWindow(hwnd).as_bool() };
            })
            .detach();
    }

    fn request_attention(&self) {
        if self.is_active() {
            return;
        }

        let hwnd = self.0.hwnd;
        self.0
            .executor
            .spawn(async move {
                let info = FLASHWINFO {
                    cbSize: std::mem::size_of::<FLASHWINFO>() as u32,
                    hwnd,
                    dwFlags: FLASHW_ALL,
                    uCount: 1,
                    dwTimeout: 0,
                };
                win32_call(|| unsafe { FlashWindowEx(&info) }.ok()).log_err();
            })
            .detach();
    }

    fn is_active(&self) -> bool {
        self.0.hwnd == unsafe { GetActiveWindow() }
    }

    fn visibility(&self) -> WindowVisibility {
        self.0.visibility()
    }

    fn is_hovered(&self) -> bool {
        self.state.hovered.get()
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        self.state.background_appearance.get()
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        true
    }

    fn set_title(&mut self, title: &str) {
        unsafe { SetWindowTextW(self.0.hwnd, &HSTRING::from(title)) }
            .inspect_err(|e| log::error!("Set title failed: {e}"))
            .ok();
    }

    fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        self.state.background_appearance.set(background_appearance);
        let hwnd = self.0.hwnd;

        // Mica, MicaAlt and Acrylic are DWM system backdrops
        // (`DWMWA_SYSTEMBACKDROP_TYPE`); the other three are the older
        // undocumented accent policy (`SetWindowCompositionAttribute`).
        //
        // Those are two INDEPENDENT mechanisms, and each branch below therefore
        // sets BOTH of them. Setting only the one it needs makes this function
        // order-dependent: acrylic leaves `ACCENT_ENABLE_ACRYLICBLURBEHIND`
        // armed, so a later `MicaBackdrop` — which only writes the DWM
        // attribute — keeps compositing acrylic's noise onto the window's own
        // surface, and the window never returns to Mica. (Going through
        // `Opaque` cleared it, because that is the one branch that used to
        // write accent state 0, which is why the bug looked intermittent.)
        //
        // `DWMSBT_NONE` (1) is the explicit "no system backdrop", as opposed to
        // `DWMSBT_AUTO` (0) which lets DWM pick; it is what the three accent
        // materials want behind them.
        const DWMSBT_NONE: u32 = 1;
        const DWMSBT_MAINWINDOW: u32 = 2; // Mica
        const DWMSBT_TRANSIENTWINDOW: u32 = 3; // Acrylic
        const DWMSBT_TABBEDWINDOW: u32 = 4; // MicaAlt
        const ACCENT_DISABLED: u32 = 0;
        const ACCENT_ENABLE_TRANSPARENTGRADIENT: u32 = 2;
        const ACCENT_ENABLE_ACRYLICBLURBEHIND: u32 = 4;
        match background_appearance {
            WindowBackgroundAppearance::Opaque => {
                dwm_set_window_composition_attribute(hwnd, DWMSBT_NONE);
                set_window_composition_attribute(hwnd, None, ACCENT_DISABLED);
            }
            WindowBackgroundAppearance::Transparent => {
                dwm_set_window_composition_attribute(hwnd, DWMSBT_NONE);
                set_window_composition_attribute(hwnd, None, ACCENT_ENABLE_TRANSPARENTGRADIENT);
            }
            WindowBackgroundAppearance::Blurred => {
                dwm_set_window_composition_attribute(hwnd, DWMSBT_NONE);
                set_window_composition_attribute(
                    hwnd,
                    Some((0, 0, 0, 0)),
                    ACCENT_ENABLE_ACRYLICBLURBEHIND,
                );
            }
            // DWM's own acrylic, which is what Electron's `backgroundMaterial:
            // 'acrylic'` asks for. DWM composites it behind the window, as it
            // does Mica, so it follows the window's dark mode and costs nothing
            // while the window is dragged or resized — the accent policy's
            // acrylic (`Blurred`) does neither, and it is what is left before
            // 22621, where `DWMWA_SYSTEMBACKDROP_TYPE` does not exist.
            WindowBackgroundAppearance::AcrylicBackdrop if has_system_backdrop() => {
                set_window_composition_attribute(hwnd, None, ACCENT_DISABLED);
                dwm_set_window_composition_attribute(hwnd, DWMSBT_TRANSIENTWINDOW);
            }
            WindowBackgroundAppearance::AcrylicBackdrop => {
                set_window_composition_attribute(
                    hwnd,
                    Some((0, 0, 0, 0)),
                    ACCENT_ENABLE_ACRYLICBLURBEHIND,
                );
            }
            WindowBackgroundAppearance::MicaBackdrop => {
                // Clear the accent policy FIRST: it paints on the window's own
                // surface, in front of anything DWM composites behind it.
                set_window_composition_attribute(hwnd, None, ACCENT_DISABLED);
                dwm_set_window_composition_attribute(hwnd, DWMSBT_MAINWINDOW);
            }
            WindowBackgroundAppearance::MicaAltBackdrop => {
                set_window_composition_attribute(hwnd, None, ACCENT_DISABLED);
                dwm_set_window_composition_attribute(hwnd, DWMSBT_TABBEDWINDOW);
            }
        }
    }

    fn minimize(&self) {
        unsafe { ShowWindowAsync(self.0.hwnd, SW_MINIMIZE).ok().log_err() };
    }

    fn zoom(&self) {
        unsafe {
            if IsWindowVisible(self.0.hwnd).as_bool() {
                ShowWindowAsync(self.0.hwnd, SW_MAXIMIZE).ok().log_err();
            } else if let Some(mut status) = self.state.initial_placement.take() {
                status.state = WindowOpenState::Maximized;
                self.state.initial_placement.set(Some(status));
            }
        }
    }

    fn vn_set_size_constraints(&self, constraints: WindowSizeConstraints) {
        self.state.size_constraints.set(constraints);
    }

    fn vn_haptics_supported(&self, target: HapticTarget) -> bool {
        self.state.haptics.borrow().supported(target)
    }

    fn vn_haptic_patterns(&self, target: HapticTarget) -> Vec<HapticPattern> {
        self.state.haptics.borrow().patterns(target)
    }

    fn vn_prepare_haptic_pulse(&self, target: HapticTarget) -> Option<Box<dyn Fn(f32) -> bool>> {
        self.state.haptics.borrow().prepare_pulse(target)
    }

    fn vn_haptic_at_strength(
        &self,
        patterns: &[HapticPattern],
        target: HapticTarget,
        strength: f32,
    ) -> bool {
        self.state
            .haptics
            .borrow_mut()
            .perform_at(patterns, target, false, Some(strength))
    }

    fn vn_perform_first_haptic(
        &self,
        patterns: &[HapticPattern],
        target: HapticTarget,
        after_present: bool,
    ) -> bool {
        self.state
            .haptics
            .borrow_mut()
            .perform_first(patterns, target, after_present)
    }

    fn vn_perform_haptic(
        &self,
        pattern: HapticPattern,
        target: HapticTarget,
        after_present: bool,
    ) -> bool {
        self.state
            .haptics
            .borrow_mut()
            .perform(pattern, target, after_present)
    }

    fn vn_stop_haptic(&self, target: HapticTarget) -> bool {
        self.state.haptics.borrow_mut().stop(target)
    }

    fn vn_set_opacity(&self, opacity: f32) -> bool {
        let alpha = (opacity.clamp(0., 1.) * 255.).round() as u8;
        unsafe {
            let style = GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE);
            let flag = WS_EX_LAYERED.0 as isize;
            if alpha == 255 && self.state.opacity_layer.replace(false) {
                SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, style & !flag);
                return true;
            }
            if style & flag == 0 {
                if alpha == 255 {
                    return true;
                }
                SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, style | flag);
                self.state.opacity_layer.set(true);
            }
            SetLayeredWindowAttributes(self.hwnd, COLORREF(0), alpha, LWA_ALPHA).is_ok()
        }
    }

    // `zoom` never toggles here, so leaving the maximized state is its own command.
    fn vn_set_maximized(&self, maximized: bool) {
        if maximized {
            self.zoom();
        } else if self.is_maximized() {
            unsafe { ShowWindowAsync(self.0.hwnd, SW_RESTORE).ok().log_err() };
        } else if let Some(mut status) = self.state.initial_placement.take() {
            if matches!(status.state, WindowOpenState::Maximized) {
                status.state = WindowOpenState::Windowed;
            }
            self.state.initial_placement.set(Some(status));
        }
    }

    fn vn_set_maximizable(&self, maximizable: bool) {
        self.state.maximizable.set(maximizable);
        if self.state.is_fullscreen() {
            return;
        }
        let style = WINDOW_STYLE(unsafe { get_window_long(self.0.hwnd, GWL_STYLE) } as _);
        let style = if maximizable && self.0.is_resizable {
            style | WS_MAXIMIZEBOX
        } else {
            style & !WS_MAXIMIZEBOX
        };
        unsafe { set_window_long(self.0.hwnd, GWL_STYLE, style.0 as isize) };
        unsafe {
            SetWindowPos(
                self.0.hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
        }
        .log_err();
    }

    fn toggle_fullscreen(&self) {
        if unsafe { IsWindowVisible(self.0.hwnd).as_bool() } {
            self.0.toggle_fullscreen();
        } else if let Some(mut status) = self.state.initial_placement.take() {
            status.state = WindowOpenState::Fullscreen;
            self.state.initial_placement.set(Some(status));
        }
    }

    fn is_fullscreen(&self) -> bool {
        self.state.is_fullscreen()
    }

    fn frame_waker(&self) -> Option<Rc<dyn Fn()>> {
        Some(Rc::new(crate::frame_pacing::window_wants_frame))
    }

    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        self.state.callbacks.request_frame.set(Some(callback));
    }

    fn on_input(&self, callback: Box<dyn FnMut(PlatformInput) -> DispatchEventResult>) {
        self.state.callbacks.input.set(Some(callback));
    }

    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.0
            .state
            .callbacks
            .active_status_change
            .set(Some(callback));
    }

    fn on_visibility_change(&self, callback: Box<dyn FnMut(WindowVisibility)>) {
        self.0.state.last_visibility.set(Some(self.0.visibility()));
        self.0.state.callbacks.visibility_change.set(Some(callback));
    }

    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.0
            .state
            .callbacks
            .hovered_status_change
            .set(Some(callback));
    }

    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        self.state.callbacks.resize.set(Some(callback));
    }

    fn on_display_changed(&self, callback: Box<dyn FnMut()>) {
        self.state.callbacks.display_changed.set(Some(callback));
    }

    fn on_moved(&self, callback: Box<dyn FnMut()>) {
        self.state.callbacks.moved.set(Some(callback));
    }

    fn on_should_close(&self, callback: Box<dyn FnMut() -> bool>) {
        self.state.callbacks.should_close.set(Some(callback));
    }

    fn on_close(&self, callback: Box<dyn FnOnce()>) {
        self.state.callbacks.close.set(Some(callback));
    }

    fn on_hit_test_window_control(
        &self,
        mut callback: Box<dyn FnMut() -> Option<WindowControlArea>>,
    ) {
        self.state
            .callbacks
            .hit_test_window_control
            .set(Some(Box::new(move |_| callback())));
    }

    fn on_hit_test_window_control_at(
        &self,
        callback: Box<dyn FnMut(Option<Point<Pixels>>) -> Option<WindowControlArea>>,
    ) {
        self.state
            .callbacks
            .hit_test_window_control
            .set(Some(callback));
    }

    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        self.0
            .state
            .callbacks
            .appearance_changed
            .set(Some(callback));
    }

    fn draw(&self, scene: &Scene) {
        let (presented, committed) = {
            let mut renderer = self.state.renderer.borrow_mut();
            let presented = renderer
                .draw(scene, self.state.background_appearance.get())
                .log_err();
            (presented, renderer.vn_take_committed())
        };
        if presented == Some(true) {
            self.state.haptics.borrow_mut().presented();
        }
        if committed {
            self.vn_composition_committed();
        }
    }

    // vue-native: ungated, see `Window::render_to_image`.
    fn render_to_image(&self, scene: &Scene) -> anyhow::Result<image::RgbaImage> {
        self.state
            .renderer
            .borrow_mut()
            .render_to_image(scene, self.state.background_appearance.get())
    }

    fn vn_supports_snapshots(&self) -> bool {
        true
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.state.renderer.borrow().sprite_atlas()
    }

    fn set_hdr_output(&self, output: Option<gpui::HdrOutput>) -> bool {
        self.state.renderer.borrow_mut().set_hdr_output(output)
    }

    fn vn_set_live_headroom(&self, headroom: Option<f32>) {
        self.state
            .renderer
            .borrow_mut()
            .vn_set_live_headroom(headroom)
    }

    #[cfg(feature = "native-dx12")]
    fn vn_composition_underlay(&self) -> Option<(usize, usize)> {
        self.state.renderer.borrow().vn_composition_underlay()
    }

    #[cfg(feature = "native-dx12")]
    fn vn_composition_commit(&self, after_present: bool) {
        let committed = {
            let mut renderer = self.state.renderer.borrow_mut();
            renderer.vn_composition_commit(after_present);
            renderer.vn_take_committed()
        };
        if committed {
            self.vn_composition_committed();
        }
    }

    fn vn_on_composition_commit(&self, callback: Box<dyn FnMut()>) {
        self.state
            .callbacks
            .vn_composition_committed
            .set(Some(callback));
    }

    fn lock_pointer(&self, unadjusted: bool) -> std::result::Result<(), PointerLockError> {
        self.state.pointer_lock.lock(self.0.hwnd, unadjusted)
    }

    fn unlock_pointer(&self) {
        self.state.pointer_lock.unlock();
    }

    fn is_pointer_locked(&self) -> bool {
        self.state.pointer_lock.is_locked()
    }

    fn take_pointer_motion(&self) -> Option<Point<Pixels>> {
        self.state.pointer_lock.take_motion()
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.state.renderer.borrow().gpu_specs().log_err()
    }

    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let scale_factor = self.state.scale_factor.get();
        let caret_position = POINT {
            x: (bounds.origin.x.as_f32() * scale_factor) as i32,
            y: (bounds.origin.y.as_f32() * scale_factor) as i32
                + ((bounds.size.height.as_f32() * scale_factor) as i32 / 2),
        };

        self.0.update_ime_position(self.0.hwnd, caret_position);
    }

    fn play_system_bell(&self) {
        // MB_OK: The sound specified as the Windows Default Beep sound.
        let _ = unsafe { MessageBeep(MB_OK) };
    }

    fn a11y_init(&self, callbacks: gpui::A11yCallbacks) {
        if !ui_automation_available() {
            return;
        }
        let action_handler = A11yActionHandler(callbacks.action);
        let is_focused = unsafe { GetForegroundWindow() } == self.0.hwnd;

        let adapter = accesskit_windows::Adapter::new(
            accesskit_windows::HWND(self.0.hwnd.0),
            is_focused,
            action_handler,
        );

        let activation_handler = A11yActivationHandler {
            callback: callbacks.activation,
        };

        *self.state.a11y.borrow_mut() = Some(A11yState {
            adapter,
            activation_handler,
        });
    }

    fn a11y_tree_update(&self, tree_update: accesskit::TreeUpdate) {
        let events = {
            let mut a11y = self.state.a11y.borrow_mut();
            a11y.as_mut()
                .and_then(|a11y| a11y.adapter.update_if_active(|| tree_update))
        };
        // The borrow must be dropped before raising events, because
        // `events.raise()` calls `UiaRaiseAutomationPropertyChangedEvent`
        // which may send a nested `WM_GETOBJECT` back into this window
        // procedure, re-entering `handle_wm_getobject` which also borrows
        // `self.state.a11y`.
        if let Some(events) = events {
            events.raise();
        }
    }

    fn a11y_update_window_bounds(&self) {
        // Windows UIA handles window bounds tracking automatically.
    }
}

/// vue-native fork: whether `uiautomationcore.dll` loads. Some stripped-down installs lack it, and
/// when it is delay-loaded the adapter's first call would end the process. Without it the window
/// gets no adapter, and every other accessibility path does nothing.
fn ui_automation_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: a system DLL by name, from System32 only. The module is never freed, so a load
        // of that name after this one (a delay-load) gets the System32 copy.
        match unsafe {
            LoadLibraryExW(
                w!("uiautomationcore.dll"),
                None,
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        } {
            Ok(_) => true,
            Err(error) => {
                log::warn!("UI Automation is unavailable, accessibility is off: {error}");
                false
            }
        }
    })
}

pub(crate) struct A11yState {
    pub(crate) adapter: accesskit_windows::Adapter,
    pub(crate) activation_handler: A11yActivationHandler,
}

pub(crate) struct A11yActivationHandler {
    callback: Box<dyn Fn() -> Option<accesskit::TreeUpdate> + Send + 'static>,
}

impl accesskit::ActivationHandler for A11yActivationHandler {
    fn request_initial_tree(&mut self) -> Option<accesskit::TreeUpdate> {
        (self.callback)()
    }
}

struct A11yActionHandler(Box<dyn Fn(accesskit::ActionRequest) + Send + 'static>);

impl accesskit::ActionHandler for A11yActionHandler {
    fn do_action(&mut self, request: accesskit::ActionRequest) {
        (self.0)(request);
    }
}

/// vue-native fork: the second field holds the paths `DragEnter` gave the app, which `Drop`
/// compares with the ones the source hands out on drop.
#[implement(IDropTarget)]
struct WindowsDragDropHandler(pub Rc<WindowsWindowInner>, RefCell<SmallVec<[PathBuf; 2]>>);

impl WindowsDragDropHandler {
    fn dispatch(&self, event: FileDropEvent, offer: DragOffer) -> DropOperation {
        let Some(mut input) = self.0.state.callbacks.input.take() else {
            return DropOperation::None;
        };
        let allowed = offer.allowed;
        let result = input(PlatformInput::ExternalDrop(event, offer));
        self.0.state.callbacks.input.set(Some(input));
        result.drop_operation.unwrap_or(if allowed & 1 != 0 {
            DropOperation::Copy
        } else {
            DropOperation::None
        })
    }

    fn point(&self, screen: POINT) -> Point<Pixels> {
        let mut client = screen;
        unsafe {
            ScreenToClient(self.0.hwnd, &mut client).ok().log_err();
        }
        logical_point(
            client.x as f32,
            client.y as f32,
            self.0.state.scale_factor.get(),
        )
    }
}

fn drop_offer(keys: MODIFIERKEYS_FLAGS, effects: DROPEFFECT) -> DragOffer {
    let mut modifiers = current_modifiers();
    modifiers.control = keys.contains(MK_CONTROL);
    modifiers.shift = keys.contains(MK_SHIFT);
    DragOffer {
        allowed: (effects.0 & 7) as u8,
        modifiers,
        strings: Vec::new(),
    }
}

fn drop_data<R>(object: &IDataObject, format: u16, read: impl FnOnce(HGLOBAL) -> R) -> Option<R> {
    let format = FORMATETC {
        cfFormat: format,
        dwAspect: DVASPECT_CONTENT.0,
        lindex: -1,
        tymed: TYMED_HGLOBAL.0 as u32,
        ..Default::default()
    };
    unsafe {
        let mut medium = object.GetData(&format).ok()?;
        let global = medium.u.hGlobal;
        let result = (!global.is_invalid()).then(|| read(global));
        ReleaseStgMedium(&mut medium);
        result
    }
}

/// The `CF_HDROP` file list of `object`, or `None` when it has none.
fn drop_paths(object: &IDataObject) -> Option<SmallVec<[PathBuf; 2]>> {
    drop_data(object, CF_HDROP.0, |global| {
        let mut paths = SmallVec::new();
        with_file_names(HDROP(global.0), |name| paths.push(PathBuf::from(name)));
        paths
    })
}

/// The plain text, URL and MIME-typed strings of `object`, added to `offer`.
fn drop_strings(object: &IDataObject, offer: &mut DragOffer) {
    let url_format = unsafe {
        windows::Win32::System::DataExchange::RegisterClipboardFormatW(windows::core::w!(
            "UniformResourceLocatorW"
        ))
    } as u16;
    for (format, mime) in [
        (CF_UNICODETEXT.0, "text/plain"),
        (url_format, "text/uri-list"),
    ] {
        if let Some(text) = drop_data(object, format, drag_wide_string).flatten() {
            offer.strings.push((mime.into(), text));
        }
    }
    drag_mime_strings(object, offer);
}

fn drag_wide_string(global: HGLOBAL) -> Option<String> {
    use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    unsafe {
        let n = GlobalSize(global) / 2;
        if n > (4 << 20) {
            return None;
        }
        let p = GlobalLock(global) as *const u16;
        if p.is_null() {
            return None;
        }
        let slice = std::slice::from_raw_parts(p, n);
        let value =
            String::from_utf16_lossy(&slice[..slice.iter().position(|&c| c == 0).unwrap_or(n)]);
        let _ = GlobalUnlock(global);
        Some(value)
    }
}

fn drag_mime_strings(object: &IDataObject, offer: &mut DragOffer) {
    use windows::Win32::System::{
        DataExchange::GetClipboardFormatNameW,
        Memory::{GlobalLock, GlobalSize, GlobalUnlock},
    };
    unsafe {
        let Ok(formats) = object.EnumFormatEtc(DATADIR_GET.0 as u32) else {
            return;
        };
        let mut left = 8 << 20;
        for _ in 0..128 {
            let mut fmt = [FORMATETC::default()];
            if formats.Next(&mut fmt, None) != S_OK {
                break;
            }
            let fmt = &fmt[0];
            if !fmt.ptd.is_null() {
                CoTaskMemFree(Some(fmt.ptd.cast()));
            }
            if fmt.cfFormat < 0xc000 || fmt.lindex != -1 || fmt.tymed & TYMED_HGLOBAL.0 as u32 == 0
            {
                continue;
            }
            let mut name = [0u16; 256];
            let n = GetClipboardFormatNameW(fmt.cfFormat as u32, &mut name);
            if n <= 0 {
                continue;
            }
            let mime = String::from_utf16_lossy(&name[..n as usize]).to_ascii_lowercase();
            if !mime.contains('/')
                || !mime.bytes().all(|b| b.is_ascii_graphic())
                || offer.strings.iter().any(|(m, _)| *m == mime)
            {
                continue;
            }
            let value = drop_data(object, fmt.cfFormat, |h| {
                let n = GlobalSize(h);
                if n > left {
                    return None;
                }
                let p = GlobalLock(h) as *const u8;
                if p.is_null() {
                    return None;
                }
                let bytes = std::slice::from_raw_parts(p, n);
                let s = std::str::from_utf8(bytes.strip_suffix(&[0]).unwrap_or(bytes))
                    .ok()
                    .map(str::to_owned);
                let _ = GlobalUnlock(h);
                s
            })
            .flatten();
            if let Some(v) = value {
                left -= v.len();
                offer.strings.push((mime, v));
            }
        }
    }
}

#[allow(non_snake_case)]
impl IDropTarget_Impl for WindowsDragDropHandler_Impl {
    fn DragEnter(
        &self,
        data: windows::core::Ref<IDataObject>,
        keys: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        let object = data.ok()?;
        let screen = POINT { x: pt.x, y: pt.y };
        let position = self.point(screen);
        unsafe {
            let mut offer = drop_offer(keys, *effect);
            let paths = drop_paths(object).unwrap_or_default();
            drop_strings(object, &mut offer);
            *self.1.borrow_mut() = paths.clone();
            let op = if paths.is_empty() && offer.strings.is_empty() {
                DropOperation::None
            } else {
                self.dispatch(
                    FileDropEvent::Entered {
                        position,
                        paths: ExternalPaths(paths),
                    },
                    offer,
                )
            };
            *effect = DROPEFFECT(op as u32);
            self.0
                .drop_target_helper
                .DragEnter(self.0.hwnd, object, &screen, *effect)
                .log_err();
        }
        Ok(())
    }

    fn DragOver(
        &self,
        keys: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        let screen = POINT { x: pt.x, y: pt.y };
        unsafe {
            let op = self.dispatch(
                FileDropEvent::Pending {
                    position: self.point(screen),
                },
                drop_offer(keys, *effect),
            );
            *effect = DROPEFFECT(op as u32);
            self.0
                .drop_target_helper
                .DragOver(&screen, *effect)
                .log_err();
        }
        Ok(())
    }

    fn DragLeave(&self) -> windows::core::Result<()> {
        self.1.take();
        unsafe {
            self.0.drop_target_helper.DragLeave().log_err();
        }
        self.dispatch(FileDropEvent::Exited, DragOffer::default());
        Ok(())
    }

    fn Drop(
        &self,
        data: windows::core::Ref<IDataObject>,
        keys: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        let object = data.ok()?;
        let screen = POINT { x: pt.x, y: pt.y };
        let position = self.point(screen);
        let entered = self.1.take();
        unsafe {
            // vue-native fork: archivers (7-Zip, NanaZip) list placeholder paths while the drag
            // runs, extract only when the data is asked for after release, and delete the files
            // once this returns. The app takes the real paths here, synchronously.
            if let Some(paths) = drop_paths(object)
                && !paths.is_empty()
                && paths != entered
            {
                let mut offer = drop_offer(keys, *effect);
                drop_strings(object, &mut offer);
                self.dispatch(
                    FileDropEvent::Entered {
                        position,
                        paths: ExternalPaths(paths),
                    },
                    offer,
                );
            }
            let op = self.dispatch(
                FileDropEvent::Submit { position },
                drop_offer(keys, *effect),
            );
            *effect = DROPEFFECT(op as u32);
            self.0
                .drop_target_helper
                .Drop(object, &screen, *effect)
                .log_err();
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ClickState {
    button: Cell<MouseButton>,
    last_click: Cell<Instant>,
    last_position: Cell<Point<DevicePixels>>,
    double_click_spatial_tolerance_width: Cell<i32>,
    double_click_spatial_tolerance_height: Cell<i32>,
    double_click_interval: Cell<Duration>,
    pub(crate) current_count: Cell<usize>,
}

impl ClickState {
    pub fn new() -> Self {
        let double_click_spatial_tolerance_width = unsafe { GetSystemMetrics(SM_CXDOUBLECLK) };
        let double_click_spatial_tolerance_height = unsafe { GetSystemMetrics(SM_CYDOUBLECLK) };
        let double_click_interval = Duration::from_millis(unsafe { GetDoubleClickTime() } as u64);

        ClickState {
            button: Cell::new(MouseButton::Left),
            last_click: Cell::new(Instant::now()),
            last_position: Cell::new(Point::default()),
            double_click_spatial_tolerance_width: Cell::new(double_click_spatial_tolerance_width),
            double_click_spatial_tolerance_height: Cell::new(double_click_spatial_tolerance_height),
            double_click_interval: Cell::new(double_click_interval),
            current_count: Cell::new(0),
        }
    }

    /// update self and return the needed click count
    pub fn update(&self, button: MouseButton, new_position: Point<DevicePixels>) -> usize {
        if self.button.get() == button && self.is_double_click(new_position) {
            self.current_count.update(|it| it + 1);
        } else {
            self.current_count.set(1);
        }
        self.last_click.set(Instant::now());
        self.last_position.set(new_position);
        self.button.set(button);

        self.current_count.get()
    }

    pub fn system_update(&self, wparam: usize) {
        match wparam {
            // SPI_SETDOUBLECLKWIDTH
            29 => self
                .double_click_spatial_tolerance_width
                .set(unsafe { GetSystemMetrics(SM_CXDOUBLECLK) }),
            // SPI_SETDOUBLECLKHEIGHT
            30 => self
                .double_click_spatial_tolerance_height
                .set(unsafe { GetSystemMetrics(SM_CYDOUBLECLK) }),
            // SPI_SETDOUBLECLICKTIME
            32 => self
                .double_click_interval
                .set(Duration::from_millis(unsafe { GetDoubleClickTime() } as u64)),
            _ => {}
        }
    }

    #[inline]
    fn is_double_click(&self, new_position: Point<DevicePixels>) -> bool {
        let diff = self.last_position.get() - new_position;

        self.last_click.get().elapsed() < self.double_click_interval.get()
            && diff.x.0.abs() <= self.double_click_spatial_tolerance_width.get()
            && diff.y.0.abs() <= self.double_click_spatial_tolerance_height.get()
    }
}

#[derive(Copy, Clone)]
struct StyleAndBounds {
    style: WINDOW_STYLE,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
}

#[repr(C)]
struct WINDOWCOMPOSITIONATTRIBDATA {
    attrib: u32,
    pv_data: *mut std::ffi::c_void,
    cb_data: usize,
}

#[repr(C)]
struct AccentPolicy {
    accent_state: u32,
    accent_flags: u32,
    gradient_color: u32,
    animation_id: u32,
}

type Color = (u8, u8, u8, u8);

#[derive(Debug, Default, Clone)]
pub(crate) struct WindowBorderOffset {
    pub(crate) width_offset: Cell<i32>,
    pub(crate) height_offset: Cell<i32>,
    /// Where the client area starts inside the window rect. Not half the offsets: a caption sits
    /// above the client only, and a hidden title bar leaves resize borders on three sides.
    pub(crate) left_offset: Cell<i32>,
    pub(crate) top_offset: Cell<i32>,
}

impl WindowBorderOffset {
    pub(crate) fn update(&self, hwnd: HWND) -> anyhow::Result<()> {
        let window_rect = unsafe {
            let mut rect = std::mem::zeroed();
            GetWindowRect(hwnd, &mut rect)?;
            rect
        };
        let client_rect = unsafe {
            let mut rect = std::mem::zeroed();
            GetClientRect(hwnd, &mut rect)?;
            rect
        };
        let mut client_origin = POINT::default();
        unsafe { ClientToScreen(hwnd, &mut client_origin) }.ok()?;
        self.width_offset
            .set((window_rect.right - window_rect.left) - (client_rect.right - client_rect.left));
        self.height_offset
            .set((window_rect.bottom - window_rect.top) - (client_rect.bottom - client_rect.top));
        self.left_offset.set(client_origin.x - window_rect.left);
        self.top_offset.set(client_origin.y - window_rect.top);
        Ok(())
    }
}

#[derive(Clone)]
struct WindowOpenStatus {
    placement: WINDOWPLACEMENT,
    state: WindowOpenState,
}

#[derive(Clone, Copy)]
enum WindowOpenState {
    Maximized,
    Fullscreen,
    Windowed,
}

fn hidden_initial_placement(mut placement: WINDOWPLACEMENT) -> WINDOWPLACEMENT {
    placement.showCmd = SW_HIDE.0 as u32;
    placement
}

fn initial_show_command(
    state: WindowOpenState,
    original: u32,
    activate: bool,
) -> Option<SHOW_WINDOW_CMD> {
    if matches!(state, WindowOpenState::Windowed)
        && [
            SW_SHOWMINIMIZED,
            SW_MINIMIZE,
            SW_SHOWMINNOACTIVE,
            SW_FORCEMINIMIZE,
        ]
        .iter()
        .any(|command| command.0 as u32 == original)
    {
        return Some(if activate {
            SW_SHOWMINIMIZED
        } else {
            SW_SHOWMINNOACTIVE
        });
    }
    if !activate {
        matches!(state, WindowOpenState::Windowed).then_some(SW_SHOWNOACTIVATE)
    } else if matches!(state, WindowOpenState::Maximized) {
        Some(SW_SHOWMAXIMIZED)
    } else {
        Some(SW_SHOWNORMAL)
    }
}

const WINDOW_CLASS_NAME: PCWSTR = w!("Zed::Window");

fn register_window_class(icon_handle: HICON) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let wc = WNDCLASSW {
            lpfnWndProc: Some(window_procedure),
            hIcon: icon_handle,
            lpszClassName: PCWSTR(WINDOW_CLASS_NAME.as_ptr()),
            style: CS_HREDRAW | CS_VREDRAW,
            hInstance: get_module_handle().into(),
            hbrBackground: unsafe { CreateSolidBrush(COLORREF(0x00000000)) },
            ..Default::default()
        };
        unsafe { RegisterClassW(&wc) };
    });
}

unsafe extern "system" fn window_procedure(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCCREATE {
        let window_params = unsafe { &*(lparam.0 as *const CREATESTRUCTW) };
        let window_creation_context = window_params.lpCreateParams as *mut WindowCreateContext;
        let window_creation_context = unsafe { &mut *window_creation_context };
        return match WindowsWindowInner::new(window_creation_context, hwnd, window_params) {
            Ok(window_state) => {
                let weak = Box::new(Rc::downgrade(&window_state));
                unsafe { set_window_long(hwnd, GWLP_USERDATA, Box::into_raw(weak) as isize) };
                window_creation_context.inner = Some(Ok(window_state));
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            Err(error) => {
                window_creation_context.inner = Some(Err(error));
                LRESULT(0)
            }
        };
    }

    let ptr = unsafe { get_window_long(hwnd, GWLP_USERDATA) } as *mut Weak<WindowsWindowInner>;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let inner = unsafe { &*ptr };
    let result = if let Some(inner) = inner.upgrade() {
        if msg == WM_NCDESTROY {
            inner.dialog_owner.close();
        }
        inner.handle_msg(hwnd, msg, wparam, lparam)
    } else {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    };

    if msg == WM_NCDESTROY {
        unsafe { set_window_long(hwnd, GWLP_USERDATA, 0) };
        unsafe { drop(Box::from_raw(ptr)) };
    }

    result
}

pub(crate) fn window_from_hwnd(hwnd: HWND) -> Option<Rc<WindowsWindowInner>> {
    if hwnd.is_invalid() {
        return None;
    }

    let ptr = unsafe { get_window_long(hwnd, GWLP_USERDATA) } as *mut Weak<WindowsWindowInner>;
    if !ptr.is_null() {
        let inner = unsafe { &*ptr };
        inner.upgrade()
    } else {
        None
    }
}

fn get_module_handle() -> HMODULE {
    unsafe {
        let mut h_module = std::mem::zeroed();
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            windows::core::w!("ZedModule"),
            &mut h_module,
        )
        .expect("Unable to get module handle"); // this should never fail

        h_module
    }
}

fn register_drag_drop(window: &Rc<WindowsWindowInner>) -> Result<()> {
    let window_handle = window.hwnd;
    let handler = WindowsDragDropHandler(window.clone(), RefCell::default());
    // The lifetime of `IDropTarget` is handled by Windows, it won't release until
    // we call `RevokeDragDrop`.
    // So, it's safe to drop it here.
    let drag_drop_handler: IDropTarget = handler.into();
    unsafe {
        RegisterDragDrop(window_handle, &drag_drop_handler)
            .context("unable to register drag-drop event")?;
    }
    Ok(())
}

fn calculate_window_rect(bounds: Bounds<DevicePixels>, border_offset: &WindowBorderOffset) -> RECT {
    // NOTE:
    // The reason we're not using `AdjustWindowRectEx()` here is
    // that the size reported by this function is incorrect.
    // You can test it, and there are similar discussions online.
    // See: https://stackoverflow.com/questions/12423584/how-to-set-exact-client-size-for-overlapped-window-winapi
    //
    // So we manually calculate these values here.
    let mut rect = RECT {
        left: bounds.left().0,
        top: bounds.top().0,
        right: bounds.right().0,
        bottom: bounds.bottom().0,
    };
    let left_offset = border_offset.left_offset.get();
    let top_offset = border_offset.top_offset.get();
    let right_offset = border_offset.width_offset.get() - left_offset;
    let bottom_offset = border_offset.height_offset.get() - top_offset;
    rect.left -= left_offset;
    rect.top -= top_offset;
    rect.right += right_offset;
    rect.bottom += bottom_offset;
    rect
}

fn calculate_client_rect(
    rect: RECT,
    border_offset: &WindowBorderOffset,
    scale_factor: f32,
) -> Bounds<Pixels> {
    let left_offset = border_offset.left_offset.get();
    let top_offset = border_offset.top_offset.get();
    let right_offset = border_offset.width_offset.get() - left_offset;
    let bottom_offset = border_offset.height_offset.get() - top_offset;
    let left = rect.left + left_offset;
    let top = rect.top + top_offset;
    let right = rect.right - right_offset;
    let bottom = rect.bottom - bottom_offset;
    let physical_size = size(DevicePixels(right - left), DevicePixels(bottom - top));
    Bounds {
        origin: logical_point(left as f32, top as f32, scale_factor),
        size: physical_size.to_pixels(scale_factor),
    }
}

fn retrieve_window_placement(
    hwnd: HWND,
    display: WindowsDisplay,
    initial_bounds: Bounds<Pixels>,
    border_offset: &WindowBorderOffset,
) -> Result<WINDOWPLACEMENT> {
    let mut placement = WINDOWPLACEMENT {
        length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
        ..Default::default()
    };
    unsafe { GetWindowPlacement(hwnd, &mut placement)? };
    // the bounds may be not inside the display
    let bounds = if display.check_given_bounds(initial_bounds) {
        initial_bounds
    } else {
        display.default_bounds()
    };
    // `bounds` is expressed in logical pixels for `display`, so it must be converted
    // to device pixels using that display's own scale factor. The window's current
    // scale factor can't be used here: `CreateWindowExW` was called with
    // `CW_USEDEFAULT`, so at this point the window may still be sitting on whichever
    // monitor Windows picked by default, which can have a different DPI than `display`
    // and would otherwise throw off the physical position (e.g. leaving the window
    // partially off-screen when moved to a monitor with a different scale factor).
    let bounds = bounds.to_device_pixels(display.scale_factor());
    placement.rcNormalPosition = calculate_window_rect(bounds, border_offset);
    Ok(placement)
}

/// Whether DWM draws system backdrops: `DWMWA_SYSTEMBACKDROP_TYPE` exists from
/// Windows 11 22H2, build 22621.
fn has_system_backdrop() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| windows_build().is_some_and(|build| build >= 22621))
}

pub(crate) fn windows_build() -> Option<u32> {
    let mut version = unsafe { std::mem::zeroed() };
    let status = unsafe { windows_sys::Wdk::System::SystemServices::RtlGetVersion(&mut version) };
    (status >= 0).then_some(version.dwBuildNumber)
}

fn dwm_set_window_composition_attribute(hwnd: HWND, backdrop_type: u32) {
    // DWMWA_SYSTEMBACKDROP_TYPE is available only on version 22621 or later
    // using SetWindowCompositionAttributeType as a fallback
    if !has_system_backdrop() {
        return;
    }

    unsafe {
        let result = DwmSetWindowAttribute(
            hwnd,
            DWMWA_SYSTEMBACKDROP_TYPE,
            &backdrop_type as *const _ as *const _,
            std::mem::size_of_val(&backdrop_type) as u32,
        );

        if !result.is_ok() {
            return;
        }
    }
}

fn set_window_composition_attribute(hwnd: HWND, color: Option<Color>, state: u32) {
    if windows_build().is_none_or(|build| build < 17763) {
        return;
    }

    unsafe {
        type SetWindowCompositionAttributeType =
            unsafe extern "system" fn(HWND, *mut WINDOWCOMPOSITIONATTRIBDATA) -> BOOL;
        let module_name = PCSTR::from_raw(c"user32.dll".as_ptr() as *const u8);
        if let Some(user32) = GetModuleHandleA(module_name)
            .context("Unable to get user32.dll handle")
            .log_err()
        {
            let func_name = PCSTR::from_raw(c"SetWindowCompositionAttribute".as_ptr() as *const u8);
            let Some(raw_set_window_composition_attribute) = GetProcAddress(user32, func_name)
            else {
                return;
            };
            let set_window_composition_attribute: SetWindowCompositionAttributeType =
                std::mem::transmute(raw_set_window_composition_attribute);
            let mut color = color.unwrap_or_default();
            let is_acrylic = state == 4;
            if is_acrylic && color.3 == 0 {
                color.3 = 1;
            }
            let accent = AccentPolicy {
                accent_state: state,
                accent_flags: if is_acrylic { 0 } else { 2 },
                gradient_color: (color.0 as u32)
                    | ((color.1 as u32) << 8)
                    | ((color.2 as u32) << 16)
                    | ((color.3 as u32) << 24),
                animation_id: 0,
            };
            let mut data = WINDOWCOMPOSITIONATTRIBDATA {
                attrib: 0x13,
                pv_data: &accent as *const _ as *mut _,
                cb_data: std::mem::size_of::<AccentPolicy>(),
            };
            let _ = set_window_composition_attribute(hwnd, &mut data as *mut _ as _);
        }
    }
}

// When the platform title bar is hidden, Windows may think that our application is meant to appear 'fullscreen'
// and will stop the taskbar from appearing on top of our window. Prevent this.
// https://devblogs.microsoft.com/oldnewthing/20250522-00/?p=111211
fn set_non_rude_hwnd(hwnd: HWND, non_rude: bool) {
    if non_rude {
        unsafe { SetPropW(hwnd, w!("NonRudeHWND"), Some(HANDLE(1 as _))) }.log_err();
    } else {
        unsafe { RemovePropW(hwnd, w!("NonRudeHWND")) }.log_err();
    }
}

/// Whether the window's contents can reach the screen: it's shown, not
/// minimized, and not cloaked by DWM, which hides windows on other virtual
/// desktops without changing their visible state.
pub(crate) fn is_window_presentable(hwnd: HWND) -> bool {
    unsafe { IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool() && !is_cloaked(hwnd) }
}

fn is_cloaked(hwnd: HWND) -> bool {
    let mut cloaked = 0u32;
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            (&raw mut cloaked).cast(),
            std::mem::size_of::<u32>() as u32,
        )
    }
    .is_ok_and(|()| cloaked != 0)
}

#[cfg(test)]
mod tests {
    use super::{ClickState, WindowOpenState, hidden_initial_placement, initial_show_command};
    use windows::Win32::{
        Foundation::RECT,
        UI::WindowsAndMessaging::{
            SW_HIDE, SW_SHOWMAXIMIZED, SW_SHOWMINIMIZED, SW_SHOWMINNOACTIVE, SW_SHOWNOACTIVATE,
            SW_SHOWNORMAL, WINDOWPLACEMENT, WPF_RESTORETOMAXIMIZED,
        },
    };

    #[::core::prelude::v1::test]
    fn initial_show_respects_noactivate_and_normal_or_maximized_placement() {
        assert_eq!(
            initial_show_command(WindowOpenState::Windowed, SW_SHOWNORMAL.0 as u32, false),
            Some(SW_SHOWNOACTIVATE)
        );
        assert_eq!(
            initial_show_command(WindowOpenState::Fullscreen, SW_SHOWNORMAL.0 as u32, false),
            None
        );
        assert_eq!(
            initial_show_command(WindowOpenState::Maximized, SW_SHOWNORMAL.0 as u32, false),
            None
        );
        assert_eq!(
            initial_show_command(WindowOpenState::Windowed, SW_SHOWNORMAL.0 as u32, true),
            Some(SW_SHOWNORMAL)
        );
        assert_eq!(
            initial_show_command(WindowOpenState::Maximized, SW_SHOWNORMAL.0 as u32, true),
            Some(SW_SHOWMAXIMIZED)
        );
    }
    use gpui::{DevicePixels, MouseButton, point};
    use std::time::Duration;

    #[::core::prelude::v1::test]
    fn hidden_geometry_keeps_the_original_restore_rectangle_and_show_mode() {
        let placement = WINDOWPLACEMENT {
            length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
            flags: WPF_RESTORETOMAXIMIZED,
            showCmd: SW_SHOWMINIMIZED.0 as u32,
            rcNormalPosition: RECT {
                left: 110,
                top: 120,
                right: 910,
                bottom: 720,
            },
            ..Default::default()
        };
        let hidden = hidden_initial_placement(placement);
        assert_eq!(hidden.showCmd, SW_HIDE.0 as u32);
        assert_eq!(placement.showCmd, SW_SHOWMINIMIZED.0 as u32);
        assert_eq!(hidden.flags, placement.flags);
        assert_eq!(hidden.length, placement.length);
        assert_eq!(
            (
                hidden.rcNormalPosition.left,
                hidden.rcNormalPosition.top,
                hidden.rcNormalPosition.right,
                hidden.rcNormalPosition.bottom
            ),
            (110, 120, 910, 720)
        );
    }

    #[::core::prelude::v1::test]
    fn revealing_an_initially_minimized_window_preserves_its_mode() {
        assert_eq!(
            initial_show_command(WindowOpenState::Windowed, SW_SHOWMINIMIZED.0 as u32, true),
            Some(SW_SHOWMINIMIZED)
        );
        assert_eq!(
            initial_show_command(WindowOpenState::Windowed, SW_SHOWMINIMIZED.0 as u32, false),
            Some(SW_SHOWMINNOACTIVE)
        );
    }

    #[test]
    fn test_double_click_interval() {
        let state = ClickState::new();
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Right, point(DevicePixels(0), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            2
        );
        state
            .last_click
            .update(|it| it - Duration::from_millis(700));
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            1
        );
    }

    #[test]
    fn test_double_click_spatial_tolerance() {
        let state = ClickState::new();
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(-3), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(3))),
            2
        );
        assert_eq!(
            state.update(MouseButton::Right, point(DevicePixels(3), DevicePixels(2))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Right, point(DevicePixels(10), DevicePixels(0))),
            1
        );
    }
}
