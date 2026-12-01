use std::{cell::Cell, rc::Rc, sync::atomic::Ordering};

use anyhow::Context as _;
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::*,
        Graphics::Gdi::*,
        System::{Ole::RevokeDragDrop, SystemServices::*},
        UI::{
            Controls::*,
            HiDpi::*,
            Input::{Ime::*, KeyboardAndMouse::*},
            WindowsAndMessaging::*,
        },
    },
    core::PCWSTR,
};

use crate::*;
use gpui::*;

pub(crate) const WM_GPUI_CURSOR_STYLE_CHANGED: u32 = WM_USER + 1;
pub(crate) const WM_GPUI_CLOSE_ONE_WINDOW: u32 = WM_USER + 2;
pub(crate) const WM_GPUI_TASK_DISPATCHED_ON_MAIN_THREAD: u32 = WM_USER + 3;
pub(crate) const WM_GPUI_DOCK_MENU_ACTION: u32 = WM_USER + 4;
pub(crate) const WM_GPUI_FORCE_UPDATE_WINDOW: u32 = WM_USER + 5;
pub(crate) const WM_GPUI_KEYBOARD_LAYOUT_CHANGED: u32 = WM_USER + 6;
pub(crate) const WM_GPUI_GPU_DEVICE_LOST: u32 = WM_USER + 7;
/// The GPU device was removed: let go of everything on it.
pub(crate) const WM_GPUI_GPU_DEVICE_REMOVED: u32 = WM_USER + 8;
/// To the platform window: no new GPU device could be made.
pub(crate) const WM_GPUI_GPU_DEVICE_FAILED: u32 = WM_USER + 9;
pub(crate) const WM_GPUI_DISPLAYS_CHANGED: u32 = WM_USER + 10;
pub(crate) const WM_GPUI_DOCUMENT_DRAG: u32 = WM_USER + 11;
pub(crate) const WM_GPUI_WINDOW_MOVE: u32 = WM_USER + 12;
pub(crate) const WM_GPUI_PRESENTABILITY_CHANGED: u32 = WM_USER + 13;
pub(crate) const WM_GPUI_WINDOW_RESIZE: u32 = WM_USER + 14;
/// From the touch keyboard's thread: the pane showed, moved or hid.
pub(crate) const WM_GPUI_INPUT_PANE: u32 = WM_USER + 15;

const SIZE_MOVE_LOOP_TIMER_ID: usize = 1;
const BACKGROUND_PRESS_TIMER_ID: usize = 2;

/// `SK_WINDOW_MOVE=fake`, for a test host: a window move or resize runs a one-second modal loop that
/// pumps messages as the system's does, without the button held and without following the real cursor.
/// A resize moves its edge out by [`FAKE_RESIZE_DRAG`] once, through `WM_SIZING` and `SetWindowPos`.
fn fake_window_move() -> bool {
    static FAKE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAKE.get_or_init(|| {
        std::env::var("SK_WINDOW_MOVE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("fake"))
    })
}

const FAKE_RESIZE_DRAG: i32 = 40;

fn fake_resize_step(handle: HWND, wmsz: u32) {
    let mut rect = RECT::default();
    if unsafe { GetWindowRect(handle, &mut rect) }.is_err() {
        return;
    }
    match wmsz {
        WMSZ_LEFT | WMSZ_TOPLEFT | WMSZ_BOTTOMLEFT => rect.left -= FAKE_RESIZE_DRAG,
        WMSZ_RIGHT | WMSZ_TOPRIGHT | WMSZ_BOTTOMRIGHT => rect.right += FAKE_RESIZE_DRAG,
        _ => {}
    }
    match wmsz {
        WMSZ_TOP | WMSZ_TOPLEFT | WMSZ_TOPRIGHT => rect.top -= FAKE_RESIZE_DRAG,
        WMSZ_BOTTOM | WMSZ_BOTTOMLEFT | WMSZ_BOTTOMRIGHT => rect.bottom += FAKE_RESIZE_DRAG,
        _ => {}
    }
    unsafe {
        SendMessageW(
            handle,
            WM_SIZING,
            Some(WPARAM(wmsz as usize)),
            Some(LPARAM(&mut rect as *mut RECT as isize)),
        );
        SetWindowPos(
            handle,
            None,
            rect.left,
            rect.top,
            rect.right - rect.left,
            rect.bottom - rect.top,
            SWP_NOZORDER | SWP_NOACTIVATE,
        )
        .log_err();
    }
}

fn run_fake_move_loop(handle: HWND, resize: Option<u32>) {
    let wall_ms = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    };
    let began = wall_ms();
    let end = std::time::Instant::now() + std::time::Duration::from_secs(1);
    unsafe {
        SendMessageW(handle, WM_ENTERSIZEMOVE, None, None);
        if let Some(wmsz) = resize {
            fake_resize_step(handle, wmsz);
        }
        let mut msg = MSG::default();
        'pump: loop {
            let left = end.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                break;
            }
            MsgWaitForMultipleObjects(None, false, left.as_millis() as u32 + 1, QS_ALLINPUT);
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                if msg.message == WM_QUIT {
                    PostQuitMessage(msg.wParam.0 as i32);
                    break 'pump;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        SendMessageW(handle, WM_EXITSIZEMOVE, None, None);
    }
    match resize {
        Some(wmsz) => eprintln!(
            "[window-resize] fake size loop {wmsz} {began}..{}",
            wall_ms()
        ),
        None => eprintln!("[window-move] fake move loop {began}..{}", wall_ms()),
    }
}

/// Coordinates window draws on the UI thread. Owned by the platform and
/// shared with every window (like `WindowsPlatformState::cursor_visible`),
/// because the coordination is inherently cross-window: while window A is
/// drawing, a re-entrant paint request for window B must be deferred.
pub(crate) struct DrawCoordinator {
    /// Whether some window is currently inside `draw_window`. Win32 can
    /// re-enter the window procedure while a draw is in progress (e.g.
    /// cross-thread `SendMessage` dispatch during message pumping, or modal
    /// message loops entered by COM calls), and drawing re-entrantly would
    /// nest GPUI draws. Nested draws are wasted work whose output is
    /// immediately redrawn, so we defer them instead.
    drawing: Cell<bool>,
}

impl DrawCoordinator {
    pub(crate) fn new() -> Self {
        Self {
            drawing: Cell::new(false),
        }
    }

    fn try_begin_draw(&self) -> Option<DrawWindowGuard<'_>> {
        // This only covers the `draw_window` span (which extends past the GPUI
        // draw, through presentation and IME updates). Requests that arrive
        // re-entrantly during GPUI-initiated draws (e.g. key dispatch or
        // opening a window draws synchronously) are deferred by GPUI's
        // `on_request_frame` callback itself, which no-ops in that case.
        if self.drawing.get() {
            None
        } else {
            self.drawing.set(true);
            Some(DrawWindowGuard { coordinator: self })
        }
    }
}

struct DrawWindowGuard<'a> {
    coordinator: &'a DrawCoordinator,
}

impl Drop for DrawWindowGuard<'_> {
    fn drop(&mut self) {
        self.coordinator.drawing.set(false);
    }
}

impl WindowsWindowInner {
    pub(crate) fn handle_msg(
        self: &Rc<Self>,
        handle: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if crate::frame_pacing::message_wants_frame(msg) {
            crate::frame_pacing::wake_frames();
        }
        let handled = match msg {
            WM_MOUSEACTIVATE => self.handle_mouse_activate(handle, lparam),
            WM_CAPTURECHANGED => self.handle_capture_changed(lparam),
            WM_CANCELMODE => {
                self.state.mouse_press.clear_activation();
                None
            }
            WM_ACTIVATE => self.handle_activate_msg(wparam),
            WM_CREATE => self.handle_create_msg(handle),
            WM_MOVE => self.handle_move_msg(handle, lparam),
            WM_SIZE => self.handle_size_msg(wparam, lparam),
            WM_GETMINMAXINFO => self.handle_get_min_max_info_msg(lparam),
            WM_SIZING => self.handle_sizing(handle, wparam.0 as u32, lparam),
            WM_WINDOWPOSCHANGING => self.handle_window_pos_changing(handle, wparam, lparam),
            WM_ENTERSIZEMOVE | WM_ENTERMENULOOP => self.handle_size_move_loop(handle),
            WM_EXITSIZEMOVE | WM_EXITMENULOOP => self.handle_size_move_loop_exit(handle),
            WM_TIMER => self.handle_timer_msg(handle, wparam),
            WM_NCCALCSIZE => self.handle_calc_client_size(handle, wparam, lparam),
            WM_DPICHANGED => self.handle_dpi_changed_msg(handle, wparam, lparam),
            WM_DISPLAYCHANGE => self.handle_display_change_msg(handle),
            WM_NCHITTEST => self.handle_hit_test_msg(handle, lparam),
            WM_PAINT => self.handle_paint_msg(handle),
            WM_CLOSE => self.handle_close_msg(),
            WM_DESTROY => self.handle_destroy_msg(handle),
            WM_POINTERDOWN
            | WM_POINTERUP
            | WM_POINTERUPDATE
            | WM_POINTERLEAVE
            | WM_POINTERCAPTURECHANGED => self.handle_pointer_msg(handle, msg, wparam),
            crate::pen::WM_TABLET_QUERYSYSTEMGESTURESTATUS => Some(crate::pen::TABLET_GESTURES_OFF),
            WM_POINTERDEVICECHANGE | WM_DEVICECHANGE => {
                crate::touch::devices_changed();
                None
            }
            WM_MOUSEMOVE => self.handle_mouse_move_msg(handle, lparam, wparam),
            WM_INPUT => self.handle_raw_input_msg(lparam),
            WM_MOUSELEAVE | WM_NCMOUSELEAVE => self.handle_mouse_leave_msg(),
            WM_NCMOUSEMOVE => self.handle_nc_mouse_move_msg(handle, lparam),
            // Treat double click as a second single click, since we track the double clicks ourselves.
            // If you don't interact with any elements, this will fall through to the windows default
            // behavior of toggling whether the window is maximized.
            WM_NCLBUTTONDBLCLK | WM_NCLBUTTONDOWN => {
                self.handle_nc_mouse_down_msg(handle, MouseButton::Left, wparam, lparam)
            }
            WM_NCRBUTTONDOWN => {
                self.handle_nc_mouse_down_msg(handle, MouseButton::Right, wparam, lparam)
            }
            WM_NCMBUTTONDOWN => {
                self.handle_nc_mouse_down_msg(handle, MouseButton::Middle, wparam, lparam)
            }
            WM_NCLBUTTONUP => {
                self.handle_nc_mouse_up_msg(handle, MouseButton::Left, wparam, lparam)
            }
            WM_NCRBUTTONUP => {
                self.handle_nc_mouse_up_msg(handle, MouseButton::Right, wparam, lparam)
            }
            WM_NCMBUTTONUP => {
                self.handle_nc_mouse_up_msg(handle, MouseButton::Middle, wparam, lparam)
            }
            WM_LBUTTONDOWN => self.handle_mouse_down_msg(handle, MouseButton::Left, wparam, lparam),
            WM_RBUTTONDOWN => {
                self.handle_mouse_down_msg(handle, MouseButton::Right, wparam, lparam)
            }
            WM_MBUTTONDOWN => {
                self.handle_mouse_down_msg(handle, MouseButton::Middle, wparam, lparam)
            }
            WM_XBUTTONDOWN => {
                self.handle_xbutton_msg(handle, wparam, lparam, Self::handle_mouse_down_msg)
            }
            WM_LBUTTONUP => self.handle_mouse_up_msg(handle, MouseButton::Left, wparam, lparam),
            WM_RBUTTONUP => self.handle_mouse_up_msg(handle, MouseButton::Right, wparam, lparam),
            WM_MBUTTONUP => self.handle_mouse_up_msg(handle, MouseButton::Middle, wparam, lparam),
            WM_XBUTTONUP => {
                self.handle_xbutton_msg(handle, wparam, lparam, Self::handle_mouse_up_msg)
            }
            WM_MOUSEWHEEL => self.handle_mouse_wheel_msg(handle, wparam, lparam),
            WM_MOUSEHWHEEL => self.handle_mouse_horizontal_wheel_msg(handle, wparam, lparam),
            WM_SYSKEYUP => self.handle_syskeyup_msg(wparam, lparam),
            WM_KEYUP => self.handle_keyup_msg(wparam, lparam),
            WM_CHAR => self.handle_char_msg(wparam),
            WM_IME_STARTCOMPOSITION => self.handle_ime_position(handle),
            WM_IME_COMPOSITION => self.handle_ime_composition(handle, lparam),
            WM_SETCURSOR => self.handle_set_cursor(handle, lparam),
            WM_SETTINGCHANGE => self.handle_system_settings_changed(handle, wparam, lparam),
            WM_INPUTLANGCHANGE => self.handle_input_language_changed(),
            WM_SHOWWINDOW => self.handle_window_visibility_changed(handle, wparam),
            DM_POINTERHITTEST => self.handle_dm_pointer_hit_test(wparam),
            WM_GETOBJECT => self.handle_wm_getobject(wparam, lparam),
            WM_SYSCOMMAND
                if wparam.0 as u32 & 0xfff0 == SC_MAXIMIZE && !self.state.maximizable.get() =>
            {
                Some(0)
            }
            WM_GPUI_DOCUMENT_DRAG => {
                let pending = self.document_drag.take();
                if let Some((data, done)) = pending {
                    let result = if crate::mouse::primary_button_down() {
                        // OLE's modal loop needs the resize-loop frame timer for JS and paint.
                        self.handle_size_move_loop(handle);
                        let result = crate::drag_source::perform(data);
                        self.handle_size_move_loop_exit(handle);
                        result
                    } else {
                        gpui::DropOperation::None
                    };
                    done(result);
                }
                Some(0)
            }
            WM_GPUI_WINDOW_MOVE => self.handle_window_move(handle),
            WM_GPUI_WINDOW_RESIZE => self.handle_window_resize(handle, wparam.0 as u32),
            WM_GPUI_PRESENTABILITY_CHANGED => self.handle_presentability_changed(wparam),
            WM_GPUI_CURSOR_STYLE_CHANGED
            | WM_GPUI_FORCE_UPDATE_WINDOW
            | WM_GPUI_GPU_DEVICE_LOST
            | WM_GPUI_GPU_DEVICE_REMOVED
            | WM_GPUI_INPUT_PANE => self.handle_gpui_events(handle, msg, wparam, lparam),
            _ => None,
        };
        // Capture can be lost inside an input callback. Deliver its releases once dispatch unwinds.
        self.dispatch_cancelled_mouse_ups();
        if let Some(n) = handled {
            LRESULT(n)
        } else {
            unsafe { DefWindowProcW(handle, msg, wparam, lparam) }
        }
    }

    fn handle_move_msg(self: &Rc<Self>, handle: HWND, lparam: LPARAM) -> Option<isize> {
        self.state.pointer_lock.follow_window();
        let origin = logical_point(
            lparam.signed_loword() as f32,
            lparam.signed_hiword() as f32,
            self.state.scale_factor.get(),
        );
        self.state.origin.set(origin);
        let size = self.state.logical_size.get();
        let center_x = origin.x.as_f32() + size.width.as_f32() / 2.;
        let center_y = origin.y.as_f32() + size.height.as_f32() / 2.;
        let monitor_bounds = self.state.display.get().bounds();
        if center_x < monitor_bounds.left().as_f32()
            || center_x > monitor_bounds.right().as_f32()
            || center_y < monitor_bounds.top().as_f32()
            || center_y > monitor_bounds.bottom().as_f32()
        {
            // center of the window may have moved to another monitor
            let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONULL) };
            // minimize the window can trigger this event too, in this case,
            // monitor is invalid, we do nothing.
            if !monitor.is_invalid() && self.state.display.get().handle != monitor {
                // we will get the same monitor if we only have one
                self.set_display(WindowsDisplay::new(
                    WindowsDisplay::display_id_for_monitor(monitor),
                )?);
            }
        }
        if let Some(mut callback) = self.state.callbacks.moved.take() {
            callback();
            self.state.callbacks.moved.set(Some(callback));
        }
        Some(0)
    }

    fn handle_get_min_max_info_msg(&self, lparam: LPARAM) -> Option<isize> {
        let constraints = self.state.size_constraints.get();
        if constraints.min.is_none() && constraints.max.is_none() {
            return None;
        }
        let scale = self.state.scale_factor.get();
        let border = &self.state.border_offset;
        let info = unsafe { &mut *(lparam.0 as *mut MINMAXINFO) };
        if let Some(min) = constraints.min {
            info.ptMinTrackSize.x = ((min.width.as_f32() * scale).ceil() as i32)
                .saturating_add(border.width_offset.get());
            info.ptMinTrackSize.y = ((min.height.as_f32() * scale).ceil() as i32)
                .saturating_add(border.height_offset.get());
        }
        if let Some(max) = constraints.max {
            info.ptMaxTrackSize.x = ((max.width.as_f32() * scale).floor() as i32)
                .saturating_add(border.width_offset.get())
                .max(info.ptMinTrackSize.x);
            info.ptMaxTrackSize.y = ((max.height.as_f32() * scale).floor() as i32)
                .saturating_add(border.height_offset.get())
                .max(info.ptMinTrackSize.y);
        }
        Some(0)
    }

    fn handle_sizing(&self, hwnd: HWND, edge: u32, lparam: LPARAM) -> Option<isize> {
        let constraints = self.state.size_constraints.get();
        constraints.aspect?;
        let scale = self.state.scale_factor.get();
        let mut frame = RECT::default();
        let mut client = RECT::default();
        unsafe {
            GetWindowRect(hwnd, &mut frame).ok()?;
            GetClientRect(hwnd, &mut client).ok()?;
        }
        let non_client = size(
            frame.right - frame.left - client.right,
            frame.bottom - frame.top - client.bottom,
        );
        // SAFETY: WM_SIZING supplies a writable proposed window rectangle.
        let rect = unsafe { &mut *(lparam.0 as *mut RECT) };
        fit_sizing_rect(rect, edge, non_client, scale, constraints);
        Some(1)
    }

    /// In the sizing loop DWM shows a new rect at its next composition, and a frame drawn after
    /// `WM_SIZE` lands a composition later: the strip a window grew by shows what is behind it, and
    /// a left or top edge shifts the old content. A window that only grows presents its new size first
    /// (clipped by the old rect until the rect follows); one that shrinks in either direction does not,
    /// since its new frame would leave part of the old rect uncovered.
    fn handle_window_pos_changing(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if !self.size_move_loop.get() {
            return None;
        }
        // The size after the default handling, which applies WM_GETMINMAXINFO.
        let result = unsafe { DefWindowProcW(handle, WM_WINDOWPOSCHANGING, wparam, lparam) };
        // SAFETY: WM_WINDOWPOSCHANGING's lparam is a valid WINDOWPOS for the duration of the message.
        let pos = unsafe { &*(lparam.0 as *const WINDOWPOS) };
        if pos.flags.contains(SWP_NOSIZE) {
            return Some(result.0);
        }
        let mut frame = RECT::default();
        let mut client = RECT::default();
        unsafe {
            if GetWindowRect(handle, &mut frame).is_err()
                || GetClientRect(handle, &mut client).is_err()
            {
                return Some(result.0);
            }
        }
        let width = pos.cx - (frame.right - frame.left - client.right);
        let height = pos.cy - (frame.bottom - frame.top - client.bottom);
        if width < client.right
            || height < client.bottom
            || (width, height) == (client.right, client.bottom)
        {
            return Some(result.0);
        }
        let new_size = size(DevicePixels(width.max(1)), DevicePixels(height.max(1)));
        self.handle_size_change(new_size, self.state.scale_factor.get(), true);
        self.draw_window(handle, true);
        Some(result.0)
    }

    fn handle_size_msg(self: &Rc<Self>, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        // Minimizing and restoring both arrive as `WM_SIZE`; the deferred report
        // reads `IsIconic` at delivery, so one call covers both directions.
        self.report_visibility();
        self.state.pointer_lock.follow_window();

        // Don't resize the renderer when the window is minimized, but record that it was minimized so
        // that on restore the swap chain can be recreated via `update_drawable_size_even_if_unchanged`.
        if wparam.0 == SIZE_MINIMIZED as usize {
            self.state
                .restore_from_minimized
                .set(self.state.callbacks.request_frame.take());
            return Some(0);
        }

        let width = lparam.loword().max(1) as i32;
        let height = lparam.hiword().max(1) as i32;
        let new_size = size(DevicePixels(width), DevicePixels(height));

        let scale_factor = self.state.scale_factor.get();
        let mut should_resize_renderer = false;
        if let Some(restore_from_minimized) = self.state.restore_from_minimized.take() {
            self.state
                .callbacks
                .request_frame
                .set(Some(restore_from_minimized));
        } else {
            should_resize_renderer = true;
        }

        self.handle_size_change(new_size, scale_factor, should_resize_renderer);
        Some(0)
    }

    fn handle_size_change(
        &self,
        device_size: Size<DevicePixels>,
        scale_factor: f32,
        should_resize_renderer: bool,
    ) {
        let new_logical_size = device_size.to_pixels(scale_factor);

        self.state.logical_size.set(new_logical_size);
        if should_resize_renderer
            && let Err(e) = self.state.renderer.borrow_mut().resize(device_size)
        {
            log::error!("Failed to resize renderer, invalidating devices: {}", e);
            self.state
                .invalidate_devices
                .store(true, std::sync::atomic::Ordering::Release);
        }
        if let Some(mut callback) = self.state.callbacks.resize.take() {
            callback(new_logical_size, scale_factor);
            self.state.callbacks.resize.set(Some(callback));
        }
    }

    fn handle_size_move_loop(&self, handle: HWND) -> Option<isize> {
        self.state.mouse_press.clear_activation();
        // A Present that blocks on the compositor inside this modal loop
        // stalls the loop's own message pumping — the window "teleports"
        // after the cursor. Drop frames instead while the loop runs (see
        // DirectXRenderer::present_no_wait).
        self.state.renderer.borrow_mut().set_present_no_wait(true);
        self.size_move_loop.set(true);
        unsafe {
            let ret = SetTimer(
                Some(handle),
                SIZE_MOVE_LOOP_TIMER_ID,
                USER_TIMER_MINIMUM,
                None,
            );
            if ret == 0 {
                log::error!(
                    "unable to create timer: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        None
    }

    fn handle_size_move_loop_exit(&self, handle: HWND) -> Option<isize> {
        self.state.renderer.borrow_mut().set_present_no_wait(false);
        self.size_move_loop.set(false);
        unsafe {
            win32_call(|| KillTimer(Some(handle), SIZE_MOVE_LOOP_TIMER_ID)).log_err();
        }
        // A frame dropped by the no-wait mode may have left stale content on
        // screen. The renderer reports a dropped frame as drawn, so the window
        // is no longer dirty and the vsync thread's invalidation alone draws
        // nothing: a resize that ended on a dropped frame kept its stretched
        // content until something else changed. Force the next draw.
        self.state.force_render_pending.set(true);
        None
    }

    fn handle_window_move(&self, handle: HWND) -> Option<isize> {
        self.window_move_pending.set(false);
        if self.state.is_fullscreen() {
            return Some(0);
        }
        if fake_window_move() {
            unsafe { ReleaseCapture().log_err() };
            run_fake_move_loop(handle, None);
            return Some(0);
        }
        // The press can end between the request and this message: the loop starts only while the
        // button is held, as it does from a caption press.
        if unsafe { GetKeyState(VK_LBUTTON.0 as i32) } >= 0 {
            if !self.state.is_maximized() {
                self.start_touch_drag(handle, None);
            }
            return Some(0);
        }
        let mut cursor = POINT::default();
        unsafe { GetCursorPos(&mut cursor) }.log_err()?;
        let at = (cursor.x as u16 as u32) | ((cursor.y as u16 as u32) << 16);
        unsafe {
            ReleaseCapture().log_err();
            // Not through the window procedure, where the press would reach gpui as a second mouse-down.
            DefWindowProcW(
                handle,
                WM_NCLBUTTONDOWN,
                WPARAM(HTCAPTION as usize),
                LPARAM(at as isize),
            );
        }
        Some(0)
    }

    fn handle_window_resize(&self, handle: HWND, wmsz: u32) -> Option<isize> {
        self.window_move_pending.set(false);
        // The system offers no border resize on these either.
        if self.state.is_fullscreen() || self.state.is_maximized() {
            return Some(0);
        }
        if fake_window_move() {
            unsafe { ReleaseCapture().log_err() };
            run_fake_move_loop(handle, Some(wmsz));
            return Some(0);
        }
        if unsafe { GetKeyState(VK_LBUTTON.0 as i32) } >= 0 {
            self.start_touch_drag(handle, Some(wmsz));
            return Some(0);
        }
        let mut cursor = POINT::default();
        unsafe { GetCursorPos(&mut cursor) }.log_err()?;
        let at = (cursor.x as u16 as u32) | ((cursor.y as u16 as u32) << 16);
        unsafe {
            ReleaseCapture().log_err();
            DefWindowProcW(
                handle,
                WM_SYSCOMMAND,
                WPARAM((SC_SIZE | wmsz) as usize),
                LPARAM(at as isize),
            );
        }
        Some(0)
    }

    fn handle_timer_msg(&self, handle: HWND, wparam: WPARAM) -> Option<isize> {
        if wparam.0 == BACKGROUND_PRESS_TIMER_ID {
            if !self.state.mouse_press.tracking_background_press()
                || !self.poll_background_press(handle)
            {
                // KillTimer can leave a final WM_TIMER in the queue.
                let _ = unsafe { KillTimer(Some(handle), BACKGROUND_PRESS_TIMER_ID) };
            }
            Some(0)
        } else if wparam.0 == SIZE_MOVE_LOOP_TIMER_ID {
            let mut runnables = self.main_receiver.clone().try_iter();
            while let Some(Ok(runnable)) = runnables.next() {
                WindowsDispatcher::execute_runnable(runnable);
            }
            self.handle_paint_msg(handle)
        } else {
            None
        }
    }

    fn poll_background_press(&self, handle: HWND) -> bool {
        let mut screen = POINT::default();
        if unsafe { GetCursorPos(&mut screen) }.is_err() {
            self.reconcile_mouse_buttons(handle, !MK_LBUTTON);
            return false;
        }
        let mut client = screen;
        if !unsafe { ScreenToClient(handle, &mut client) }.as_bool() {
            self.reconcile_mouse_buttons(handle, !MK_LBUTTON);
            return false;
        }
        let position = logical_point(
            client.x as f32,
            client.y as f32,
            self.state.scale_factor.get(),
        );
        let over_client = Bounds::new(Point::default(), self.state.logical_size.get())
            .contains(&position)
            && unsafe { WindowFromPoint(screen) } == handle;
        if !crate::mouse::primary_button_down() {
            // Inside, the real button-up still owns the click and its activation.
            if !over_client {
                self.reconcile_mouse_buttons(handle, !MK_LBUTTON);
            }
            return false;
        }
        // A background HWND only receives captured mouse input over its visible client area.
        if !over_client && self.state.mouse_position.get() != Some(position) {
            crate::frame_pacing::wake_frames();
            self.dispatch_mouse_move(position, Some(MouseButton::Left));
        }
        true
    }

    fn handle_paint_msg(&self, handle: HWND) -> Option<isize> {
        self.draw_window(handle, false)
    }

    fn handle_close_msg(&self) -> Option<isize> {
        let mut callback = self.state.callbacks.should_close.take()?;
        let should_close = callback();
        self.state.callbacks.should_close.set(Some(callback));
        if should_close { None } else { Some(0) }
    }

    fn handle_destroy_msg(&self, handle: HWND) -> Option<isize> {
        self.state.haptics.borrow_mut().clear();
        self.state.pointer_lock.unlock();
        self.touch_keyboard.stop();
        // The handle is invalid once this returns, while gpui may still ask for the bounds.
        self.state
            .destroyed
            .set(Some(self.state.calculate_window_bounds()));
        unsafe { RevokeDragDrop(handle).log_err() };
        let callback = { self.state.callbacks.close.take() };
        // Re-enable parent window if this was a modal dialog
        if let Some(parent_hwnd) = self.parent_hwnd {
            unsafe {
                let _ = EnableWindow(parent_hwnd, true);
                let _ = SetForegroundWindow(parent_hwnd);
            }
        }

        if let Some(callback) = callback {
            callback();
        }
        unsafe {
            PostMessageW(
                Some(self.platform_window_handle),
                WM_GPUI_CLOSE_ONE_WINDOW,
                WPARAM(self.validation_number),
                LPARAM(handle.0 as isize),
            )
            .log_err();
        }
        Some(0)
    }

    fn handle_mouse_move_msg(&self, handle: HWND, lparam: LPARAM, wparam: WPARAM) -> Option<isize> {
        self.start_tracking_mouse(handle, TME_LEAVE);
        let scale_factor = self.state.scale_factor.get();
        let held = MODIFIERKEYS_FLAGS(wparam.loword() as u32);
        self.reconcile_mouse_buttons(handle, held);
        let pressed_button = crate::mouse::pressed_buttons(held).next();
        if let Some(moved) = self.state.pointer_lock.on_mouse_move(scale_factor) {
            if moved {
                self.deliver_locked_move(pressed_button);
            }
            return Some(0);
        }
        self.restore_cursor_after_hide();

        let x = lparam.signed_loword() as f32;
        let y = lparam.signed_hiword() as f32;
        let new_position = logical_point(x, y, scale_factor);
        self.dispatch_mouse_move(new_position, pressed_button)
    }

    fn dispatch_mouse_move(
        &self,
        new_position: Point<Pixels>,
        pressed_button: Option<MouseButton>,
    ) -> Option<isize> {
        self.state.mouse_press.moved(new_position);

        // Suppress synthetic WM_MOUSEMOVE events that Windows fires when a window
        // repaints under the cursor (e.g. command palette opening). These are not
        // real mouse movements and should not move the editor cursor or clobber
        // selections. A real move always has a different position OR a button held.
        if pressed_button.is_none() && Some(new_position) == self.state.mouse_position.get() {
            return Some(1);
        }
        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };

        self.state.mouse_position.set(Some(new_position));
        let input = PlatformInput::MouseMove(MouseMoveEvent {
            position: new_position,
            pressed_button,
            modifiers: current_modifiers(),
        });
        let handled = !func(input).propagate;
        self.state.callbacks.input.set(Some(func));
        if handled { Some(0) } else { Some(1) }
    }

    fn handle_pointer_msg(&self, handle: HWND, msg: u32, wparam: WPARAM) -> Option<isize> {
        use windows::Win32::UI::Input::Pointer::GetPointerType;
        let pointer_id = wparam.loword() as u32;
        let mut kind = POINTER_INPUT_TYPE::default();
        // SAFETY: plain out-parameter.
        let known = unsafe { GetPointerType(pointer_id, &mut kind) }.is_ok();
        let touch = known && kind == PT_TOUCH;
        if msg == WM_POINTERDOWN && (touch || known && kind == PT_PEN) {
            self.touch_keyboard.touched();
        }
        if touch || self.state.touch.find(pointer_id).is_some() {
            return self.handle_touch_msg(handle, msg, wparam);
        }
        self.handle_pen_msg(handle, msg, wparam)
    }

    /// A finger's pointer message as a [`TouchEvent`]. Always handled, so the system neither
    /// promotes the contact to mouse input nor runs its own gestures on it.
    fn handle_touch_msg(&self, handle: HWND, msg: u32, wparam: WPARAM) -> Option<isize> {
        let pointer_id = wparam.loword() as u32;
        let message_flags = wparam.hiword() as u32;
        let reading = crate::touch::read(handle, pointer_id);
        let scale = self.state.scale_factor.get();
        crate::touch_trace::record(msg, pointer_id, message_flags, reading.as_ref(), scale);
        match self
            .state
            .touch
            .drag_step(msg, pointer_id, message_flags, reading.as_ref())
        {
            Some(crate::touch::DragStep::Follow(drag, screen)) => {
                crate::touch::drag_to(handle, &drag, screen);
                return Some(0);
            }
            Some(crate::touch::DragStep::Stop) => return Some(0),
            Some(crate::touch::DragStep::Release) | None => {}
        }
        let events =
            self.state
                .touch
                .apply(msg, pointer_id, message_flags, reading.as_ref(), scale);
        for event in events {
            self.deliver_touch(event);
        }
        Some(0)
    }

    /// An end the window cannot take now (a nested message loop holds its input callback) is
    /// delivered as a cancel with the next touch event, so no contact stays down for the app.
    fn deliver_touch(&self, event: TouchEvent) {
        match self.state.callbacks.input.take() {
            Some(mut func) => {
                for event in self.state.touch.outbox(event, true) {
                    func(PlatformInput::Touch(event));
                }
                self.state.callbacks.input.set(Some(func));
            }
            None => {
                self.state.touch.outbox(event, false);
            }
        }
    }

    /// A move or resize asked for while a finger, not the mouse, is down: the finger drives it
    /// (no snap layouts, which only the system's mouse loop offers) and ends for the app.
    fn start_touch_drag(&self, handle: HWND, resize: Option<u32>) -> bool {
        let Some((pointer_id, id, position, from)) = self.state.touch.first() else {
            return false;
        };
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(handle, &mut rect) }
            .log_err()
            .is_none()
        {
            return false;
        }
        self.state.touch.set_drag(Some(crate::touch::Drag {
            pointer_id,
            from,
            rect,
            resize,
        }));
        self.state.touch.end(pointer_id);
        self.deliver_touch(TouchEvent {
            id,
            phase: TouchPhase::Cancelled,
            position,
            ..Default::default()
        });
        true
    }

    /// A pen's pointer message as a [`PenEvent`]; `None` (the system's mouse emulation) for any
    /// other pointer, and while the pointer is locked.
    fn handle_pen_msg(&self, handle: HWND, msg: u32, wparam: WPARAM) -> Option<isize> {
        if self.state.pointer_lock.is_locked() {
            return None;
        }
        let pointer_id = wparam.loword() as u32;
        let leaving = matches!(msg, WM_POINTERLEAVE | WM_POINTERCAPTURECHANGED);
        if leaving || msg == WM_POINTERUP {
            self.state
                .haptics
                .borrow_mut()
                .pen_ended(pointer_id, leaving);
        }
        let readings = crate::pen::read(handle, pointer_id)?;
        let latest = *readings.last()?;
        if latest.pointer_flags & windows::Win32::UI::Input::Pointer::POINTER_FLAG_CANCELED.0 != 0 {
            self.state.haptics.borrow_mut().pen_ended(pointer_id, true);
        } else if !leaving {
            self.state
                .haptics
                .borrow_mut()
                .observe_pen(pointer_id, latest.in_contact());
        }
        let scale = self.state.scale_factor.get();
        if msg != WM_POINTERLEAVE && msg != WM_POINTERCAPTURECHANGED {
            self.start_tracking_mouse(handle, TME_LEAVE);
            self.restore_cursor_after_hide();
        }
        let mut samples: Vec<PenSample> = readings.iter().map(|r| r.sample(scale)).collect();
        let sample = samples.pop().unwrap_or_default();
        let position = crate::pen::position(&latest, scale);
        let physical = point(
            DevicePixels(latest.x.round() as i32),
            DevicePixels(latest.y.round() as i32),
        );
        let steps = crate::pen::steps(
            msg,
            latest.in_contact(),
            latest.barrel(),
            self.state.pen.down.get(),
        );
        let mut func = self.state.callbacks.input.take()?;
        self.state.mouse_position.set(Some(position));
        let modifiers = current_modifiers();
        for step in steps {
            let action = match step {
                crate::pen::PenStep::Down(button) => {
                    self.state.pen.down.set(Some(button));
                    PenAction::Down(MouseDownEvent {
                        button,
                        position,
                        modifiers,
                        click_count: self.state.click_state.update(button, physical),
                        first_mouse: false,
                    })
                }
                crate::pen::PenStep::Up(button) => {
                    self.state.pen.down.set(None);
                    PenAction::Up(MouseUpEvent {
                        button,
                        position,
                        modifiers,
                        click_count: self.state.click_state.current_count.get(),
                    })
                }
                crate::pen::PenStep::Move(pressed_button) => PenAction::Move(MouseMoveEvent {
                    position,
                    pressed_button,
                    modifiers,
                }),
                crate::pen::PenStep::Exited => PenAction::Exited(MouseExitEvent {
                    position,
                    pressed_button: None,
                    modifiers,
                }),
            };
            let in_contact = matches!(action, PenAction::Down(_))
                || matches!(&action, PenAction::Move(m) if m.pressed_button.is_some());
            func(PlatformInput::Pen(PenEvent {
                action,
                pen: PenInput {
                    pointer_id,
                    eraser: latest.eraser(),
                    barrel: latest.barrel(),
                    in_contact,
                    sample,
                    history: std::mem::take(&mut samples),
                },
            }));
        }
        self.state.callbacks.input.set(Some(func));
        Some(0)
    }

    fn handle_raw_input_msg(&self, lparam: LPARAM) -> Option<isize> {
        if self.state.pointer_lock.on_raw_input(lparam) {
            self.deliver_locked_move(pressed_button_from_keys());
        }
        // `DefWindowProc` frees the input's buffer.
        None
    }

    /// A move while the pointer is locked: gpui pins it to the lock position and reads its
    /// motion from `take_pointer_motion`.
    fn deliver_locked_move(&self, pressed_button: Option<MouseButton>) {
        let Some(mut func) = self.state.callbacks.input.take() else {
            return;
        };
        let input = PlatformInput::MouseMove(MouseMoveEvent {
            position: self.state.mouse_position.get().unwrap_or_default(),
            pressed_button,
            modifiers: current_modifiers(),
        });
        func(input);
        self.state.callbacks.input.set(Some(func));
    }

    fn handle_mouse_leave_msg(&self) -> Option<isize> {
        self.state.hovered.set(false);
        self.state.mouse_position.set(None);
        // The next window's `WM_SETCURSOR` picks its own cursor, so we just clear
        // the flag for tight `is_cursor_visible()` semantics.
        self.state.cursor_visible.store(true, Ordering::Relaxed);
        if let Some(mut callback) = self.state.callbacks.hovered_status_change.take() {
            callback(false);
            self.state
                .callbacks
                .hovered_status_change
                .set(Some(callback));
        }

        Some(0)
    }

    fn handle_syskeyup_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let input = handle_key_event(wparam, lparam, &self.state, |keystroke, native, _| {
            PlatformInput::KeyUp(KeyUpEvent {
                keystroke,
                native: Some(native),
            })
        })?;
        let mut func = self.state.callbacks.input.take()?;

        func(input);
        self.state.callbacks.input.set(Some(func));

        // Always return 0 to indicate that the message was handled, so we could properly handle `ModifiersChanged` event.
        Some(0)
    }

    // It's a known bug that you can't trigger `ctrl-shift-0`. See:
    // https://superuser.com/questions/1455762/ctrl-shift-number-key-combination-has-stopped-working-for-a-few-numbers
    pub(crate) fn handle_keydown_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let Some(input) = handle_key_event(
            wparam,
            lparam,
            &self.state,
            |keystroke, native, prefer_character_input| {
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke,
                    native: Some(native),
                    is_held: lparam.0 & (0x1 << 30) > 0,
                    prefer_character_input,
                })
            },
        ) else {
            return Some(1);
        };

        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };

        let repeat_count = lparam.loword().max(1);
        let repeats = match &input {
            PlatformInput::KeyDown(first) if repeat_count > 1 => {
                Some(PlatformInput::KeyDown(KeyDownEvent {
                    is_held: true,
                    ..first.clone()
                }))
            }
            _ => None,
        };
        let mut handled = !func(input).propagate;
        if let Some(repeat) = repeats {
            // Windows may combine consecutive key downs into a single queued message.
            for _ in 1..repeat_count {
                handled |= !func(repeat.clone()).propagate;
            }
        }

        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { Some(1) }
    }

    fn handle_keyup_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let Some(input) = handle_key_event(wparam, lparam, &self.state, |keystroke, native, _| {
            PlatformInput::KeyUp(KeyUpEvent {
                keystroke,
                native: Some(native),
            })
        }) else {
            return Some(1);
        };

        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };

        let handled = !func(input).propagate;
        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { Some(1) }
    }

    fn handle_char_msg(&self, wparam: WPARAM) -> Option<isize> {
        let input = self.parse_char_message(wparam)?;
        self.with_input_handler(|input_handler| {
            input_handler.replace_text_in_range(None, &input);
        });

        Some(0)
    }

    fn handle_mouse_activate(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        let hit = lparam.loword() as u32;
        let message = lparam.hiword() as u32;
        if !self.is_popup && hit == HTCLIENT && message == WM_LBUTTONDOWN {
            // A native child can forward WM_MOUSEACTIVATE while keeping the button messages.
            let pos = LPARAM(unsafe { GetMessagePos() } as isize);
            let at = POINT {
                x: pos.signed_loword().into(),
                y: pos.signed_hiword().into(),
            };
            if unsafe {
                GetForegroundWindow() == handle || IsChild(handle, WindowFromPoint(at)).as_bool()
            } {
                self.state.mouse_press.clear_activation();
                return Some(MA_ACTIVATE as isize);
            }
        }
        Some(
            self.state
                .mouse_press
                .mouse_activate(self.is_popup, hit, message) as isize,
        )
    }

    fn handle_capture_changed(&self, lparam: LPARAM) -> Option<isize> {
        let new_owner = HWND(lparam.0 as _);
        if !new_owner.is_invalid() {
            self.state.mouse_press.clear_activation();
            let owner_thread = unsafe { GetWindowThreadProcessId(new_owner, None) };
            let this_thread = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
            if owner_thread != 0 && owner_thread != this_thread {
                self.state.mouse_press.capture_lost();
            }
        }
        Some(0)
    }

    fn dispatch_cancelled_mouse_ups(&self) {
        let cancelled = &self.state.mouse_press.cancelled;
        if cancelled.get().0 == 0 {
            return;
        }
        if let Some(mut input) = self.state.callbacks.input.take() {
            for button in crate::mouse::pressed_buttons(cancelled.take()) {
                input(PlatformInput::MouseUp(MouseUpEvent {
                    button,
                    position: point(px(-1_000_000.), px(-1_000_000.)),
                    modifiers: current_modifiers(),
                    click_count: 0,
                }));
            }
            self.state.callbacks.input.set(Some(input));
        }
    }

    fn reconcile_mouse_buttons(&self, handle: HWND, held: MODIFIERKEYS_FLAGS) {
        // OLE, menus and the sizing loop can consume the release. Wait for normal
        // client input before touching the modal owner's gesture.
        if self.size_move_loop.get() {
            return;
        }
        if self.state.mouse_press.reconcile(held)
            && !self.state.mouse_press.any_down()
            && unsafe { GetCapture() } == handle
        {
            unsafe { ReleaseCapture().log_err() };
        }
        self.dispatch_cancelled_mouse_ups();
    }

    fn handle_mouse_down_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let held_before =
            MODIFIERKEYS_FLAGS(wparam.loword() as u32) & !crate::mouse::button_flag(button);
        self.reconcile_mouse_buttons(handle, held_before);
        unsafe { SetCapture(handle) };

        let x = lparam.signed_loword();
        let y = lparam.signed_hiword();
        let physical_point = point(DevicePixels(x as i32), DevicePixels(y as i32));
        let click_count = self.state.click_state.update(button, physical_point);
        let scale_factor = self.state.scale_factor.get();
        let position = logical_point(x as f32, y as f32, scale_factor);
        self.state.mouse_position.set(Some(position));
        let first_mouse = self.state.mouse_press.press(button, position);
        if first_mouse
            && crate::mouse::primary_button_down()
            && unsafe {
                SetTimer(
                    Some(handle),
                    BACKGROUND_PRESS_TIMER_ID,
                    USER_TIMER_MINIMUM,
                    None,
                )
            } == 0
        {
            log::error!(
                "could not track a background press: {}",
                std::io::Error::last_os_error()
            );
        }
        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };

        let input = PlatformInput::MouseDown(MouseDownEvent {
            button,
            position,
            modifiers: current_modifiers(),
            click_count,
            first_mouse,
        });
        let handled = !func(input).propagate;
        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { Some(1) }
    }

    fn handle_mouse_up_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let held_before =
            MODIFIERKEYS_FLAGS(wparam.loword() as u32) | crate::mouse::button_flag(button);
        self.reconcile_mouse_buttons(handle, held_before);
        let x = lparam.signed_loword();
        let y = lparam.signed_hiword();
        let position = logical_point(x as f32, y as f32, self.state.scale_factor.get());
        let activate = self.state.mouse_press.release(button, position);
        if !self.state.mouse_press.any_down() && unsafe { GetCapture() } == handle {
            unsafe { ReleaseCapture().log_err() };
        }
        if activate {
            let mut at = POINT {
                x: x.into(),
                y: y.into(),
            };
            unsafe {
                if ClientToScreen(handle, &mut at).as_bool()
                    && GetAncestor(WindowFromPoint(at), GA_ROOT) == handle
                {
                    let _ = SetForegroundWindow(handle);
                    let _ = SetActiveWindow(handle);
                }
            }
        }
        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };
        let click_count = self.state.click_state.current_count.get();

        let input = PlatformInput::MouseUp(MouseUpEvent {
            button,
            position,
            modifiers: current_modifiers(),
            click_count,
        });
        let handled = !func(input).propagate;
        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { Some(1) }
    }

    fn handle_xbutton_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
        handler: impl Fn(&Self, HWND, MouseButton, WPARAM, LPARAM) -> Option<isize>,
    ) -> Option<isize> {
        let nav_dir = match wparam.hiword() {
            XBUTTON1 => NavigationDirection::Back,
            XBUTTON2 => NavigationDirection::Forward,
            _ => return Some(1),
        };
        handler(self, handle, MouseButton::Navigate(nav_dir), wparam, lparam)
    }

    fn handle_mouse_wheel_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let modifiers = current_modifiers();

        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };
        let scale_factor = self.state.scale_factor.get();
        let wheel_scroll_amount = match modifiers.shift {
            true => self
                .system_settings()
                .mouse_wheel_settings
                .wheel_scroll_chars
                .get(),
            false => self
                .system_settings()
                .mouse_wheel_settings
                .wheel_scroll_lines
                .get(),
        };

        let wheel_distance =
            (wparam.signed_hiword() as f32 / WHEEL_DELTA as f32) * wheel_scroll_amount as f32;
        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
        let input = PlatformInput::Scroll(ScrollEvent {
            position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
            delta: ScrollDelta::Lines(match modifiers.shift {
                true => Point {
                    x: wheel_distance,
                    y: 0.0,
                },
                false => Point {
                    y: wheel_distance,
                    x: 0.0,
                },
            }),
            modifiers,
            touch_phase: TouchPhase::Moved,
            source: ScrollSource::Pointer,
        });
        let handled = !func(input).propagate;
        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { Some(1) }
    }

    fn handle_mouse_horizontal_wheel_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let Some(mut func) = self.state.callbacks.input.take() else {
            return Some(1);
        };
        let scale_factor = self.state.scale_factor.get();
        let wheel_scroll_chars = self
            .system_settings()
            .mouse_wheel_settings
            .wheel_scroll_chars
            .get();

        let wheel_distance =
            (-wparam.signed_hiword() as f32 / WHEEL_DELTA as f32) * wheel_scroll_chars as f32;
        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
        let event = PlatformInput::Scroll(ScrollEvent {
            position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
            delta: ScrollDelta::Lines(Point {
                x: wheel_distance,
                y: 0.0,
            }),
            modifiers: current_modifiers(),
            touch_phase: TouchPhase::Moved,
            source: ScrollSource::Pointer,
        });
        let handled = !func(event).propagate;
        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { Some(1) }
    }

    fn retrieve_caret_position(&self) -> Option<POINT> {
        self.with_input_handler_and_scale_factor(|input_handler, scale_factor| {
            let caret_range = input_handler.selected_text_range(false)?;
            let caret_position = input_handler.bounds_for_range(caret_range.range)?;
            Some(POINT {
                // logical to physical
                x: (caret_position.origin.x.as_f32() * scale_factor) as i32,
                y: (caret_position.origin.y.as_f32() * scale_factor) as i32
                    + ((caret_position.size.height.as_f32() * scale_factor) as i32 / 2),
            })
        })
    }

    fn handle_ime_position(&self, handle: HWND) -> Option<isize> {
        if let Some(caret_position) = self.retrieve_caret_position() {
            self.update_ime_position(handle, caret_position);
        }
        Some(0)
    }

    pub(crate) fn update_ime_position(&self, handle: HWND, caret_position: POINT) {
        let Some(ctx) = ImeContext::get(handle) else {
            return;
        };
        unsafe {
            ImmSetCompositionWindow(
                *ctx,
                &COMPOSITIONFORM {
                    dwStyle: CFS_POINT,
                    ptCurrentPos: caret_position,
                    ..Default::default()
                },
            )
            .ok()
            .log_err();

            ImmSetCandidateWindow(
                *ctx,
                &CANDIDATEFORM {
                    dwStyle: CFS_CANDIDATEPOS,
                    ptCurrentPos: caret_position,
                    ..Default::default()
                },
            )
            .ok()
            .log_err();
        }
    }

    /// Whether the input context was just re-attached.
    fn update_ime_enabled(&self, handle: HWND) -> bool {
        let ime_enabled = self
            .with_input_handler(|input_handler| input_handler.query_accepts_text_input())
            .unwrap_or(false);
        if ime_enabled == self.state.ime_enabled.get() {
            return false;
        }
        self.state.ime_enabled.set(ime_enabled);
        unsafe {
            if ime_enabled {
                ImmAssociateContextEx(handle, HIMC::default(), IACE_DEFAULT)
                    .ok()
                    .log_err();
            } else {
                // The IME context is per-thread, so without this check a change in this
                // window's text input state could commit an IME composition happening in another window.
                if GetFocus() == handle
                    && let Some(ctx) = ImeContext::get(handle)
                {
                    ImmNotifyIME(*ctx, NI_COMPOSITIONSTR, CPS_COMPLETE, 0)
                        .ok()
                        .log_err();
                }
                ImmAssociateContextEx(handle, HIMC::default(), 0)
                    .ok()
                    .log_err();
            }
        }
        ime_enabled
    }

    fn handle_ime_composition(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        let ctx = ImeContext::get(handle)?;
        self.handle_ime_composition_inner(*ctx, lparam)
    }

    fn handle_ime_composition_inner(&self, ctx: HIMC, lparam: LPARAM) -> Option<isize> {
        let lparam = lparam.0 as u32;
        if lparam == 0 {
            // Japanese IME may send this message with lparam = 0, which indicates that
            // there is no composition string.
            self.with_input_handler(|input_handler| {
                input_handler.replace_text_in_range(None, "");
            })?;
            Some(0)
        } else {
            if lparam & GCS_RESULTSTR.0 > 0 {
                let comp_result = parse_ime_composition_string(ctx, GCS_RESULTSTR)?;
                self.with_input_handler(|input_handler| {
                    input_handler
                        .replace_text_in_range(None, &String::from_utf16_lossy(&comp_result));
                })?;
            }
            if lparam & GCS_COMPSTR.0 > 0 {
                let comp_string = parse_ime_composition_string(ctx, GCS_COMPSTR)?;
                let caret_pos =
                    (!comp_string.is_empty() && lparam & GCS_CURSORPOS.0 > 0).then(|| {
                        let cursor_pos = retrieve_composition_cursor_position(ctx);
                        let pos = if should_use_ime_cursor_position(ctx, cursor_pos) {
                            cursor_pos
                        } else {
                            comp_string.len()
                        };
                        pos..pos
                    });
                self.with_input_handler(|input_handler| {
                    input_handler.replace_and_mark_text_in_range(
                        None,
                        &String::from_utf16_lossy(&comp_string),
                        caret_pos,
                    );
                })?;
            }
            if lparam & (GCS_RESULTSTR.0 | GCS_COMPSTR.0) > 0 {
                return Some(0);
            }

            // currently, we don't care other stuff
            None
        }
    }

    fn handle_calc_client_size(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if !self.hide_title_bar || self.state.is_fullscreen() || wparam.0 == 0 {
            return None;
        }

        unsafe {
            let params = lparam.0 as *mut NCCALCSIZE_PARAMS;
            let saved_top = (*params).rgrc[0].top;
            let result = DefWindowProcW(handle, WM_NCCALCSIZE, wparam, lparam);
            (*params).rgrc[0].top = saved_top;
            if self.state.is_maximized() {
                let dpi = GetDpiForWindow(handle);
                (*params).rgrc[0].top += get_frame_thicknessx(dpi);
            }
            Some(result.0 as isize)
        }
    }

    fn handle_activate_msg(self: &Rc<Self>, wparam: WPARAM) -> Option<isize> {
        self.state.mouse_press.clear_activation();
        let activated = wparam.loword() > 0;

        let events = self
            .state
            .a11y
            .try_borrow_mut()
            .ok()
            .and_then(|mut a11y| a11y.as_mut()?.adapter.update_window_focus_state(activated));
        if let Some(events) = events {
            events.raise();
        }

        let this = self.clone();

        if !activated {
            this.state.haptics.borrow_mut().clear();
            this.state.pointer_lock.unlock();
            this.state.dead_keys.borrow_mut().clear();
            this.state.cursor_visible.store(true, Ordering::Relaxed);
        }

        // When the window is activated (gains focus), reset the modifier tracking state.
        // This fixes the issue where Alt-Tab away and back leaves stale modifier state
        // (especially the Alt key) because Windows doesn't always send key-up events to
        // windows that have lost focus.
        if activated {
            this.state.last_reported_modifiers.set(None);
            this.state.last_reported_capslock.set(None);

            if let Some(mut func) = this.state.callbacks.input.take() {
                let input = PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                    modifiers: current_modifiers(),
                    capslock: current_capslock(),
                });
                func(input);
                this.state.callbacks.input.set(Some(func));
            }
        }

        self.executor
            .spawn(async move {
                // Hiding the active window on close deactivates it; by now it may be gone.
                if this.state.destroyed.get().is_some() {
                    return;
                }
                if let Some(mut func) = this.state.callbacks.active_status_change.take() {
                    func(activated);
                    this.state.callbacks.active_status_change.set(Some(func));
                }
            })
            .detach();

        None
    }

    fn handle_wm_getobject(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let result = {
            let mut a11y = self.state.a11y.borrow_mut();
            let a11y = a11y.as_mut()?;
            a11y.adapter.handle_wm_getobject(
                accesskit_windows::WPARAM(wparam.0),
                accesskit_windows::LPARAM(lparam.0),
                &mut a11y.activation_handler,
            )?
        };
        // The borrow above must be dropped before calling `.into()`, because
        // it calls `UiaReturnRawElementProvider` which may send a nested
        // `WM_GETOBJECT` back into this window procedure.
        let lresult: accesskit_windows::LRESULT = result.into();
        Some(lresult.0)
    }

    fn handle_create_msg(&self, handle: HWND) -> Option<isize> {
        // SAFETY: plain arguments. For WM_POINTERDEVICECHANGE, which a window gets only once
        // registered.
        let _ = unsafe {
            windows::Win32::UI::Controls::RegisterPointerDeviceNotifications(handle, false)
        };
        if self.hide_title_bar {
            notify_frame_changed(handle);
            Some(0)
        } else {
            None
        }
    }

    fn handle_dpi_changed_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let new_dpi = wparam.loword() as f32;

        let is_maximized = self.state.is_maximized();
        let new_scale_factor = crate::util::dpi_scale_factor(new_dpi);
        self.state.scale_factor.set(new_scale_factor);
        self.state.border_offset.update(handle).log_err();

        self.state
            .direct_manipulation
            .set_scale_factor(new_scale_factor);

        if is_maximized {
            // Get the monitor and its work area at the new DPI
            let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONEAREST) };
            let mut monitor_info: MONITORINFO = unsafe { std::mem::zeroed() };
            monitor_info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
            if unsafe { GetMonitorInfoW(monitor, &mut monitor_info) }.as_bool() {
                let work_area = monitor_info.rcWork;
                let width = work_area.right - work_area.left;
                let height = work_area.bottom - work_area.top;

                // Update the window size to match the new monitor work area
                // This will trigger WM_SIZE which will handle the size change
                unsafe {
                    SetWindowPos(
                        handle,
                        None,
                        work_area.left,
                        work_area.top,
                        width,
                        height,
                        SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                    )
                    .context("unable to set maximized window position after dpi has changed")
                    .log_err();
                }

                // SetWindowPos may not send WM_SIZE for maximized windows in some cases,
                // so we manually update the size to ensure proper rendering
                let device_size = size(DevicePixels(width), DevicePixels(height));
                self.handle_size_change(device_size, new_scale_factor, true);
            }
        } else {
            // For non-maximized windows, use the suggested RECT from the system
            let rect = unsafe { &*(lparam.0 as *const RECT) };
            let width = rect.right - rect.left;
            let height = rect.bottom - rect.top;
            // this will emit `WM_SIZE` and `WM_MOVE` right here
            // even before this function returns
            // the new size is handled in `WM_SIZE`
            unsafe {
                SetWindowPos(
                    handle,
                    None,
                    rect.left,
                    rect.top,
                    width,
                    height,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                )
                .context("unable to set window position after dpi has changed")
                .log_err();
            }
        }

        Some(0)
    }

    fn handle_display_change_msg(self: &Rc<Self>, handle: HWND) -> Option<isize> {
        let new_monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONULL) };
        if new_monitor.is_invalid() {
            log::error!("No monitor detected!");
            return None;
        }
        let new_display = WindowsDisplay::new(WindowsDisplay::display_id_for_monitor(new_monitor))?;
        self.set_display(new_display);
        Some(0)
    }

    // Windows can deliver `WM_DISPLAYCHANGE` and `WM_MOVE` while GPUI is
    // updating a window (e.g. a clipboard read during a draw pumps sent
    // messages), so report the change after that update completes.
    fn set_display(self: &Rc<Self>, display: WindowsDisplay) {
        self.state.display.set(display);
        let this = self.clone();
        self.executor
            .spawn(async move {
                if let Some(mut callback) = this.state.callbacks.display_changed.take() {
                    callback();
                    this.state.callbacks.display_changed.set(Some(callback));
                }
            })
            .detach();
    }

    fn handle_hit_test_msg(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        if self.state.is_fullscreen() {
            return None;
        }

        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        if !unsafe { ScreenToClient(handle, &mut cursor_point) }.as_bool() {
            return None;
        }
        let position = logical_point(
            cursor_point.x as f32,
            cursor_point.y as f32,
            self.state.scale_factor.get(),
        );
        let callback = self.state.callbacks.hit_test_window_control.take();
        let drag_area = if let Some(mut callback) = callback {
            let area = callback(Some(position));
            self.state
                .callbacks
                .hit_test_window_control
                .set(Some(callback));
            area.and_then(|area| match area {
                WindowControlArea::Drag if self.is_movable => Some(HTCAPTION as _),
                WindowControlArea::Drag => None,
                WindowControlArea::Close => Some(HTCLOSE as _),
                WindowControlArea::Max if self.is_resizable && self.state.maximizable.get() => {
                    Some(HTMAXBUTTON as _)
                }
                WindowControlArea::Max if self.is_movable => Some(HTCAPTION as _),
                WindowControlArea::Max => Some(HTNOWHERE as _),
                WindowControlArea::Min if self.is_minimizable => Some(HTMINBUTTON as _),
                WindowControlArea::Min if self.is_movable => Some(HTCAPTION as _),
                WindowControlArea::Min => Some(HTNOWHERE as _),
                // Ordinary client content that happens to be nested inside a
                // `Drag` ancestor. Answering `HTCLIENT` (rather than `None`,
                // which would fall through to the resize-border test and then
                // to `DefWindowProcW`) is what makes the area behave like the
                // rest of the content: the mouse goes to the client area, not
                // to the non-client caption.
                WindowControlArea::NoDrag => Some(HTCLIENT as _),
            })
        } else {
            None
        };

        if !self.hide_title_bar {
            // If the OS draws the title bar, we don't need to handle hit test messages.
            return drag_area;
        }

        let dpi = unsafe { GetDpiForWindow(handle) };
        // We do not use the OS title bar, so the default `DefWindowProcW` will only register a 1px edge for resizes
        // We need to calculate the frame thickness ourselves and do the hit test manually.
        let frame_y = get_frame_thicknessx(dpi);
        let frame_x = get_frame_thicknessy(dpi);

        if self.is_resizable
            && !self.state.is_maximized()
            && 0 <= cursor_point.y
            && cursor_point.y <= frame_y
        {
            // x-axis actually goes from -frame_x to 0
            return Some(if cursor_point.x <= 0 {
                HTTOPLEFT
            } else {
                let mut rect = Default::default();
                unsafe { GetWindowRect(handle, &mut rect) }.log_err();
                // right and bottom bounds of RECT are exclusive, thus `-1`
                let right = rect.right - rect.left - 1;
                // the bounds include the padding frames, so accommodate for both of them
                if right - 2 * frame_x <= cursor_point.x {
                    HTTOPRIGHT
                } else {
                    HTTOP
                }
            } as _);
        }

        drag_area
    }

    fn handle_nc_mouse_move_msg(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        self.start_tracking_mouse(handle, TME_LEAVE | TME_NONCLIENT);
        self.restore_cursor_after_hide();

        let mut func = self.state.callbacks.input.take()?;
        let scale_factor = self.state.scale_factor.get();

        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
        let input = PlatformInput::MouseMove(MouseMoveEvent {
            position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
            pressed_button: None,
            modifiers: current_modifiers(),
        });
        let handled = !func(input).propagate;
        self.state.callbacks.input.set(Some(func));

        if handled { Some(0) } else { None }
    }

    fn handle_nc_mouse_down_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if let Some(mut func) = self.state.callbacks.input.take() {
            let scale_factor = self.state.scale_factor.get();
            let mut cursor_point = POINT {
                x: lparam.signed_loword().into(),
                y: lparam.signed_hiword().into(),
            };
            unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
            let physical_point = point(DevicePixels(cursor_point.x), DevicePixels(cursor_point.y));
            let click_count = self.state.click_state.update(button, physical_point);

            let input = PlatformInput::MouseDown(MouseDownEvent {
                button,
                position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
                modifiers: current_modifiers(),
                click_count,
                first_mouse: false,
            });
            let handled = !func(input).propagate;
            self.state.callbacks.input.set(Some(func));

            if handled {
                return Some(0);
            }
        } else {
        };

        // Since these are handled in handle_nc_mouse_up_msg we must prevent the default window proc
        if button == MouseButton::Left {
            match wparam.0 as u32 {
                HTMINBUTTON => self.state.nc_button_pressed.set(Some(HTMINBUTTON)),
                HTMAXBUTTON => self.state.nc_button_pressed.set(Some(HTMAXBUTTON)),
                HTCLOSE => self.state.nc_button_pressed.set(Some(HTCLOSE)),
                _ => return None,
            };
            Some(0)
        } else {
            None
        }
    }

    fn handle_nc_mouse_up_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if let Some(mut func) = self.state.callbacks.input.take() {
            let scale_factor = self.state.scale_factor.get();

            let mut cursor_point = POINT {
                x: lparam.signed_loword().into(),
                y: lparam.signed_hiword().into(),
            };
            unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
            let input = PlatformInput::MouseUp(MouseUpEvent {
                button,
                position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
                modifiers: current_modifiers(),
                click_count: 1,
            });
            let handled = !func(input).propagate;
            self.state.callbacks.input.set(Some(func));

            if handled {
                return Some(0);
            }
        } else {
        }

        let last_pressed = self.state.nc_button_pressed.take();
        if button == MouseButton::Left
            && let Some(last_pressed) = last_pressed
        {
            let handled = match (wparam.0 as u32, last_pressed) {
                (HTMINBUTTON, HTMINBUTTON) if self.is_minimizable => {
                    unsafe { ShowWindowAsync(handle, SW_MINIMIZE).ok().log_err() };
                    true
                }
                (HTMINBUTTON, HTMINBUTTON) => true,
                (HTMAXBUTTON, HTMAXBUTTON) if self.is_resizable && self.state.maximizable.get() => {
                    if self.state.is_maximized() {
                        unsafe { ShowWindowAsync(handle, SW_NORMAL).ok().log_err() };
                    } else {
                        unsafe { ShowWindowAsync(handle, SW_MAXIMIZE).ok().log_err() };
                    }
                    true
                }
                (HTMAXBUTTON, HTMAXBUTTON) => true,
                (HTCLOSE, HTCLOSE) => {
                    unsafe {
                        PostMessageW(Some(handle), WM_CLOSE, WPARAM::default(), LPARAM::default())
                            .log_err()
                    };
                    true
                }
                _ => false,
            };
            if handled {
                return Some(0);
            }
        }

        None
    }

    fn handle_cursor_changed(&self, lparam: LPARAM) -> Option<isize> {
        let had_cursor = self.state.current_cursor.get().is_some();

        self.state.current_cursor.set(if lparam.0 == 0 {
            None
        } else {
            Some(HCURSOR(lparam.0 as _))
        });

        if had_cursor != self.state.current_cursor.get().is_some() {
            unsafe { SetCursor(self.state.current_cursor.get()) };
        }

        Some(0)
    }

    fn handle_set_cursor(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        if self.state.pointer_lock.is_locked() {
            unsafe { SetCursor(None) };
            return Some(1);
        }
        if unsafe { !IsWindowEnabled(handle).as_bool() }
            || matches!(
                lparam.loword() as u32,
                HTLEFT
                    | HTRIGHT
                    | HTTOP
                    | HTTOPLEFT
                    | HTTOPRIGHT
                    | HTBOTTOM
                    | HTBOTTOMLEFT
                    | HTBOTTOMRIGHT
            )
        {
            return None;
        }
        let cursor = if self.state.cursor_visible.load(Ordering::Relaxed) {
            self.state.current_cursor.get()
        } else {
            None
        };
        unsafe {
            SetCursor(cursor);
        };
        Some(0)
    }

    fn handle_system_settings_changed(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        // "ConvertibleSlateMode" and "SystemDockMode" among others.
        crate::touch::devices_changed();
        if wparam.0 != 0 {
            self.state.click_state.system_update(wparam.0);
            self.state.border_offset.update(handle).log_err();
            // system settings may emit a window message which wants to take the refcell self.state, so drop it

            self.system_settings().update(wparam.0);
        } else {
            self.handle_system_theme_changed(handle, lparam)?;
        };

        Some(0)
    }

    fn handle_system_theme_changed(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        // lParam is a pointer to a string that indicates the area containing the system parameter
        // that was changed.
        let parameter = PCWSTR::from_raw(lparam.0 as _);
        if unsafe { !parameter.is_null() && !parameter.is_empty() }
            && let Some(parameter_string) = unsafe { parameter.to_string() }.log_err()
        {
            log::info!("System settings changed: {}", parameter_string);
            if parameter_string.as_str() == "ImmersiveColorSet" {
                let new_appearance = system_appearance()
                    .context("unable to get system appearance when handling ImmersiveColorSet")
                    .log_err()?;

                if new_appearance != self.state.appearance.get() {
                    self.state.appearance.set(new_appearance);
                    let mut callback = self.state.callbacks.appearance_changed.take()?;

                    callback();
                    self.state.callbacks.appearance_changed.set(Some(callback));
                    configure_dwm_dark_mode(handle, new_appearance);
                }
            }
        }
        Some(0)
    }

    fn handle_input_language_changed(&self) -> Option<isize> {
        self.state.dead_keys.borrow_mut().clear();
        unsafe {
            PostMessageW(
                Some(self.platform_window_handle),
                WM_GPUI_KEYBOARD_LAYOUT_CHANGED,
                WPARAM(self.validation_number),
                LPARAM(0),
            )
            .log_err();
        }
        Some(0)
    }

    fn handle_window_visibility_changed(
        self: &Rc<Self>,
        handle: HWND,
        wparam: WPARAM,
    ) -> Option<isize> {
        self.report_visibility();
        if wparam.0 == 1 {
            self.draw_window(handle, false);
        }
        None
    }

    /// The vsync thread saw the window become presentable or stop being so.
    /// Cloaking, e.g. switching virtual desktops, sends the window no message
    /// of its own.
    fn handle_presentability_changed(self: &Rc<Self>, wparam: WPARAM) -> Option<isize> {
        if wparam.0 != self.validation_number {
            return None;
        }
        self.report_visibility();
        Some(0)
    }

    // The window procedure can run while GPUI is updating this window (e.g.
    // `ShowWindow` from an action handler), so deliver observers after that
    // update completes, as activation does. The state is read at delivery so
    // a burst of messages collapses to the final value.
    fn report_visibility(self: &Rc<Self>) {
        if self.state.last_visibility.get().is_none() {
            return;
        }
        let this = self.clone();
        self.executor
            .spawn(async move {
                let visibility = this.visibility();
                if this.state.last_visibility.get() == Some(visibility) {
                    return;
                }
                this.state.last_visibility.set(Some(visibility));
                if let Some(mut callback) = this.state.callbacks.visibility_change.take() {
                    callback(visibility);
                    this.state.callbacks.visibility_change.set(Some(callback));
                }
            })
            .detach();
    }

    fn handle_gpui_events(
        &self,
        handle: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if wparam.0 != self.validation_number {
            return None;
        }
        match message {
            WM_GPUI_CURSOR_STYLE_CHANGED => self.handle_cursor_changed(lparam),
            WM_GPUI_FORCE_UPDATE_WINDOW => self.draw_window(handle, true),
            WM_GPUI_GPU_DEVICE_LOST => self.handle_device_lost(lparam),
            WM_GPUI_GPU_DEVICE_REMOVED => self.handle_device_removed(),
            WM_GPUI_INPUT_PANE => self.handle_input_pane(),
            _ => unreachable!(),
        }
    }

    fn handle_input_pane(&self) -> Option<isize> {
        let height = self.state.logical_size.get().height.as_f32();
        let insets = self.touch_keyboard.insets(height);
        let callbacks = &self.touch_keyboard.insets_changed;
        if let Some(mut callback) = callbacks.take() {
            callback(insets);
            match callbacks.take() {
                Some(newer) => callbacks.set(Some(newer)),
                None => callbacks.set(Some(callback)),
            }
        }
        Some(0)
    }

    fn handle_device_removed(&self) -> Option<isize> {
        match self.state.renderer.try_borrow_mut() {
            Ok(mut renderer) => renderer.release_device(),
            // Asked again on the next attempt to make a device.
            Err(_) => log::warn!(
                "the window's renderer is busy; it lets go of the removed GPU device later"
            ),
        }
        Some(0)
    }

    fn handle_device_lost(&self, lparam: LPARAM) -> Option<isize> {
        if lparam.0 == 0 {
            return None;
        }
        let devices = lparam.0 as *const DirectXDevices;
        let devices = unsafe { &*devices };
        if let Err(err) = self
            .state
            .renderer
            .borrow_mut()
            .handle_device_lost(&devices)
        {
            panic!("Device lost: {err}");
        }
        // Make sure the first `draw_window` after recovery (whether it comes
        // from the forced WM_GPUI_FORCE_UPDATE_WINDOW or a stray WM_PAINT in
        // between) is treated as a forced render so it both clears
        // `skip_draws` and bypasses the view cache.
        self.state.force_render_pending.set(true);
        Some(0)
    }

    fn handle_dm_pointer_hit_test(&self, wparam: WPARAM) -> Option<isize> {
        self.state.direct_manipulation.on_pointer_hit_test(wparam);
        None
    }

    #[inline]
    fn draw_window(&self, handle: HWND, force_render: bool) -> Option<isize> {
        log::trace!(target: "gpui_windows::vsync", "{} paint-begin hwnd={:?}", crate::present_feedback::qpc_ns(crate::present_feedback::qpc()), handle);
        let Some(_guard) = self.state.draw_coordinator.try_begin_draw() else {
            log::debug!("deferring re-entrant draw of window {handle:?}");
            if force_render {
                self.state.force_render_pending.set(true);
            }
            // Validate the region so a nested message pump doesn't keep
            // re-dispatching WM_PAINT for the still-invalid region in a busy
            // loop until the in-progress draw unwinds. The vsync thread
            // re-invalidates every window on each vsync (see
            // `begin_vsync_thread`), so the deferred frame still gets drawn,
            // at most one vsync late.
            unsafe { ValidateRect(Some(handle), None).ok().log_err() };
            return Some(0);
        };
        let mut request_frame = self.state.callbacks.request_frame.take()?;

        self.state.direct_manipulation.update();

        let events = self.state.direct_manipulation.drain_events();
        if !events.is_empty() {
            if let Some(mut func) = self.state.callbacks.input.take() {
                for event in events {
                    func(event);
                }
                self.state.callbacks.input.set(Some(func));
            }
        }

        let force_render = force_render || self.state.force_render_pending.take();
        if force_render {
            // Re-enable drawing after a device loss recovery. The forced render
            // will rebuild the scene with fresh atlas textures.
            self.state.renderer.borrow_mut().mark_drawable();
        }
        let (signal_at, signal_source) = self.state.frame_signal.take().map_or(
            (None, FrameRequestSource::NativeCallback),
            |(at, source)| (Some(at), source),
        );
        request_frame(RequestFrameOptions {
            require_presentation: false,
            force_render,
            signal_at,
            signal_source,
        });

        self.state.callbacks.request_frame.set(Some(request_frame));
        let attached = self.update_ime_enabled(handle);
        self.touch_keyboard.flush(attached);
        log::trace!(target: "gpui_windows::vsync", "{} paint-end hwnd={:?}", crate::present_feedback::qpc_ns(crate::present_feedback::qpc()), handle);
        unsafe { ValidateRect(Some(handle), None).ok().log_err() };

        Some(0)
    }

    #[inline]
    fn parse_char_message(&self, wparam: WPARAM) -> Option<String> {
        let code_point = wparam.loword();

        // https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-3/#G2630
        match code_point {
            0xD800..=0xDBFF => {
                // High surrogate, wait for low surrogate
                self.state.pending_surrogate.set(Some(code_point));
                None
            }
            0xDC00..=0xDFFF => {
                if let Some(high_surrogate) = self.state.pending_surrogate.take() {
                    // Low surrogate, combine with pending high surrogate
                    String::from_utf16(&[high_surrogate, code_point]).ok()
                } else {
                    // Invalid low surrogate without a preceding high surrogate
                    log::warn!(
                        "Received low surrogate without a preceding high surrogate: {code_point:x}"
                    );
                    None
                }
            }
            _ => {
                self.state.pending_surrogate.set(None);
                char::from_u32(code_point as u32)
                    .filter(|c| !c.is_control())
                    .map(|c| c.to_string())
            }
        }
    }

    /// Clear the hidden flag and restore the cursor immediately
    fn restore_cursor_after_hide(&self) {
        if !self.state.cursor_visible.swap(true, Ordering::Relaxed) {
            unsafe {
                SetCursor(self.state.current_cursor.get());
            }
        }
    }

    fn start_tracking_mouse(&self, handle: HWND, flags: TRACKMOUSEEVENT_FLAGS) {
        if !self.state.hovered.get() {
            self.state.hovered.set(true);
            unsafe {
                TrackMouseEvent(&mut TRACKMOUSEEVENT {
                    cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: flags,
                    hwndTrack: handle,
                    dwHoverTime: HOVER_DEFAULT,
                })
                .log_err()
            };
            if let Some(mut callback) = self.state.callbacks.hovered_status_change.take() {
                callback(true);
                self.state
                    .callbacks
                    .hovered_status_change
                    .set(Some(callback));
            }
        }
    }

    fn with_input_handler<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&mut PlatformInputHandler) -> R,
    {
        let mut input_handler = self.state.input_handler.take()?;
        let result = f(&mut input_handler);
        self.state.input_handler.set(Some(input_handler));
        Some(result)
    }

    fn with_input_handler_and_scale_factor<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&mut PlatformInputHandler, f32) -> Option<R>,
    {
        let mut input_handler = self.state.input_handler.take()?;
        let scale_factor = self.state.scale_factor.get();

        let result = f(&mut input_handler, scale_factor);
        self.state.input_handler.set(Some(input_handler));
        result
    }
}

struct ImeContext {
    hwnd: HWND,
    himc: HIMC,
}

impl ImeContext {
    fn get(hwnd: HWND) -> Option<Self> {
        let himc = unsafe { ImmGetContext(hwnd) };
        if himc.is_invalid() {
            return None;
        }
        Some(Self { hwnd, himc })
    }
}

impl std::ops::Deref for ImeContext {
    type Target = HIMC;
    fn deref(&self) -> &HIMC {
        &self.himc
    }
}

impl Drop for ImeContext {
    fn drop(&mut self) {
        unsafe {
            ImmReleaseContext(self.hwnd, self.himc).ok().log_err();
        }
    }
}

fn handle_key_event<F>(
    wparam: WPARAM,
    lparam: LPARAM,
    state: &WindowsWindowState,
    f: F,
) -> Option<PlatformInput>
where
    F: FnOnce(Keystroke, gpui::NativeKey, bool) -> PlatformInput,
{
    let virtual_key = VIRTUAL_KEY(wparam.loword());
    let modifiers = current_modifiers();

    let scan = lparam.hiword() & 0xff;
    let code = gpui::NativeKeyCode::Windows(match virtual_key {
        VK_PAUSE => 0x45,
        VK_NUMLOCK => 0xe045,
        VK_SNAPSHOT => 0xe037,
        _ if lparam.hiword() & 0x100 != 0 => 0xe000 | scan,
        _ => scan,
    });
    let modifier = match virtual_key {
        VK_SHIFT | VK_LSHIFT | VK_RSHIFT => Some("Shift"),
        VK_CONTROL | VK_LCONTROL | VK_RCONTROL => Some("Control"),
        VK_MENU | VK_RMENU if lparam.hiword() & 0x100 != 0 && layout_has_alt_graph() => {
            Some("AltGraph")
        }
        VK_MENU | VK_LMENU | VK_RMENU => Some("Alt"),
        VK_LWIN | VK_RWIN => Some("Meta"),
        VK_CAPITAL => Some("CapsLock"),
        _ => None,
    };
    if let Some(key) = modifier {
        let capslock = current_capslock();
        let changed = if virtual_key == VK_CAPITAL {
            state.last_reported_capslock.replace(Some(capslock)) != Some(capslock)
        } else {
            state.last_reported_modifiers.replace(Some(modifiers)) != Some(modifiers)
        };
        if changed && let Some(mut callback) = state.callbacks.input.take() {
            callback(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                modifiers,
                capslock,
            }));
            state.callbacks.input.set(Some(callback));
        }
        return Some(gpui::NativeKey::modifier_event(
            code,
            key,
            modifiers,
            lparam.hiword() & 0x8000 == 0,
            lparam.hiword() & 0x4000 != 0,
        ));
    }
    if virtual_key == VK_PACKET {
        return None;
    }
    let (stroke, prefer, mut key) = parse_normal_key(virtual_key, scan, modifiers);
    let mut dead = state.dead_keys.borrow_mut();
    if lparam.hiword() & 0x8000 != 0 {
        if let Some(i) = dead.iter().position(|(c, _)| *c == code) {
            // A second ToUnicode on an armed dead key can return its spacing accent twice.
            if dead.swap_remove(i).1 == modifiers {
                key = Some("Dead".into());
            }
        }
    } else if key.as_deref() == Some("Dead") && !dead.contains(&(code, modifiers)) {
        dead.push((code, modifiers));
    }
    Some(f(
        stroke,
        gpui::NativeKey {
            code,
            key,
            modifiers,
        },
        prefer,
    ))
}

fn layout_has_alt_graph() -> bool {
    thread_local! { static CACHE: Cell<Option<(HKL, bool)>> = const { Cell::new(None) }; }
    let layout = unsafe { GetKeyboardLayout(0) };
    CACHE.with(|cache| {
        if let Some((id, present)) = cache.get()
            && id == layout
        {
            return present;
        }
        let mut state = [0; 256];
        state[VK_CONTROL.0 as usize] = 0x80;
        state[VK_MENU.0 as usize] = 0x80;
        let present = [0, 0x80].into_iter().any(|shift| {
            state[VK_SHIFT.0 as usize] = shift;
            (0x30..=0x5a).chain(0xba..=0xe2).any(|vk| {
                let mut out = [0u16; 8];
                let n = unsafe { ToUnicodeEx(vk, 0, &state, &mut out, 4, Some(layout)) };
                n < 0 || (n > 0 && out[0] >= 0x20 && out[0] != 0x7f)
            })
        });
        cache.set(Some((layout, present)));
        present
    })
}

fn parse_immutable(vkey: VIRTUAL_KEY) -> Option<String> {
    Some(
        match vkey {
            VK_SPACE => "space",
            VK_BACK => "backspace",
            VK_RETURN => "enter",
            VK_TAB => "tab",
            VK_UP => "up",
            VK_DOWN => "down",
            VK_RIGHT => "right",
            VK_LEFT => "left",
            VK_HOME => "home",
            VK_END => "end",
            VK_PRIOR => "pageup",
            VK_NEXT => "pagedown",
            VK_BROWSER_BACK => "back",
            VK_BROWSER_FORWARD => "forward",
            VK_ESCAPE => "escape",
            VK_INSERT => "insert",
            VK_DELETE => "delete",
            VK_NUMLOCK => "numlock",
            VK_SCROLL => "scrolllock",
            VK_PAUSE => "pause",
            VK_CLEAR => "clear",
            VK_SNAPSHOT => "printscreen",
            VK_APPS => "menu",
            VK_F1 => "f1",
            VK_F2 => "f2",
            VK_F3 => "f3",
            VK_F4 => "f4",
            VK_F5 => "f5",
            VK_F6 => "f6",
            VK_F7 => "f7",
            VK_F8 => "f8",
            VK_F9 => "f9",
            VK_F10 => "f10",
            VK_F11 => "f11",
            VK_F12 => "f12",
            VK_F13 => "f13",
            VK_F14 => "f14",
            VK_F15 => "f15",
            VK_F16 => "f16",
            VK_F17 => "f17",
            VK_F18 => "f18",
            VK_F19 => "f19",
            VK_F20 => "f20",
            VK_F21 => "f21",
            VK_F22 => "f22",
            VK_F23 => "f23",
            VK_F24 => "f24",
            _ => return None,
        }
        .to_string(),
    )
}

fn parse_normal_key(
    vkey: VIRTUAL_KEY,
    scan: u16,
    mut modifiers: Modifiers,
) -> (Keystroke, bool, Option<String>) {
    let (key_char, prefer_character_input, logical) = process_key(vkey, scan);

    let key = parse_immutable(vkey)
        .or_else(|| get_keystroke_key(vkey, scan as u32, &mut modifiers))
        .or_else(|| logical.clone())
        .unwrap_or_else(|| "Unidentified".into());

    (
        Keystroke {
            modifiers,
            key,
            key_char,
        },
        prefer_character_input,
        logical,
    )
}

fn process_key(vkey: VIRTUAL_KEY, scan_code: u16) -> (Option<String>, bool, Option<String>) {
    let mut keyboard_state = [0u8; 256];
    unsafe {
        if GetKeyboardState(&mut keyboard_state).is_err() {
            return (None, false, None);
        }
    }

    let mut buffer_c = [0u16; 8];
    let result_c = unsafe {
        ToUnicode(
            vkey.0 as u32,
            scan_code as u32,
            Some(&keyboard_state),
            &mut buffer_c,
            0x4,
        )
    };

    let c = &buffer_c[..result_c.unsigned_abs() as usize];
    let key_char = String::from_utf16(c)
        .ok()
        .filter(|s| !s.is_empty() && !s.chars().next().unwrap().is_control());

    if result_c < 0 {
        return (key_char, true, Some("Dead".into()));
    }

    // Workaround for some bug that makes the compiler think keyboard_state is still zeroed out
    let keyboard_state = std::hint::black_box(keyboard_state);
    let ctrl_down = (keyboard_state[VK_CONTROL.0 as usize] & 0x80) != 0;
    let alt_down = (keyboard_state[VK_MENU.0 as usize] & 0x80) != 0;
    let win_down = (keyboard_state[VK_LWIN.0 as usize] & 0x80) != 0
        || (keyboard_state[VK_RWIN.0 as usize] & 0x80) != 0;

    let has_modifiers = ctrl_down || alt_down || win_down;
    if !has_modifiers {
        return (key_char.clone(), false, key_char);
    }

    let mut state_no_modifiers = keyboard_state;
    state_no_modifiers[VK_CONTROL.0 as usize] = 0;
    state_no_modifiers[VK_LCONTROL.0 as usize] = 0;
    state_no_modifiers[VK_RCONTROL.0 as usize] = 0;
    state_no_modifiers[VK_MENU.0 as usize] = 0;
    state_no_modifiers[VK_LMENU.0 as usize] = 0;
    state_no_modifiers[VK_RMENU.0 as usize] = 0;
    state_no_modifiers[VK_LWIN.0 as usize] = 0;
    state_no_modifiers[VK_RWIN.0 as usize] = 0;

    let mut buffer_c_no_modifiers = [0u16; 8];
    let result_c_no_modifiers = unsafe {
        ToUnicode(
            vkey.0 as u32,
            scan_code as u32,
            Some(&state_no_modifiers),
            &mut buffer_c_no_modifiers,
            0x4,
        )
    };

    let c_no_modifiers = &buffer_c_no_modifiers[..result_c_no_modifiers.unsigned_abs() as usize];
    let prefer = key_char.is_some() && (result_c != result_c_no_modifiers || c != c_no_modifiers);
    let logical = key_char.clone().or_else(|| {
        String::from_utf16(c_no_modifiers)
            .ok()
            .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
    });
    (key_char, prefer, logical)
}

fn parse_ime_composition_string(ctx: HIMC, comp_type: IME_COMPOSITION_STRING) -> Option<Vec<u16>> {
    unsafe {
        let string_len = ImmGetCompositionStringW(ctx, comp_type, None, 0);
        if string_len >= 0 {
            let mut buffer = vec![0u8; string_len as usize + 2];
            ImmGetCompositionStringW(
                ctx,
                comp_type,
                Some(buffer.as_mut_ptr() as _),
                string_len as _,
            );
            let wstring = std::slice::from_raw_parts::<u16>(
                buffer.as_mut_ptr().cast::<u16>(),
                string_len as usize / 2,
            );
            Some(wstring.to_vec())
        } else {
            None
        }
    }
}

#[inline]
fn retrieve_composition_cursor_position(ctx: HIMC) -> usize {
    unsafe { ImmGetCompositionStringW(ctx, GCS_CURSORPOS, None, 0) as usize }
}

fn should_use_ime_cursor_position(ctx: HIMC, cursor_pos: usize) -> bool {
    let attrs_size = unsafe { ImmGetCompositionStringW(ctx, GCS_COMPATTR, None, 0) } as usize;
    if attrs_size == 0 {
        return false;
    }

    let mut attrs = vec![0u8; attrs_size];
    let result = unsafe {
        ImmGetCompositionStringW(
            ctx,
            GCS_COMPATTR,
            Some(attrs.as_mut_ptr() as *mut _),
            attrs_size as u32,
        )
    };
    if result <= 0 {
        return false;
    }

    // Keep the cursor adjacent to the inserted text by only using the suggested position
    // if it's adjacent to unconverted text.
    let at_cursor_is_input = cursor_pos < attrs.len() && attrs[cursor_pos] == (ATTR_INPUT as u8);
    let before_cursor_is_input = cursor_pos > 0
        && (cursor_pos - 1) < attrs.len()
        && attrs[cursor_pos - 1] == (ATTR_INPUT as u8);

    at_cursor_is_input || before_cursor_is_input
}

#[inline]
fn is_virtual_key_pressed(vkey: VIRTUAL_KEY) -> bool {
    unsafe { GetKeyState(vkey.0 as i32) < 0 }
}

#[inline]
pub(crate) fn current_modifiers() -> Modifiers {
    Modifiers {
        control: is_virtual_key_pressed(VK_CONTROL),
        alt: is_virtual_key_pressed(VK_MENU),
        shift: is_virtual_key_pressed(VK_SHIFT),
        platform: is_virtual_key_pressed(VK_LWIN) || is_virtual_key_pressed(VK_RWIN),
        function: false,
    }
}

fn pressed_button_from_keys() -> Option<MouseButton> {
    [
        (VK_LBUTTON, MouseButton::Left),
        (VK_RBUTTON, MouseButton::Right),
        (VK_MBUTTON, MouseButton::Middle),
        (
            VK_XBUTTON1,
            MouseButton::Navigate(NavigationDirection::Back),
        ),
        (
            VK_XBUTTON2,
            MouseButton::Navigate(NavigationDirection::Forward),
        ),
    ]
    .into_iter()
    .find_map(|(key, button)| is_virtual_key_pressed(key).then_some(button))
}

#[inline]
pub(crate) fn current_capslock() -> Capslock {
    let on = unsafe { GetKeyState(VK_CAPITAL.0 as i32) & 1 } > 0;
    Capslock { on }
}

// there is some additional non-visible space when talking about window
// borders on Windows:
// - SM_CXSIZEFRAME: The resize handle.
// - SM_CXPADDEDBORDER: Additional border space that isn't part of the resize handle.
fn get_frame_thicknessx(dpi: u32) -> i32 {
    let resize_frame_thickness = unsafe { GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) };
    let padding_thickness = unsafe { GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi) };
    resize_frame_thickness + padding_thickness
}

fn get_frame_thicknessy(dpi: u32) -> i32 {
    let resize_frame_thickness = unsafe { GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi) };
    let padding_thickness = unsafe { GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi) };
    resize_frame_thickness + padding_thickness
}

fn notify_frame_changed(handle: HWND) {
    unsafe {
        SetWindowPos(
            handle,
            None,
            0,
            0,
            0,
            0,
            SWP_FRAMECHANGED
                | SWP_NOACTIVATE
                | SWP_NOCOPYBITS
                | SWP_NOMOVE
                | SWP_NOOWNERZORDER
                | SWP_NOREPOSITION
                | SWP_NOSENDCHANGING
                | SWP_NOSIZE
                | SWP_NOZORDER,
        )
        .log_err();
    }
}

fn fit_sizing_rect(
    rect: &mut RECT,
    edge: u32,
    non_client: Size<i32>,
    scale: f32,
    constraints: WindowSizeConstraints,
) {
    let w = (rect.right - rect.left - non_client.width) as f32;
    let h = (rect.bottom - rect.top - non_client.height) as f32;
    let horizontal = match edge {
        WMSZ_LEFT | WMSZ_RIGHT => true,
        WMSZ_TOP | WMSZ_BOTTOM => false,
        // A corner follows the axis whose aspect fit covers the proposed client area.
        _ => constraints.aspect.is_some_and(|aspect| w >= h * aspect),
    };
    let sz = constraints.fit(size(px(w / scale), px(h / scale)), horizontal);
    let w = ((sz.width.as_f32() * scale).round() as i32).saturating_add(non_client.width);
    let h = ((sz.height.as_f32() * scale).round() as i32).saturating_add(non_client.height);
    if matches!(edge, WMSZ_LEFT | WMSZ_TOPLEFT | WMSZ_BOTTOMLEFT) {
        rect.left = rect.right.saturating_sub(w);
    } else {
        rect.right = rect.left.saturating_add(w);
    }
    if matches!(edge, WMSZ_TOP | WMSZ_TOPLEFT | WMSZ_TOPRIGHT) {
        rect.top = rect.bottom.saturating_sub(h);
    } else {
        rect.bottom = rect.top.saturating_add(h);
    }
}

#[cfg(test)]
mod sizing_tests {
    use super::fit_sizing_rect;
    use gpui::{WindowSizeConstraints, px, size};
    use windows::Win32::{
        Foundation::RECT,
        UI::WindowsAndMessaging::{
            WMSZ_BOTTOM, WMSZ_BOTTOMLEFT, WMSZ_BOTTOMRIGHT, WMSZ_LEFT, WMSZ_RIGHT, WMSZ_TOP,
            WMSZ_TOPLEFT, WMSZ_TOPRIGHT,
        },
    };

    fn proposal(edge: u32, w: i32, h: i32) -> RECT {
        let leftward = matches!(edge, WMSZ_LEFT | WMSZ_TOPLEFT | WMSZ_BOTTOMLEFT);
        let upward = matches!(edge, WMSZ_TOP | WMSZ_TOPLEFT | WMSZ_TOPRIGHT);
        let left = if leftward { 3000 - w } else { 300 };
        let top = if upward { 1800 - h } else { 200 };
        RECT {
            left,
            top,
            right: left + w,
            bottom: top + h,
        }
    }

    #[test]
    fn corner_drags_follow_the_proposed_rect_in_both_directions() {
        let border = size(16, 38);
        for edge in [
            WMSZ_TOPLEFT,
            WMSZ_TOPRIGHT,
            WMSZ_BOTTOMLEFT,
            WMSZ_BOTTOMRIGHT,
        ] {
            for (aspect, start_w, start_h, dx, dy) in
                [(2.39, 2010, 841, 8, 5), (0.5, 400, 800, 5, 8)]
            {
                let constraints = WindowSizeConstraints {
                    aspect: Some(aspect),
                    ..Default::default()
                };
                for step in (0..=45).chain((0..45).rev()) {
                    let w = start_w + step * dx;
                    let h = start_h + step * dy;
                    let mut rect = proposal(edge, w + border.width, h + border.height);
                    fit_sizing_rect(&mut rect, edge, border, 1.5, constraints);
                    let fit_w = (w as f32).max(h as f32 * aspect);
                    let expected = proposal(
                        edge,
                        fit_w.round() as i32 + border.width,
                        (fit_w / aspect).round() as i32 + border.height,
                    );
                    assert_eq!(rect, expected, "edge={edge}, step={step}, aspect={aspect}");
                }
            }
        }
    }

    #[test]
    fn single_edges_keep_the_dragged_axis_and_limits_use_logical_pixels() {
        let border = size(16, 38);
        let constraints = WindowSizeConstraints {
            min: Some(size(px(100.), px(50.))),
            max: Some(size(px(400.), px(200.))),
            aspect: Some(2.),
        };
        for (edge, w, h, expected_w, expected_h) in [
            (WMSZ_LEFT, 300, 250, 300, 150),
            (WMSZ_RIGHT, 300, 250, 300, 150),
            (WMSZ_TOP, 500, 100, 200, 100),
            (WMSZ_BOTTOM, 500, 100, 200, 100),
            (WMSZ_BOTTOMRIGHT, 1000, 600, 600, 300),
            (WMSZ_TOPLEFT, 10, 20, 150, 75),
        ] {
            let mut rect = proposal(edge, w + border.width, h + border.height);
            fit_sizing_rect(&mut rect, edge, border, 1.5, constraints);
            assert_eq!(
                rect,
                proposal(edge, expected_w + border.width, expected_h + border.height)
            );
        }
    }
}
