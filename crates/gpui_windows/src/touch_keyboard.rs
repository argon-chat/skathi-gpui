//! The touch keyboard. Shown and hidden through the window's `InputPane` (`IInputPaneInterop::
//! GetForWindow`, `IInputPane2::TryShow`/`TryHide`), which leaves the decision to the system: it
//! shows nothing while a hardware keyboard is attached, by the user's touch keyboard setting. The
//! pane lives on a thread of its own, as in Chromium: a call can block on the input host. Nothing
//! is created until the window is touched or asks for the keyboard. Input scopes pick the layout.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gpui::TextInputMode;
use windows::{
    Foundation::TypedEventHandler,
    UI::ViewManagement::{InputPane, InputPaneVisibilityEventArgs},
    Win32::{
        Foundation::{HWND, LPARAM, WPARAM},
        System::{
            Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize},
            LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW},
            Threading::GetCurrentThreadId,
            WinRT::IInputPaneInterop,
        },
        UI::WindowsAndMessaging::*,
    },
    core::{HRESULT, PCSTR, w},
};

use crate::events::WM_GPUI_INPUT_PANE;

const IDLE: u8 = 0;
const SHOW: u8 = 1;
const HIDE: u8 = 2;
const WAKE: u32 = WM_APP + 1;

const IS_DEFAULT: i32 = 0;
const IS_URL: i32 = 1;
const IS_EMAIL_SMTPEMAILADDRESS: i32 = 5;
const IS_DIGITS: i32 = 28;
const IS_NUMBER: i32 = 29;
const IS_PASSWORD: i32 = 31;
const IS_TELEPHONE_FULLTELEPHONENUMBER: i32 = 32;
const IS_SEARCH: i32 = 50;

/// The input scope for a mode, as Chromium sets it for a window without a text store.
pub(crate) fn input_scope(mode: TextInputMode) -> i32 {
    match mode {
        TextInputMode::Text | TextInputMode::None => IS_DEFAULT,
        TextInputMode::Decimal => IS_NUMBER,
        TextInputMode::Numeric => IS_DIGITS,
        TextInputMode::Tel => IS_TELEPHONE_FULLTELEPHONENUMBER,
        TextInputMode::Search => IS_SEARCH,
        TextInputMode::Email => IS_EMAIL_SMTPEMAILADDRESS,
        TextInputMode::Url => IS_URL,
        TextInputMode::Password => IS_PASSWORD,
    }
}

/// How far up from the bottom of a window `height` tall a pane occluding `rect` (client DIPs, as
/// `OccludedRect` reports it) reaches. A floating pane occludes nothing: its height is 0.
pub(crate) fn bottom_inset(rect: Option<(f32, f32, f32, f32)>, height: f32) -> f32 {
    match rect {
        Some((_, y, _, h)) if h > 0.0 => (height - y).clamp(0.0, height.max(0.0)),
        _ => 0.0,
    }
}

type SetInputScopes = unsafe extern "system" fn(
    HWND,
    *const i32,
    u32,
    *const *const u16,
    u32,
    *const u16,
    *const u16,
) -> HRESULT;

/// `msctf.dll`'s `SetInputScopes`, absent on systems without the text services framework.
fn set_input_scopes() -> Option<SetInputScopes> {
    static PROC: OnceLock<Option<usize>> = OnceLock::new();
    let proc = PROC.get_or_init(|| {
        // SAFETY: a system DLL by name; the export is looked up, not called.
        unsafe {
            let module =
                LoadLibraryExW(w!("msctf.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            GetProcAddress(module, PCSTR(c"SetInputScopes".as_ptr().cast())).map(|f| f as usize)
        }
    });
    let proc = (*proc)?;
    // SAFETY: the documented signature of `SetInputScopes`.
    Some(unsafe { std::mem::transmute::<usize, SetInputScopes>(proc) })
}

struct Shared {
    want: AtomicU8,
    thread: AtomicU32,
    quit: AtomicBool,
    occluded: Mutex<Option<(f32, f32, f32, f32)>>,
}

pub(crate) struct TouchKeyboard {
    hwnd: HWND,
    validation: usize,
    shared: RefCell<Option<Arc<Shared>>>,
    pending: Cell<Option<bool>>,
    scope: Cell<i32>,
    pub(crate) insets_changed: Cell<Option<Box<dyn FnMut(gpui::WindowInsets)>>>,
}

impl TouchKeyboard {
    pub(crate) fn new(hwnd: HWND, validation: usize) -> Self {
        Self {
            hwnd,
            validation,
            shared: RefCell::new(None),
            pending: Cell::new(None),
            scope: Cell::new(IS_DEFAULT),
            insets_changed: Cell::new(None),
        }
    }

    /// Asks for the keyboard after the next frame, once that frame has set the focused field's scope.
    pub(crate) fn request(&self, show: bool) {
        self.pending.set(Some(show));
        // SAFETY: plain arguments; a frame follows the invalidation.
        let _ =
            unsafe { windows::Win32::Graphics::Gdi::InvalidateRect(Some(self.hwnd), None, false) };
    }

    /// Runs after a frame: the request it waited for goes to the pane. A hide asks nothing of a
    /// pane never made.
    pub(crate) fn flush(&self) {
        let Some(show) = self.pending.take() else {
            return;
        };
        if !show && self.shared.borrow().is_none() {
            return;
        }
        let shared = self.shared();
        shared
            .want
            .store(if show { SHOW } else { HIDE }, Ordering::Release);
        let thread = shared.thread.load(Ordering::SeqCst);
        if thread != 0 {
            // SAFETY: plain arguments; a thread gone already drops the message.
            let _ = unsafe { PostThreadMessageW(thread, WAKE, WPARAM(0), LPARAM(0)) };
        }
    }

    /// Makes the pane on the first touch, so a keyboard the user brings up is seen too.
    pub(crate) fn touched(&self) {
        self.shared();
    }

    fn shared(&self) -> Arc<Shared> {
        if let Some(shared) = self.shared.borrow().as_ref() {
            return shared.clone();
        }
        let shared = Arc::new(Shared {
            want: AtomicU8::new(IDLE),
            thread: AtomicU32::new(0),
            quit: AtomicBool::new(false),
            occluded: Mutex::new(None),
        });
        let hwnd = self.hwnd.0 as isize;
        let validation = self.validation;
        let worker = shared.clone();
        let spawned = std::thread::Builder::new()
            .name("touch-keyboard".into())
            .spawn(move || run(hwnd, validation, worker));
        if let Err(error) = spawned {
            log::warn!("the touch keyboard is unavailable: no thread for it ({error})");
        }
        *self.shared.borrow_mut() = Some(shared.clone());
        shared
    }

    pub(crate) fn set_mode(&self, mode: TextInputMode) {
        let scope = input_scope(mode);
        if self.scope.replace(scope) == scope {
            return;
        }
        let Some(set) = set_input_scopes() else {
            return;
        };
        // SAFETY: one scope, no phrase list, regular expression or grammar; on the window's thread.
        let _ = unsafe {
            set(
                self.hwnd,
                &scope,
                1,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
    }

    pub(crate) fn occluded(&self) -> Option<(f32, f32, f32, f32)> {
        let shared = self.shared.borrow();
        let occluded = *shared.as_ref()?.occluded.lock().ok()?;
        occluded
    }

    pub(crate) fn insets(&self, height: f32) -> gpui::WindowInsets {
        let mut insets = gpui::WindowInsets::default();
        insets.ime.bottom = gpui::px(bottom_inset(self.occluded(), height));
        insets
    }

    pub(crate) fn stop(&self) {
        let Some(shared) = self.shared.borrow_mut().take() else {
            return;
        };
        // Paired with the thread publishing its id: one of the two sees the other.
        shared.quit.store(true, Ordering::SeqCst);
        let thread = shared.thread.load(Ordering::SeqCst);
        if thread != 0 {
            // SAFETY: plain arguments.
            let _ = unsafe { PostThreadMessageW(thread, WM_QUIT, WPARAM(0), LPARAM(0)) };
        }
    }
}

fn run(hwnd: isize, validation: usize, shared: Arc<Shared>) {
    // SAFETY: this thread's own apartment, left below.
    if unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_err() {
        return;
    }
    let mut msg = MSG::default();
    // SAFETY: makes this thread's message queue before its id is published.
    let _ = unsafe { PeekMessageW(&mut msg, None, WM_USER, WM_USER, PM_NOREMOVE) };
    // SAFETY: plain query.
    shared
        .thread
        .store(unsafe { GetCurrentThreadId() }, Ordering::SeqCst);
    let quit = shared.quit.load(Ordering::SeqCst);
    if let Some((pane, tokens)) = (!quit).then(|| pane(hwnd, validation, &shared)).flatten() {
        settle(&pane, &shared);
        loop {
            // SAFETY: plain out-parameter.
            let got = unsafe { GetMessageW(&mut msg, None, 0, 0) };
            if got.0 <= 0 {
                break;
            }
            if msg.message == WAKE {
                settle(&pane, &shared);
                continue;
            }
            // SAFETY: a message this thread received.
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        let _ = pane.RemoveShowing(tokens.0);
        let _ = pane.RemoveHiding(tokens.1);
    }
    // SAFETY: pairs the initialization above; the pane is dropped.
    unsafe { CoUninitialize() };
}

/// The window's pane with its events heard, or `None` where Windows has no such pane for a
/// desktop window (before 10 1607, Server Core).
fn pane(hwnd: isize, validation: usize, shared: &Arc<Shared>) -> Option<(InputPane, (i64, i64))> {
    let interop = windows::core::factory::<InputPane, IInputPaneInterop>().ok()?;
    // SAFETY: a window handle; one destroyed since makes the call fail.
    let pane: InputPane = unsafe { interop.GetForWindow(HWND(hwnd as *mut _)) }.ok()?;
    let notify = move |rect: Option<(f32, f32, f32, f32)>, shared: &Shared| {
        if let Ok(mut occluded) = shared.occluded.lock() {
            *occluded = rect;
        }
        // SAFETY: plain arguments; a window gone drops the message.
        let _ = unsafe {
            PostMessageW(
                Some(HWND(hwnd as *mut _)),
                WM_GPUI_INPUT_PANE,
                WPARAM(validation),
                LPARAM(0),
            )
        };
    };
    let showing = {
        let shared = shared.clone();
        TypedEventHandler::<InputPane, InputPaneVisibilityEventArgs>::new(move |_, args| {
            let rect = args.ok()?.OccludedRect()?;
            notify(Some((rect.X, rect.Y, rect.Width, rect.Height)), &shared);
            Ok(())
        })
    };
    let hiding = {
        let shared = shared.clone();
        TypedEventHandler::<InputPane, InputPaneVisibilityEventArgs>::new(move |_, _| {
            notify(None, &shared);
            Ok(())
        })
    };
    let shown = pane.Showing(&showing).ok()?;
    let hidden = pane.Hiding(&hiding).ok()?;
    Some((pane, (shown, hidden)))
}

fn settle(pane: &InputPane, shared: &Shared) {
    match shared.want.swap(IDLE, Ordering::AcqRel) {
        SHOW => {
            let _ = pane.TryShow();
        }
        HIDE => {
            let _ = pane.TryHide();
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_docked_pane_insets_the_bottom_and_a_floating_one_nothing() {
        assert_eq!(
            bottom_inset(Some((0.0, 500.0, 1280.0, 300.0)), 800.0),
            300.0
        );
        assert_eq!(bottom_inset(Some((0.0, 500.0, 1280.0, 0.0)), 800.0), 0.0);
        assert_eq!(
            bottom_inset(Some((0.0, -40.0, 1280.0, 900.0)), 800.0),
            800.0,
            "a pane taller than the window covers it, no more"
        );
        assert_eq!(bottom_inset(Some((0.0, 900.0, 1280.0, 300.0)), 800.0), 0.0);
        assert_eq!(bottom_inset(None, 800.0), 0.0);
    }
}
