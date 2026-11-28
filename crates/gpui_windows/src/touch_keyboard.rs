//! The touch keyboard. Shown and hidden through the window's `InputPane` (`IInputPaneInterop::
//! GetForWindow`, `IInputPane2::TryShow`/`TryHide`), which leaves the decision to the system: it
//! shows nothing while a hardware keyboard is attached, by the user's touch keyboard setting. The
//! pane lives on a thread of its own, as in Chromium: a call can block on the input host. Nothing
//! is created until the window is touched or asks for the keyboard. Input scopes pick the layout.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use gpui::{TextInputConfiguration, TextInputMode};
use windows::{
    Foundation::TypedEventHandler,
    UI::ViewManagement::{InputPane, InputPaneVisibilityEventArgs},
    Win32::{
        Foundation::{CloseHandle, HANDLE, HWND, LPARAM, WAIT_FAILED, WPARAM},
        System::{
            Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize},
            LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW},
            Threading::{CreateEventW, INFINITE, SetEvent},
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

const UNKNOWN: u8 = 0;
const SHOWN: u8 = 1;
const HIDDEN: u8 = 2;

/// Chromium's spacing between two show/hide calls, found with users on touch devices.
const SPACING: Duration = Duration::from_millis(300);

/// Windows 10 1803: Chromium's first build for the `InputPane` path.
const FIRST_BUILD: u32 = 17134;

const IS_DEFAULT: i32 = 0;
const IS_URL: i32 = 1;
const IS_EMAIL_SMTPEMAILADDRESS: i32 = 5;
const IS_DIGITS: i32 = 28;
const IS_NUMBER: i32 = 29;
const IS_TELEPHONE_FULLTELEPHONENUMBER: i32 = 32;
const IS_SEARCH: i32 = 50;
const IS_PRIVATE: i32 = 61;

fn scope_of(mode: TextInputMode) -> i32 {
    match mode {
        TextInputMode::Text | TextInputMode::None => IS_DEFAULT,
        TextInputMode::Decimal => IS_NUMBER,
        TextInputMode::Numeric => IS_DIGITS,
        TextInputMode::Tel => IS_TELEPHONE_FULLTELEPHONENUMBER,
        TextInputMode::Search => IS_SEARCH,
        TextInputMode::Email => IS_EMAIL_SMTPEMAILADDRESS,
        TextInputMode::Url => IS_URL,
        TextInputMode::Password => IS_PRIVATE,
    }
}

/// The input scopes for a field, as Chromium's `GetInputScopes`: the type's, then the mode's.
pub(crate) fn input_scopes(config: &TextInputConfiguration) -> Vec<i32> {
    let mut scopes = Vec::with_capacity(2);
    for scope in [scope_of(config.input_type), scope_of(config.input_mode)] {
        if scope != IS_DEFAULT && !scopes.contains(&scope) {
            scopes.push(scope);
        }
    }
    if scopes.is_empty() {
        scopes.push(IS_DEFAULT);
    }
    scopes
}

/// How far up from the bottom of a window `height` tall a pane reaches. `OccludedRect`'s height
/// is already its overlap with the window; a floating pane occludes nothing.
pub(crate) fn bottom_inset(occluded: f32, height: f32) -> f32 {
    if occluded > 0.0 {
        occluded.min(height.max(0.0))
    } else {
        0.0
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

/// The last show or hide asked for, run at most once per [`SPACING`], as Chromium's debounce
/// timer does. A hide waits a full spacing, so a focus change that lands on a field again keeps
/// the keyboard up instead of closing and reopening it.
#[derive(Default)]
struct Debounce {
    last_run: Option<Instant>,
    pending: Option<(u8, Instant)>,
}

impl Debounce {
    fn request(&mut self, want: u8, now: Instant) {
        let earliest = self.last_run.map_or(now, |run| (run + SPACING).max(now));
        let due = if want == HIDE {
            earliest.max(now + SPACING)
        } else {
            earliest
        };
        self.pending = Some((want, due));
    }

    fn take_due(&mut self, now: Instant) -> Option<u8> {
        let (want, due) = self.pending?;
        if due > now {
            return None;
        }
        self.pending = None;
        self.last_run = Some(now);
        Some(want)
    }

    fn timeout_ms(&self, now: Instant) -> u32 {
        match self.pending {
            Some((_, due)) => due
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, u32::MAX as u128 - 1) as u32,
            None => INFINITE,
        }
    }
}

struct Shared {
    want: AtomicU8,
    quit: AtomicBool,
    visible: AtomicU8,
    occluded: Mutex<f32>,
    wake: isize,
}

impl Shared {
    fn wake(&self) {
        // SAFETY: the event lives as long as `self`.
        let _ = unsafe { SetEvent(HANDLE(self.wake as *mut _)) };
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: made in `TouchKeyboard::shared`; the last owner closes it.
        let _ = unsafe { CloseHandle(HANDLE(self.wake as *mut _)) };
    }
}

pub(crate) struct TouchKeyboard {
    hwnd: HWND,
    validation: usize,
    shared: RefCell<Option<Arc<Shared>>>,
    pending: Cell<Option<bool>>,
    scopes: RefCell<Vec<i32>>,
    scopes_dirty: Cell<bool>,
    pub(crate) insets_changed: Cell<Option<Box<dyn FnMut(gpui::WindowInsets)>>>,
}

impl TouchKeyboard {
    pub(crate) fn new(hwnd: HWND, validation: usize) -> Self {
        Self {
            hwnd,
            validation,
            shared: RefCell::new(None),
            pending: Cell::new(None),
            scopes: RefCell::new(vec![IS_DEFAULT]),
            scopes_dirty: Cell::new(false),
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

    /// Runs after a frame, once the window's input context matches the focused field: the scopes
    /// go to the window (again when the context was just re-attached), then the request to the
    /// pane. A hide asks nothing of a pane never made.
    pub(crate) fn flush(&self, context_attached: bool) {
        if self.scopes_dirty.take() || context_attached {
            self.apply_scopes();
        }
        let Some(show) = self.pending.take() else {
            return;
        };
        if !show && self.shared.borrow().is_none() {
            return;
        }
        let Some(shared) = self.shared() else {
            return;
        };
        shared
            .want
            .store(if show { SHOW } else { HIDE }, Ordering::Release);
        shared.wake();
    }

    /// Makes the pane on the first touch, so a keyboard the user brings up is seen too.
    pub(crate) fn touched(&self) {
        self.shared();
    }

    fn shared(&self) -> Option<Arc<Shared>> {
        if let Some(shared) = self.shared.borrow().as_ref() {
            return Some(shared.clone());
        }
        if !crate::window::windows_build().is_some_and(|build| build >= FIRST_BUILD) {
            return None;
        }
        // SAFETY: an unnamed auto-reset event, owned by `Shared`.
        let wake = unsafe { CreateEventW(None, false, false, None) }.ok()?;
        let shared = Arc::new(Shared {
            want: AtomicU8::new(IDLE),
            quit: AtomicBool::new(false),
            visible: AtomicU8::new(UNKNOWN),
            occluded: Mutex::new(0.0),
            wake: wake.0 as isize,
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
        Some(shared)
    }

    pub(crate) fn set_configuration(&self, config: &TextInputConfiguration) {
        let scopes = input_scopes(config);
        if *self.scopes.borrow() != scopes {
            *self.scopes.borrow_mut() = scopes;
            self.scopes_dirty.set(true);
        }
    }

    fn apply_scopes(&self) {
        let Some(set) = set_input_scopes() else {
            return;
        };
        let scopes = self.scopes.borrow();
        // SAFETY: the scopes outlive the call; no phrase list, regular expression or grammar; on
        // the window's thread.
        let _ = unsafe {
            set(
                self.hwnd,
                scopes.as_ptr(),
                scopes.len() as u32,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
    }

    pub(crate) fn insets(&self, height: f32) -> gpui::WindowInsets {
        let occluded = self
            .shared
            .borrow()
            .as_ref()
            .and_then(|shared| shared.occluded.lock().ok().map(|occluded| *occluded))
            .unwrap_or(0.0);
        let mut insets = gpui::WindowInsets::default();
        insets.ime.bottom = gpui::px(bottom_inset(occluded, height));
        insets
    }

    /// Lets the pane's thread end on its own. It is not joined: a call into the input host can
    /// block, and the window must close regardless.
    pub(crate) fn stop(&self) {
        let Some(shared) = self.shared.borrow_mut().take() else {
            return;
        };
        shared.quit.store(true, Ordering::SeqCst);
        shared.wake();
    }
}

fn run(hwnd: isize, validation: usize, shared: Arc<Shared>) {
    // SAFETY: this thread's own apartment, left below.
    if unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_err() {
        return;
    }
    let quit = shared.quit.load(Ordering::SeqCst);
    if let Some((pane, tokens)) = (!quit).then(|| pane(hwnd, validation, &shared)).flatten() {
        let wake = [HANDLE(shared.wake as *mut _)];
        let mut debounce = Debounce::default();
        let mut msg = MSG::default();
        'run: loop {
            let want = shared.want.swap(IDLE, Ordering::AcqRel);
            if want != IDLE {
                debounce.request(want, Instant::now());
            }
            if let Some(want) = debounce.take_due(Instant::now()) {
                settle(&pane, &shared, want);
            }
            if shared.quit.load(Ordering::SeqCst) {
                break;
            }
            // The request is read again after every wake, message or timeout, so a wake taken
            // by a COM wait inside `TryShow` cannot strand it.
            // SAFETY: the event outlives the wait; plain arguments.
            let woke = unsafe {
                MsgWaitForMultipleObjectsEx(
                    Some(&wake),
                    debounce.timeout_ms(Instant::now()),
                    QS_ALLINPUT,
                    MWMO_INPUTAVAILABLE,
                )
            };
            if woke == WAIT_FAILED {
                break;
            }
            // SAFETY: plain out-parameter; messages this thread received.
            while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
                if msg.message == WM_QUIT {
                    break 'run;
                }
                unsafe {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
        let _ = pane.RemoveShowing(tokens.0);
        let _ = pane.RemoveHiding(tokens.1);
    }
    // SAFETY: pairs the initialization above; the pane is dropped.
    unsafe { CoUninitialize() };
}

/// The window's pane with its events heard, or `None` where Windows has no such pane for a
/// desktop window (Server Core).
fn pane(hwnd: isize, validation: usize, shared: &Arc<Shared>) -> Option<(InputPane, (i64, i64))> {
    let interop = windows::core::factory::<InputPane, IInputPaneInterop>().ok()?;
    // SAFETY: a window handle; one destroyed since makes the call fail.
    let pane: InputPane = unsafe { interop.GetForWindow(HWND(hwnd as *mut _)) }.ok()?;
    let notify = move |occluded: Option<f32>, shared: &Shared| {
        shared.visible.store(
            if occluded.is_some() { SHOWN } else { HIDDEN },
            Ordering::Release,
        );
        if let Ok(mut height) = shared.occluded.lock() {
            *height = occluded.unwrap_or(0.0);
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
            notify(Some(rect.Height), &shared);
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

/// Acts unless the pane's own events say it is already where the request wants it.
fn settle(pane: &InputPane, shared: &Shared, want: u8) {
    let visible = shared.visible.load(Ordering::Acquire);
    match want {
        SHOW if visible != SHOWN => {
            let _ = pane.TryShow();
        }
        HIDE if visible != HIDDEN => {
            let _ = pane.TryHide();
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_docked_pane_insets_its_height_and_a_floating_one_nothing() {
        assert_eq!(bottom_inset(300.0, 800.0), 300.0);
        assert_eq!(bottom_inset(0.0, 800.0), 0.0);
        assert_eq!(bottom_inset(900.0, 800.0), 800.0);
    }

    #[test]
    fn a_hide_followed_by_a_show_within_the_spacing_never_hides() {
        let start = Instant::now();
        let mut debounce = Debounce::default();
        debounce.request(SHOW, start);
        assert_eq!(debounce.take_due(start), Some(SHOW));

        let later = start + Duration::from_secs(2);
        debounce.request(HIDE, later);
        assert_eq!(debounce.take_due(later), None);
        debounce.request(SHOW, later + Duration::from_millis(50));
        assert_eq!(
            debounce.take_due(later + Duration::from_millis(50)),
            Some(SHOW)
        );
        assert_eq!(debounce.take_due(later + SPACING * 2), None);
    }

    #[test]
    fn calls_are_spaced_and_the_last_request_wins() {
        let start = Instant::now();
        let mut debounce = Debounce::default();
        debounce.request(SHOW, start);
        assert_eq!(debounce.take_due(start), Some(SHOW));
        debounce.request(HIDE, start + Duration::from_millis(10));
        debounce.request(SHOW, start + Duration::from_millis(20));
        assert_eq!(debounce.take_due(start + Duration::from_millis(20)), None);
        assert!(debounce.timeout_ms(start + Duration::from_millis(20)) <= 280);
        assert_eq!(debounce.take_due(start + SPACING), Some(SHOW));

        debounce.request(HIDE, start + SPACING);
        assert_eq!(debounce.take_due(start + SPACING * 2), Some(HIDE));
    }

    #[test]
    fn a_password_field_is_private_and_keeps_its_mode() {
        let scopes = |input_type, input_mode| {
            input_scopes(&TextInputConfiguration {
                input_type,
                input_mode,
                ..Default::default()
            })
        };
        assert_eq!(
            scopes(TextInputMode::Password, TextInputMode::Numeric),
            [IS_PRIVATE, IS_DIGITS]
        );
        assert_eq!(
            scopes(TextInputMode::Email, TextInputMode::Email),
            [IS_EMAIL_SMTPEMAILADDRESS]
        );
        assert_eq!(
            scopes(TextInputMode::Text, TextInputMode::Text),
            [IS_DEFAULT]
        );
    }
}
