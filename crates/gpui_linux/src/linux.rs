mod dispatcher;
mod display_connection;
#[cfg(any(feature = "wayland", feature = "x11"))]
mod drag_source;
mod headless;
mod keyboard;
#[cfg(any(feature = "wayland", feature = "x11"))]
mod pinch;
mod platform;
#[cfg(any(feature = "wayland", feature = "x11"))]
mod power;
#[cfg_attr(not(feature = "notifications"), allow(dead_code))]
mod system_notifications;
#[cfg(any(feature = "wayland", feature = "x11"))]
mod text_system;
#[cfg(feature = "wayland")]
mod wayland;
#[cfg(feature = "x11")]
mod x11;

#[cfg(any(feature = "wayland", feature = "x11"))]
#[cfg_attr(not(feature = "xdg-portal"), allow(dead_code))]
mod xdg_desktop_portal;

/// Stands in for `accesskit_unix` without the `accessibility` feature: windows keep the same
/// calls, and nothing is exposed over AT-SPI.
#[cfg(all(
    not(feature = "accessibility"),
    any(feature = "wayland", feature = "x11")
))]
pub(crate) mod accesskit_unix {
    pub(crate) struct Adapter;

    impl Adapter {
        pub(crate) fn new(
            _activation_handler: impl accesskit::ActivationHandler,
            _action_handler: impl accesskit::ActionHandler,
            _deactivation_handler: impl accesskit::DeactivationHandler,
        ) -> Self {
            Self
        }

        pub(crate) fn update_if_active(&mut self, _update: impl FnOnce() -> accesskit::TreeUpdate) {
        }

        pub(crate) fn update_window_focus_state(&mut self, _is_focused: bool) {}

        #[cfg(feature = "x11")]
        pub(crate) fn set_root_window_bounds(
            &mut self,
            _outer: accesskit::Rect,
            _inner: accesskit::Rect,
        ) {
        }
    }
}

pub use dispatcher::*;
pub(crate) use display_connection::{Backend, DisplayConnection, select_backend};
pub(crate) use headless::*;
pub(crate) use keyboard::*;
pub(crate) use platform::*;
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) use text_system::*;
#[cfg(feature = "wayland")]
pub(crate) use wayland::*;
#[cfg(feature = "x11")]
pub(crate) use x11::*;

use std::rc::Rc;

use gpui::WindowingModes;

/// Returns the default platform implementation for the current OS.
///
/// A windowed platform connects to the display server the process environment names, or starts
/// headless when it names none, and can switch between those modes later. A headless platform
/// stays headless.
pub fn current_platform(headless: bool) -> Rc<dyn gpui::Platform> {
    if headless || std::env::var_os("ZED_HEADLESS").is_some() {
        linux_platform(WindowingModes::HEADLESS)
    } else {
        linux_platform(WindowingModes::all())
    }
}

/// Returns a platform that may switch among `allowed_modes`.
///
/// It starts windowed in the process's own environment, or headless if that names no allowed
/// display server. Set another initial mode with [`gpui::Application::with_windowing`].
pub fn linux_platform(allowed_modes: WindowingModes) -> Rc<dyn gpui::Platform> {
    Rc::new(LinuxPlatform::new(allowed_modes))
}

/// How many touch contacts the display server's seat can report: 0 without a touch screen, and
/// always 0 on X11, whose touch input is not delivered.
pub fn max_touch_points() -> u32 {
    #[cfg(feature = "wayland")]
    return wayland::touch::max_touch_points();
    #[cfg(not(feature = "wayland"))]
    0
}

/// Whether the display server's seat has a mouse: on Wayland its pointer capability, else true.
pub fn mouse_present() -> bool {
    #[cfg(feature = "wayland")]
    return wayland::touch::mouse_present();
    #[cfg(not(feature = "wayland"))]
    true
}
