use std::cell::Cell;

use gpui::{
    DispatchEventResult, MouseButton, MouseUpEvent, NavigationDirection, Pixels, PlatformInput,
    Point, Size, point, px,
};
use windows::Win32::{
    System::SystemServices::*,
    UI::{
        Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON, VK_RBUTTON},
        WindowsAndMessaging::{
            GetSystemMetrics, HTCLIENT, MA_ACTIVATE, MA_NOACTIVATE, SM_SWAPBUTTON, WM_LBUTTONDOWN,
        },
    },
};

pub(super) fn primary_button_down() -> bool {
    // GetAsyncKeyState reports physical buttons even when Windows swaps their roles.
    let key = if unsafe { GetSystemMetrics(SM_SWAPBUTTON) } == 0 {
        VK_LBUTTON
    } else {
        VK_RBUTTON
    };
    unsafe { GetAsyncKeyState(key.0 as i32) < 0 }
}

const BUTTONS: [MouseButton; 5] = [
    MouseButton::Left,
    MouseButton::Right,
    MouseButton::Middle,
    MouseButton::Navigate(NavigationDirection::Back),
    MouseButton::Navigate(NavigationDirection::Forward),
];

pub(super) fn pressed_buttons(flags: MODIFIERKEYS_FLAGS) -> impl Iterator<Item = MouseButton> {
    BUTTONS
        .into_iter()
        .filter(move |&button| flags.contains(button_flag(button)))
}

pub(super) fn button_flag(button: MouseButton) -> MODIFIERKEYS_FLAGS {
    match button {
        MouseButton::Left => MK_LBUTTON,
        MouseButton::Right => MK_RBUTTON,
        MouseButton::Middle => MK_MBUTTON,
        MouseButton::Navigate(NavigationDirection::Back) => MK_XBUTTON1,
        MouseButton::Navigate(NavigationDirection::Forward) => MK_XBUTTON2,
    }
}

type InputCallback = Box<dyn FnMut(PlatformInput) -> DispatchEventResult>;

#[derive(Default)]
pub(super) struct WindowInput {
    callback: Cell<Option<InputCallback>>,
    cancelled: Cell<MODIFIERKEYS_FLAGS>,
}

impl WindowInput {
    pub(super) fn take(&self) -> Option<InputCallback> {
        self.callback.take()
    }

    pub(super) fn set(&self, mut callback: Option<InputCallback>) {
        if let Some(input) = &mut callback {
            // A cancellation handler can itself cause another capture change.
            while self.cancelled.get().0 != 0 {
                for button in pressed_buttons(self.cancelled.take()) {
                    input(PlatformInput::MouseUp(MouseUpEvent {
                        button,
                        position: point(px(-1_000_000.), px(-1_000_000.)),
                        modifiers: crate::events::current_modifiers(),
                        click_count: 0,
                    }));
                }
            }
        }
        self.callback.set(callback);
    }

    pub(super) fn cancel_buttons(&self, buttons: MODIFIERKEYS_FLAGS) {
        if buttons.0 != 0 {
            self.cancelled.set(self.cancelled.get() | buttons);
            if let Some(input) = self.take() {
                self.set(Some(input));
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
enum Activation {
    #[default]
    Idle,
    AwaitingPress,
    Pressed {
        origin: Point<Pixels>,
        threshold: Size<Pixels>,
    },
    Dragging,
}

#[derive(Default)]
pub(super) struct MousePressState {
    down: Cell<MODIFIERKEYS_FLAGS>,
    activation: Cell<Activation>,
}

impl MousePressState {
    pub(super) fn mouse_activate(&self, popup: bool, hit: u32, message: u32) -> u32 {
        self.clear_activation();
        if popup {
            return MA_NOACTIVATE;
        }
        if hit == HTCLIENT && message == WM_LBUTTONDOWN {
            self.activation.set(Activation::AwaitingPress);
            return MA_NOACTIVATE;
        }
        MA_ACTIVATE
    }

    pub(super) fn press(&self, button: MouseButton, position: Point<Pixels>) -> bool {
        self.down.set(self.down.get() | button_flag(button));
        if button == MouseButton::Left
            && matches!(self.activation.take(), Activation::AwaitingPress)
        {
            self.activation.set(Activation::Pressed {
                origin: position,
                threshold: crate::platform::drag_threshold(),
            });
            return true;
        }
        false
    }

    pub(super) fn moved(&self, position: Point<Pixels>) {
        if let Activation::Pressed { origin, threshold } = self.activation.get()
            && (position - origin).exceeds_drag_threshold(threshold)
        {
            self.activation.set(Activation::Dragging);
        }
    }

    pub(super) fn tracking_background_press(&self) -> bool {
        matches!(
            self.activation.get(),
            Activation::Pressed { .. } | Activation::Dragging
        )
    }

    pub(super) fn release(&self, button: MouseButton, position: Point<Pixels>) -> bool {
        self.down.set(self.down.get() & !button_flag(button));
        if button != MouseButton::Left {
            return false;
        }
        self.moved(position);
        matches!(self.activation.take(), Activation::Pressed { .. })
    }

    pub(super) fn any_down(&self) -> bool {
        self.down.get().0 != 0
    }

    pub(super) fn reconcile(&self, held: MODIFIERKEYS_FLAGS) -> MODIFIERKEYS_FLAGS {
        let missed = self.down.get() & !held;
        self.down.set(self.down.get() & held);
        if missed.contains(MK_LBUTTON) && self.tracking_background_press() {
            self.clear_activation();
        }
        missed
    }

    pub(super) fn capture_lost(&self) -> MODIFIERKEYS_FLAGS {
        self.clear_activation();
        self.down.take()
    }

    pub(super) fn clear_activation(&self) {
        self.activation.set(Activation::Idle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{point, px};
    use std::{cell::RefCell, rc::Rc};
    use windows::Win32::UI::WindowsAndMessaging::{HTCAPTION, WM_MBUTTONDOWN, WM_RBUTTONDOWN};

    #[test]
    fn inactive_client_click_activates_once_on_release() {
        let state = MousePressState::default();
        let at = Point::default();
        assert_eq!(
            state.mouse_activate(false, HTCLIENT, WM_LBUTTONDOWN),
            MA_NOACTIVATE
        );
        assert!(state.press(MouseButton::Left, at));
        assert!(state.release(MouseButton::Left, at));
        assert!(!state.press(MouseButton::Left, at));
        assert!(!state.release(MouseButton::Left, at));
    }

    #[test]
    fn drag_does_not_activate_even_after_returning_to_the_press() {
        let state = MousePressState::default();
        let at = Point::default();
        state.mouse_activate(false, HTCLIENT, WM_LBUTTONDOWN);
        state.press(MouseButton::Left, at);
        state.moved(at + point(crate::platform::drag_threshold().width + px(1.), px(0.)));
        assert!(state.tracking_background_press());
        state.moved(at);
        assert!(!state.release(MouseButton::Left, at));
        assert!(!state.tracking_background_press());
    }

    #[test]
    fn popup_and_immediate_activation_do_not_arm_release() {
        let state = MousePressState::default();
        let at = Point::default();
        for (popup, hit, message, response) in [
            (true, HTCLIENT, WM_LBUTTONDOWN, MA_NOACTIVATE),
            (false, HTCAPTION, WM_LBUTTONDOWN, MA_ACTIVATE),
            (false, HTCLIENT, WM_RBUTTONDOWN, MA_ACTIVATE),
            (false, HTCLIENT, WM_MBUTTONDOWN, MA_ACTIVATE),
        ] {
            assert_eq!(state.mouse_activate(popup, hit, message), response);
            assert!(!state.press(MouseButton::Left, at));
            assert!(!state.release(MouseButton::Left, at));
        }
    }

    #[test]
    fn restoring_input_delivers_capture_loss_and_reentrant_cancellations_once() {
        let input = Rc::new(WindowInput::default());
        let presses = Rc::new(MousePressState::default());
        let received = Rc::new(RefCell::new(Vec::new()));
        input.set(Some(Box::new({
            let input = Rc::downgrade(&input);
            let presses = presses.clone();
            let received = received.clone();
            move |event| {
                let PlatformInput::MouseUp(up) = event else {
                    panic!("expected release")
                };
                assert_eq!(up.click_count, 0);
                assert!(up.position.x < px(0.) && up.position.y < px(0.));
                received.borrow_mut().push(up.button);
                if up.button == MouseButton::Left {
                    presses.press(MouseButton::Middle, Point::default());
                    input
                        .upgrade()
                        .unwrap()
                        .cancel_buttons(presses.capture_lost());
                }
                DispatchEventResult::default()
            }
        })));
        presses.press(MouseButton::Left, Point::default());
        let borrowed = input.take().unwrap();
        input.cancel_buttons(presses.capture_lost());
        assert!(received.borrow().is_empty());
        input.set(Some(borrowed));
        assert_eq!(*received.borrow(), [MouseButton::Left, MouseButton::Middle]);

        presses.press(MouseButton::Right, Point::default());
        input.cancel_buttons(presses.capture_lost());
        input.set(input.take());
        assert_eq!(
            *received.borrow(),
            [MouseButton::Left, MouseButton::Middle, MouseButton::Right]
        );
    }

    #[test]
    fn capture_loss_cancels_each_held_button_once_and_disarms_activation() {
        let state = MousePressState::default();
        let at = Point::default();
        state.mouse_activate(false, HTCLIENT, WM_LBUTTONDOWN);
        for button in BUTTONS {
            state.press(button, at);
        }
        state.release(MouseButton::Middle, at);
        assert!(state.any_down());
        let cancelled: Vec<_> = pressed_buttons(state.capture_lost()).collect();
        assert!(!state.any_down());
        assert!(!state.release(MouseButton::Left, at));
        assert_eq!(
            cancelled,
            [
                MouseButton::Left,
                MouseButton::Right,
                MouseButton::Navigate(NavigationDirection::Back),
                MouseButton::Navigate(NavigationDirection::Forward),
            ]
        );
        assert_eq!(state.capture_lost().0, 0);
    }

    #[test]
    fn a_release_consumed_by_a_modal_loop_does_not_keep_the_next_click_captured() {
        let state = MousePressState::default();
        let at = Point::default();
        state.mouse_activate(false, HTCLIENT, WM_LBUTTONDOWN);
        state.press(MouseButton::Left, at);
        state.press(MouseButton::Middle, at);
        assert_eq!(state.reconcile(MK_LBUTTON | MK_MBUTTON).0, 0);
        assert_eq!(state.reconcile(MK_MBUTTON), MK_LBUTTON);
        state.press(MouseButton::Right, at);
        state.release(MouseButton::Middle, at);
        assert!(state.any_down());
        state.release(MouseButton::Right, at);
        assert!(!state.any_down());
        assert!(!state.release(MouseButton::Left, at));
    }
}
