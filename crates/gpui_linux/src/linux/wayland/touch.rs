//! Touch contacts on Wayland (`wl_touch`): a frame's events, applied together at its `frame`,
//! become gpui [`TouchEvent`]s for the surface each contact went down on.
//!
//! Surface-local coordinates are already the window's logical pixels (the compositor applies the
//! buffer or fractional scale), for positions and contact shapes alike. `wl_touch` reports no
//! pressure: force stays absent.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use super::*;
use gpui::{TouchEvent, TouchId};
use wayland_client::protocol::wl_touch;

/// Compositors reuse `wl_touch` ids; a [`TouchId`] is never reused.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// No Wayland protocol reports how many contacts a touch screen tracks. With a touch capability
/// on the seat, `navigator.maxTouchPoints` reads Chromium's fixed figure for Wayland.
const SEAT_TOUCH_POINTS: u32 = 10;

static TOUCH_POINTS: AtomicU32 = AtomicU32::new(0);

/// What the seat's touch capability allows `navigator.maxTouchPoints` to say: 0 without one.
pub fn max_touch_points() -> u32 {
    TOUCH_POINTS.load(Ordering::Relaxed)
}

pub(super) fn set_seat_touch(touch: bool) {
    TOUCH_POINTS.store(if touch { SEAT_TOUCH_POINTS } else { 0 }, Ordering::Relaxed);
}

/// True until a Wayland seat says otherwise.
static SEAT_POINTER: AtomicBool = AtomicBool::new(true);

/// The seat has a pointer capability: a mouse, for `pointer` and `hover`.
pub fn mouse_present() -> bool {
    SEAT_POINTER.load(Ordering::Relaxed)
}

pub(super) fn set_seat_pointer(pointer: bool) {
    SEAT_POINTER.store(pointer, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Change {
    Down { slot: i32, at: (f64, f64) },
    Motion { slot: i32, at: (f64, f64) },
    Up { slot: i32 },
    Shape { slot: i32, major: f64, minor: f64 },
    Orientation { slot: i32, degrees: f64 },
}

type Reported = (Point<Pixels>, Option<Size<Pixels>>, Option<f32>);

#[derive(Clone, Debug)]
struct Contact<S> {
    slot: i32,
    id: TouchId,
    surface: S,
    serial: u32,
    position: Point<Pixels>,
    size: Option<Size<Pixels>>,
    orientation: Option<f32>,
    /// What the app last got, `None` before its start.
    sent: Option<Reported>,
    /// Handed to the compositor (a window move or resize): its events go nowhere.
    handed_off: bool,
}

impl<S> Contact<S> {
    fn reported(&self) -> Reported {
        (self.position, self.size, self.orientation)
    }

    fn event(&self, phase: TouchPhase) -> TouchEvent {
        TouchEvent {
            id: self.id,
            phase,
            position: self.position,
            predicted_position: None,
            force: None,
            size: self.size,
            orientation: self.orientation,
        }
    }
}

/// The seat's contacts, and the changes the compositor sent since the last `frame`.
pub(super) struct Touches<S> {
    down: Vec<Contact<S>>,
    pending: Vec<Change>,
    /// Downs of the pending frame, with the surface and serial each landed on.
    pending_downs: Vec<(i32, S, u32)>,
}

impl<S> Default for Touches<S> {
    fn default() -> Self {
        Self {
            down: Vec::new(),
            pending: Vec::new(),
            pending_downs: Vec::new(),
        }
    }
}

/// A contact's ellipse: its minor axis across, its major axis along the direction `orientation`
/// turns from vertical, as `wl_touch.orientation` measures it. A degenerate ellipse is no size.
fn shape_size(major: f64, minor: f64) -> Option<Size<Pixels>> {
    (major > 0.0 && minor > 0.0).then(|| size(px(minor as f32), px(major as f32)))
}

fn orientation(degrees: f64) -> f32 {
    (degrees as f32).rem_euclid(360.0)
}

impl<S: Clone + PartialEq> Touches<S> {
    pub(super) fn down(&mut self, slot: i32, surface: S, serial: u32, x: f64, y: f64) {
        self.pending.push(Change::Down { slot, at: (x, y) });
        self.pending_downs.push((slot, surface, serial));
    }

    pub(super) fn motion(&mut self, slot: i32, x: f64, y: f64) {
        self.pending.push(Change::Motion { slot, at: (x, y) });
    }

    pub(super) fn up(&mut self, slot: i32) {
        self.pending.push(Change::Up { slot });
    }

    pub(super) fn shape(&mut self, slot: i32, major: f64, minor: f64) {
        self.pending.push(Change::Shape { slot, major, minor });
    }

    pub(super) fn orientation(&mut self, slot: i32, degrees: f64) {
        self.pending.push(Change::Orientation { slot, degrees });
    }

    /// Applies the pending changes as one update: each contact touched starts, moves (when what
    /// it reports changed) and ends, in the order the frame first named it. A down on an id still
    /// down cancels the contact it replaces.
    pub(super) fn frame(&mut self) -> Vec<(S, TouchEvent)> {
        let mut out = Vec::new();
        let mut touched: Vec<TouchId> = Vec::new();
        let mut ended: Vec<TouchId> = Vec::new();
        let mut downs = std::mem::take(&mut self.pending_downs).into_iter();
        for change in std::mem::take(&mut self.pending) {
            let slot = match change {
                Change::Down { slot, .. }
                | Change::Motion { slot, .. }
                | Change::Up { slot }
                | Change::Shape { slot, .. }
                | Change::Orientation { slot, .. } => slot,
            };
            let live = self
                .down
                .iter()
                .position(|c| c.slot == slot && !ended.contains(&c.id));
            match change {
                Change::Down { at, .. } => {
                    let Some((_, surface, serial)) = downs.next() else {
                        continue;
                    };
                    if let Some(i) = live {
                        let old = self.down.remove(i);
                        touched.retain(|&id| id != old.id);
                        if old.sent.is_some() && !old.handed_off {
                            out.push((old.surface.clone(), old.event(TouchPhase::Cancelled)));
                        }
                    }
                    let id = TouchId(NEXT_ID.fetch_add(1, Ordering::Relaxed));
                    self.down.push(Contact {
                        slot,
                        id,
                        surface,
                        serial,
                        position: point(px(at.0 as f32), px(at.1 as f32)),
                        size: None,
                        orientation: None,
                        sent: None,
                        handed_off: false,
                    });
                    touched.push(id);
                }
                _ => {
                    let Some(i) = live else { continue };
                    let c = &mut self.down[i];
                    match change {
                        Change::Motion { at, .. } => {
                            c.position = point(px(at.0 as f32), px(at.1 as f32))
                        }
                        Change::Shape { major, minor, .. } => c.size = shape_size(major, minor),
                        Change::Orientation { degrees, .. } => {
                            c.orientation = Some(orientation(degrees))
                        }
                        Change::Up { .. } => ended.push(c.id),
                        Change::Down { .. } => unreachable!(),
                    }
                    if !touched.contains(&c.id) {
                        touched.push(c.id);
                    }
                }
            }
        }
        for id in touched {
            let Some(c) = self.down.iter_mut().find(|c| c.id == id) else {
                continue;
            };
            if c.handed_off {
                continue;
            }
            let now = c.reported();
            match c.sent {
                None => out.push((c.surface.clone(), c.event(TouchPhase::Started))),
                Some(sent) if sent != now => {
                    out.push((c.surface.clone(), c.event(TouchPhase::Moved)))
                }
                Some(_) => {}
            }
            c.sent = Some(now);
            if ended.contains(&id) {
                out.push((c.surface.clone(), c.event(TouchPhase::Ended)));
            }
        }
        self.down.retain(|c| !ended.contains(&c.id));
        out
    }

    /// `wl_touch.cancel`: every contact ends as cancelled, and the pending frame is dropped.
    pub(super) fn cancel(&mut self) -> Vec<(S, TouchEvent)> {
        self.pending.clear();
        self.pending_downs.clear();
        std::mem::take(&mut self.down)
            .into_iter()
            .filter(|c| c.sent.is_some() && !c.handed_off)
            .map(|c| (c.surface.clone(), c.event(TouchPhase::Cancelled)))
            .collect()
    }

    /// Hands a contact down on `surface` to the compositor, for a window move or resize: the one
    /// whose event the app is handling (`dispatching`), else the newest. Returns its down serial
    /// and the cancel that ends it for the app.
    pub(super) fn hand_off(
        &mut self,
        surface: &S,
        dispatching: Option<TouchId>,
    ) -> Option<(u32, TouchEvent)> {
        let candidate = |c: &Contact<S>| &c.surface == surface && !c.handed_off && c.sent.is_some();
        let i = self
            .down
            .iter()
            .position(|c| candidate(c) && Some(c.id) == dispatching)
            .or_else(|| self.down.iter().rposition(candidate))?;
        let c = &mut self.down[i];
        c.handed_off = true;
        Some((c.serial, c.event(TouchPhase::Cancelled)))
    }

    /// A contact that went down with `serial` is still down.
    pub(super) fn is_down(&self, serial: u32) -> bool {
        self.down.iter().any(|c| c.serial == serial)
    }
}

/// The seat's `wl_touch` (`T`) and its contacts.
pub(super) struct SeatTouch<T, S> {
    proxy: Option<T>,
    pub(super) touches: Touches<S>,
    /// The contact whose event the app is handling.
    pub(super) dispatching: Option<TouchId>,
}

impl<T, S> Default for SeatTouch<T, S> {
    fn default() -> Self {
        Self {
            proxy: None,
            touches: Touches::default(),
            dispatching: None,
        }
    }
}

impl<T, S: Clone + PartialEq> SeatTouch<T, S> {
    /// The seat's capabilities say whether it has touch: binds `wl_touch` once, or gives back the
    /// one to release with the cancels of the contacts that were down.
    pub(super) fn capability(
        &mut self,
        touch: bool,
        bind: impl FnOnce() -> T,
    ) -> (Option<T>, Vec<(S, TouchEvent)>) {
        if !touch {
            return self.lose();
        }
        if self.proxy.is_none() {
            self.proxy = Some(bind());
        }
        (None, Vec::new())
    }

    /// The seat went away (or was announced again): as for a lost capability, and the next
    /// capabilities event binds afresh.
    pub(super) fn lose(&mut self) -> (Option<T>, Vec<(S, TouchEvent)>) {
        let proxy = self.proxy.take();
        let cancels = if proxy.is_some() {
            self.touches.cancel()
        } else {
            Vec::new()
        };
        (proxy, cancels)
    }
}

/// What to hand a window now for `event`: the ends it could not take earlier, as cancels, then
/// `event`. While it can take nothing (`deliverable` false), an end waits.
pub(crate) fn outbox(
    undelivered: &mut Vec<TouchEvent>,
    event: TouchEvent,
    deliverable: bool,
) -> Vec<TouchEvent> {
    if !deliverable {
        if matches!(event.phase, TouchPhase::Ended | TouchPhase::Cancelled) {
            undelivered.push(TouchEvent {
                phase: TouchPhase::Cancelled,
                ..event
            });
        }
        return Vec::new();
    }
    let mut out = std::mem::take(undelivered);
    out.push(event);
    out
}

impl Dispatch<wl_touch::WlTouch, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &wl_touch::WlTouch,
        event: wl_touch::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        super::touch_trace::record(&event);
        let client = this.get_client();
        let mut state = client.borrow_mut();
        let events = match event {
            wl_touch::Event::Down {
                serial,
                surface,
                id,
                x,
                y,
                ..
            } => {
                state.serial_tracker.update_with_focused_surface(
                    SerialKind::TouchDown,
                    serial,
                    Some(surface.clone()),
                );
                state.touch.touches.down(id, surface.id(), serial, x, y);
                return;
            }
            wl_touch::Event::Motion { id, x, y, .. } => {
                state.touch.touches.motion(id, x, y);
                return;
            }
            wl_touch::Event::Up { id, .. } => {
                state.touch.touches.up(id);
                return;
            }
            wl_touch::Event::Shape { id, major, minor } => {
                state.touch.touches.shape(id, major, minor);
                return;
            }
            wl_touch::Event::Orientation { id, orientation } => {
                state.touch.touches.orientation(id, orientation);
                return;
            }
            wl_touch::Event::Frame => state.touch.touches.frame(),
            wl_touch::Event::Cancel => state.touch.touches.cancel(),
            _ => return,
        };
        drop(state);
        this.deliver_touches(events);
    }
}

impl WaylandClientStatePtr {
    pub(super) fn deliver_touches(&self, events: Vec<(ObjectId, TouchEvent)>) {
        let client = self.get_client();
        for (surface, event) in events {
            let Some(window) = get_window(&mut client.borrow_mut(), &surface) else {
                continue;
            };
            client.borrow_mut().touch.dispatching = Some(event.id);
            window.handle_touch(event);
            client.borrow_mut().touch.dispatching = None;
        }
    }

    /// The serial a window move or resize of `surface` starts from: the mouse press holding it
    /// down, else a finger on it (see [`Touches::hand_off`]), which then ends for the app as the
    /// compositor takes it.
    pub(crate) fn grab_serial(&self, surface: &wl_surface::WlSurface) -> Serial {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        let mouse = state.button_pressed.is_some()
            && state
                .mouse_focused_window
                .as_ref()
                .is_some_and(|w| w.surface().id() == surface.id());
        let dispatching = state.touch.dispatching;
        if !mouse
            && let Some((serial, cancel)) = state.touch.touches.hand_off(&surface.id(), dispatching)
        {
            if let Some(window) = get_window(&mut state, &surface.id()) {
                // Asked from inside the window's input dispatch: the cancel goes after it.
                state
                    .loop_handle
                    .insert_idle(move |_| window.handle_touch(cancel));
            }
            return Serial::from_raw(serial);
        }
        state.serial_tracker.get(SerialKind::MousePress)
    }
}

/// The seat gained or lost its touch capability (`Some`), or went away (`None`). Returns the
/// cancels of the contacts that were down, for [`WaylandClientStatePtr::deliver_touches`].
pub(super) fn set_capability(
    state: &mut WaylandClientState,
    seat: &wl_seat::WlSeat,
    qh: &QueueHandle<WaylandClientStatePtr>,
    touch: Option<bool>,
) -> Vec<(ObjectId, TouchEvent)> {
    set_seat_touch(touch == Some(true));
    super::touch_trace::record_capability(touch == Some(true));
    let (released, cancels) = match touch {
        Some(touch) => state.touch.capability(touch, || seat.get_touch(qh, ())),
        None => state.touch.lose(),
    };
    if let Some(wl_touch) = released
        && wl_touch.version() >= 3
    {
        wl_touch.release();
    }
    cancels
}

#[cfg(test)]
mod tests {
    use super::*;
    use TouchPhase::*;

    fn run(t: &mut Touches<u8>) -> Vec<(u8, TouchPhase, TouchId)> {
        t.frame()
            .into_iter()
            .map(|(s, e)| (s, e.phase, e.id))
            .collect()
    }

    #[test]
    fn a_frame_applies_its_events_together() {
        let mut t = Touches::default();
        t.down(0, 1u8, 10, 5.0, 6.0);
        t.motion(0, 7.0, 8.0);
        let out = t.frame();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].1.phase, Started);
        assert_eq!(out[0].1.position, point(px(7.0), px(8.0)));

        t.motion(0, 7.0, 8.0);
        assert!(
            run(&mut t).is_empty(),
            "a contact held still reports no move"
        );
        t.motion(0, 9.0, 8.0);
        t.up(0);
        let phases: Vec<_> = run(&mut t).into_iter().map(|(_, p, _)| p).collect();
        assert_eq!(phases, [Moved, Ended]);
        t.motion(0, 1.0, 1.0);
        assert!(run(&mut t).is_empty(), "nothing after the end");
    }

    #[test]
    fn a_reused_wayland_id_gets_a_fresh_touch_id() {
        let mut t = Touches::default();
        for slot in 0..10 {
            t.down(slot, 1u8, slot as u32, 0.0, 0.0);
        }
        let first = run(&mut t);
        let mut ids: Vec<_> = first.iter().map(|(_, _, id)| *id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 10);
        t.up(3);
        let ended = run(&mut t);
        assert_eq!(ended[0].2, first[3].2);
        t.down(3, 1u8, 20, 0.0, 0.0);
        let again = run(&mut t);
        assert_eq!(again[0].1, Started);
        assert!(!ids.contains(&again[0].2));

        t.down(4, 1u8, 21, 1.0, 1.0);
        let replaced = run(&mut t);
        assert_eq!(
            replaced.iter().map(|(_, p, _)| *p).collect::<Vec<_>>(),
            [Cancelled, Started],
            "a down on an id still down"
        );
        assert_eq!(replaced[0].2, first[4].2);
    }

    #[test]
    fn a_tap_inside_one_frame_starts_and_ends() {
        let mut t = Touches::default();
        t.down(0, 1u8, 1, 0.0, 0.0);
        t.up(0);
        t.down(0, 1u8, 2, 3.0, 3.0);
        let out = run(&mut t);
        assert_eq!(
            out.iter().map(|(_, p, _)| *p).collect::<Vec<_>>(),
            [Started, Ended, Started]
        );
        assert_ne!(out[0].2, out[2].2);
        t.up(0);
        assert_eq!(run(&mut t), [(1, Ended, out[2].2)], "the second stays down");
    }

    #[test]
    fn cancel_ends_every_contact_and_drops_the_pending_frame() {
        let mut t = Touches::default();
        t.down(0, 1u8, 1, 0.0, 0.0);
        t.down(1, 2u8, 2, 0.0, 0.0);
        run(&mut t);
        t.motion(0, 5.0, 5.0);
        t.down(2, 1u8, 3, 0.0, 0.0);
        let out = t.cancel();
        assert_eq!(
            out.iter().map(|(s, e)| (*s, e.phase)).collect::<Vec<_>>(),
            [(1, Cancelled), (2, Cancelled)]
        );
        assert!(run(&mut t).is_empty());
        t.up(0);
        assert!(run(&mut t).is_empty(), "an up after the cancel");
    }

    #[test]
    fn shape_and_orientation_only_when_sent() {
        let mut t = Touches::default();
        t.down(0, 1u8, 1, 0.0, 0.0);
        let bare = t.frame().remove(0).1;
        assert_eq!(
            (bare.size, bare.orientation, bare.force),
            (None, None, None)
        );

        t.shape(0, 12.0, 8.0);
        let shaped = t.frame().remove(0).1;
        assert_eq!(shaped.phase, Moved, "a new shape is a move");
        assert_eq!(shaped.size, Some(size(px(8.0), px(12.0))));
        assert_eq!(shaped.orientation, None);

        t.orientation(0, -30.0);
        let turned = t.frame().remove(0).1;
        assert_eq!(turned.orientation, Some(330.0));
        assert_eq!(
            turned.size,
            Some(size(px(8.0), px(12.0))),
            "kept from before"
        );

        t.shape(0, 0.0, 0.0);
        assert_eq!(t.frame().remove(0).1.size, None);
    }

    #[test]
    fn an_end_the_window_could_not_take_comes_back_as_a_cancel() {
        let mut t = Touches::default();
        t.down(0, 1u8, 1, 0.0, 0.0);
        let start = t.frame().remove(0).1;
        t.motion(0, 2.0, 0.0);
        let moved = t.frame().remove(0).1;
        t.up(0);
        let end = t.frame().remove(0).1;
        let mut waiting = Vec::new();
        assert!(outbox(&mut waiting, moved, false).is_empty());
        assert!(outbox(&mut waiting, end, false).is_empty());
        let out = outbox(&mut waiting, start, true);
        assert_eq!(
            out.iter().map(|e| e.phase).collect::<Vec<_>>(),
            [Cancelled, Started]
        );
        assert!(waiting.is_empty());
    }

    #[test]
    fn a_contact_handed_to_the_compositor_goes_quiet() {
        let mut t = Touches::default();
        t.down(0, 1u8, 7, 0.0, 0.0);
        t.down(1, 2u8, 8, 0.0, 0.0);
        let started = run(&mut t);
        assert!(t.hand_off(&3, None).is_none());
        let (serial, cancel) = t.hand_off(&1, None).unwrap();
        assert_eq!(
            (serial, cancel.phase, cancel.id),
            (7, Cancelled, started[0].2)
        );
        assert!(t.hand_off(&1, None).is_none(), "once");
        assert!(t.is_down(7), "still down for the compositor");
        t.motion(0, 50.0, 0.0);
        t.up(0);
        assert!(run(&mut t).is_empty());
        assert!(!t.is_down(7));
        assert!(t.cancel().iter().all(|(s, _)| *s == 2));
    }

    #[test]
    fn the_finger_that_asked_moves_the_window_not_one_resting_on_it() {
        let mut t = Touches::default();
        t.down(0, 1u8, 7, 0.0, 0.0);
        t.down(1, 1u8, 8, 0.0, 0.0);
        t.down(2, 1u8, 9, 0.0, 0.0);
        let ids: Vec<_> = run(&mut t).into_iter().map(|(_, _, id)| id).collect();
        let (serial, cancel) = t.hand_off(&1, Some(ids[1])).unwrap();
        assert_eq!((serial, cancel.id), (8, ids[1]));
        let (serial, cancel) = t.hand_off(&1, None).unwrap();
        assert_eq!((serial, cancel.id), (9, ids[2]), "else the newest");
    }

    #[test]
    fn a_seat_announced_again_cancels_its_contacts_and_binds_touch_anew() {
        let mut seat: SeatTouch<u32, u8> = SeatTouch::default();
        let mut binds = 0;
        let mut bind = || {
            binds += 1;
            binds
        };
        assert_eq!(seat.capability(true, &mut bind).0, None);
        assert_eq!(seat.capability(true, &mut bind).0, None, "bound once");
        seat.touches.down(0, 1u8, 1, 0.0, 0.0);
        run(&mut seat.touches);

        let (released, cancels) = seat.lose();
        assert_eq!(released, Some(1));
        assert_eq!(
            cancels.iter().map(|(_, e)| e.phase).collect::<Vec<_>>(),
            [Cancelled]
        );
        seat.capability(true, &mut bind);
        assert_eq!(
            seat.capability(false, &mut bind).0,
            Some(2),
            "the new seat's touch, released when it goes"
        );
    }
}
