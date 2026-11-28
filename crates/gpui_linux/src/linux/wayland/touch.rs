//! Touch contacts on Wayland (`wl_touch`): a frame's events, applied together at its `frame`,
//! become gpui [`TouchEvent`]s for the surface each contact went down on.
//!
//! Surface-local coordinates are already the window's logical pixels (the compositor applies the
//! buffer or fractional scale), for positions and contact shapes alike. `wl_touch` reports no
//! pressure: force stays absent.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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

    /// Hands the oldest contact down on `surface` to the compositor, for a window move or resize:
    /// its down serial, and the cancel that ends it for the app.
    pub(super) fn hand_off(&mut self, surface: &S) -> Option<(u32, TouchEvent)> {
        let c = self
            .down
            .iter_mut()
            .find(|c| &c.surface == surface && !c.handed_off && c.sent.is_some())?;
        c.handed_off = true;
        Some((c.serial, c.event(TouchPhase::Cancelled)))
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
                state.touches.down(id, surface.id(), serial, x, y);
                return;
            }
            wl_touch::Event::Motion { id, x, y, .. } => {
                state.touches.motion(id, x, y);
                return;
            }
            wl_touch::Event::Up { id, .. } => {
                state.touches.up(id);
                return;
            }
            wl_touch::Event::Shape { id, major, minor } => {
                state.touches.shape(id, major, minor);
                return;
            }
            wl_touch::Event::Orientation { id, orientation } => {
                state.touches.orientation(id, orientation);
                return;
            }
            wl_touch::Event::Frame => state.touches.frame(),
            wl_touch::Event::Cancel => state.touches.cancel(),
            _ => return,
        };
        let targets: Vec<_> = events
            .into_iter()
            .filter_map(|(surface, event)| Some((get_window(&mut state, &surface)?, event)))
            .collect();
        drop(state);
        for (window, event) in targets {
            window.handle_touch(event);
        }
    }
}

impl WaylandClientStatePtr {
    /// The serial a window move or resize of `surface` starts from: the mouse press holding it
    /// down, else the oldest finger on it, which then ends for the app as the compositor takes it.
    pub(crate) fn grab_serial(&self, surface: &wl_surface::WlSurface) -> Serial {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        let mouse = state.button_pressed.is_some()
            && state
                .mouse_focused_window
                .as_ref()
                .is_some_and(|w| w.surface().id() == surface.id());
        if !mouse && let Some((serial, cancel)) = state.touches.hand_off(&surface.id()) {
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

/// The seat gained or lost its touch capability; losing it cancels the contacts down.
pub(super) fn set_capability(
    state: &mut RefMut<WaylandClientState>,
    seat: &wl_seat::WlSeat,
    qh: &QueueHandle<WaylandClientStatePtr>,
    touch: bool,
) -> Vec<(WaylandWindowStatePtr, TouchEvent)> {
    set_seat_touch(touch);
    if touch {
        if state.wl_touch.is_none() {
            state.wl_touch = Some(seat.get_touch(qh, ()));
        }
        return Vec::new();
    }
    let Some(wl_touch) = state.wl_touch.take() else {
        return Vec::new();
    };
    if wl_touch.version() >= 3 {
        wl_touch.release();
    }
    let cancels = state.touches.cancel();
    cancels
        .into_iter()
        .filter_map(|(surface, event)| Some((get_window(state, &surface)?, event)))
        .collect()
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
        assert!(
            t.pending.len() == 2 && t.down.is_empty(),
            "nothing before the frame"
        );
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
        assert!(t.down.is_empty());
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
        assert_eq!(t.down.len(), 1);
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
    fn surface_coordinates_are_window_pixels() {
        let mut t = Touches::default();
        t.down(0, 1u8, 1, 100.5, 40.25);
        t.shape(0, 9.5, 6.5);
        let e = t.frame().remove(0).1;
        assert_eq!(e.position, point(px(100.5), px(40.25)));
        assert_eq!(e.size, Some(size(px(6.5), px(9.5))));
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
        assert!(t.hand_off(&3).is_none());
        let (serial, cancel) = t.hand_off(&1).unwrap();
        assert_eq!(
            (serial, cancel.phase, cancel.id),
            (7, Cancelled, started[0].2)
        );
        assert!(t.hand_off(&1).is_none(), "once");
        t.motion(0, 50.0, 0.0);
        t.up(0);
        assert!(run(&mut t).is_empty());
        assert!(t.cancel().iter().all(|(s, _)| *s == 2));
    }
}
