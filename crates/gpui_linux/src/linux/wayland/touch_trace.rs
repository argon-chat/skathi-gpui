//! Touch traces: a seat's `wl_touch` events as text, one per line. The touch tests replay them
//! (`tests/fixtures/touch/*.trace`) through [`super::touch::Touches`]; setting
//! `GPUI_TOUCH_TRACE` to a file path records the same lines from a running app (off unless set).
//!
//! ```text
//! # a comment
//! capability touch        the seat's capabilities: `touch`, or `none` when it lost touch
//! down 0 3 120.5 88       wl_touch.down: id, surface, surface-local x and y
//! motion 0 121 90
//! shape 0 12 8            major and minor axis
//! orientation 0 -30       degrees
//! up 0
//! frame
//! cancel
//! expect contacts 1
//! ```
//!
//! `expect` lines are for the tests: what the replay must have found by then.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};

use wayland_client::Proxy;
use wayland_client::protocol::wl_touch;

/// One event as a trace line; `None` for one a trace does not carry.
fn line(event: &wl_touch::Event) -> Option<String> {
    Some(match event {
        wl_touch::Event::Down {
            surface, id, x, y, ..
        } => format!("down {id} {} {x} {y}", surface.id().protocol_id()),
        wl_touch::Event::Motion { id, x, y, .. } => format!("motion {id} {x} {y}"),
        wl_touch::Event::Up { id, .. } => format!("up {id}"),
        wl_touch::Event::Shape { id, major, minor } => format!("shape {id} {major} {minor}"),
        wl_touch::Event::Orientation { id, orientation } => {
            format!("orientation {id} {orientation}")
        }
        wl_touch::Event::Frame => "frame".into(),
        wl_touch::Event::Cancel => "cancel".into(),
        _ => return None,
    })
}

fn sink() -> Option<&'static Mutex<File>> {
    static SINK: OnceLock<Option<Mutex<File>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("GPUI_TOUCH_TRACE")?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| log::error!("touch trace {}: {e}", path.to_string_lossy()))
            .ok()?;
        let _ = writeln!(file, "# recorded from wl_touch");
        Some(Mutex::new(file))
    })
    .as_ref()
}

fn append(line: &str) {
    if let Some(Ok(mut file)) = sink().map(Mutex::lock) {
        let _ = writeln!(file, "{line}");
    }
}

/// Appends the event to the `GPUI_TOUCH_TRACE` file, when that is set.
pub(super) fn record(event: &wl_touch::Event) {
    if sink().is_some()
        && let Some(line) = line(event)
    {
        append(&line);
    }
}

/// Appends the seat's touch capability to the `GPUI_TOUCH_TRACE` file, when that is set.
pub(super) fn record_capability(touch: bool) {
    if sink().is_some() {
        append(if touch {
            "capability touch"
        } else {
            "capability none"
        });
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use gpui::{TouchId, TouchPhase, point, px};

    use super::super::touch::{SeatTouch, max_touch_points, set_seat_touch};

    #[derive(Default, Clone, Copy)]
    struct Slot {
        at: (f32, f32),
        shape: bool,
        orientation: bool,
    }

    #[derive(Default)]
    struct Replay {
        live: HashMap<TouchId, i32>,
        done: Vec<TouchId>,
        contacts: u32,
        peak: u32,
        ended: u32,
        cancelled: u32,
    }

    impl Replay {
        fn take(
            &mut self,
            at: &str,
            events: Vec<(u32, gpui::TouchEvent)>,
            downs: &mut Vec<i32>,
            slots: &HashMap<i32, Slot>,
        ) {
            for (_, e) in events {
                assert_eq!(e.force, None, "{at}: wl_touch has no pressure");
                let slot = match e.phase {
                    TouchPhase::Started => {
                        assert!(!downs.is_empty(), "{at}: a start without a down");
                        let slot = downs.remove(0);
                        assert!(
                            !self.live.contains_key(&e.id) && !self.done.contains(&e.id),
                            "{at}: a contact id is never reused"
                        );
                        self.live.insert(e.id, slot);
                        self.contacts += 1;
                        self.peak = self.peak.max(self.live.len() as u32);
                        slot
                    }
                    TouchPhase::Moved => *self
                        .live
                        .get(&e.id)
                        .unwrap_or_else(|| panic!("{at}: a move of a contact not down")),
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        let slot = self
                            .live
                            .remove(&e.id)
                            .unwrap_or_else(|| panic!("{at}: an end of a contact not down"));
                        self.done.push(e.id);
                        if e.phase == TouchPhase::Ended {
                            self.ended += 1;
                        } else {
                            self.cancelled += 1;
                        }
                        slot
                    }
                };
                if e.phase != TouchPhase::Cancelled {
                    let s = slots.get(&slot).copied().unwrap_or_default();
                    assert_eq!(e.position, point(px(s.at.0), px(s.at.1)), "{at}: position");
                    assert_eq!(e.size.is_some(), s.shape, "{at}: size");
                    assert_eq!(e.orientation.is_some(), s.orientation, "{at}: orientation");
                }
            }
        }
    }

    fn replay(name: &str, text: &str) -> usize {
        let mut seat: SeatTouch<u32, u32> = SeatTouch::default();
        let mut replay = Replay::default();
        let mut downs: Vec<i32> = Vec::new();
        let mut slots: HashMap<i32, Slot> = HashMap::new();
        let mut serial = 0;
        let mut expected = 0;
        set_seat_touch(false);
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let at = format!("{name}, line {}", n + 1);
            let w: Vec<&str> = line.split_whitespace().collect();
            let int = |i: usize| -> i32 {
                w.get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| panic!("{at}: field {i}"))
            };
            let float = |i: usize| -> f64 {
                w.get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| panic!("{at}: field {i}"))
            };
            match w[0] {
                "capability" => {
                    let touch = w.get(1) == Some(&"touch");
                    set_seat_touch(touch);
                    let (_, cancels) = seat.capability(touch, || 1);
                    if !touch {
                        downs.clear();
                    }
                    replay.take(&at, cancels, &mut downs, &slots);
                }
                "down" => {
                    serial += 1;
                    let (slot, x, y) = (int(1), float(3), float(4));
                    seat.touches.down(slot, int(2) as u32, serial, x, y);
                    downs.push(slot);
                    slots.insert(
                        slot,
                        Slot {
                            at: (x as f32, y as f32),
                            ..Slot::default()
                        },
                    );
                }
                "motion" => {
                    let (x, y) = (float(2), float(3));
                    seat.touches.motion(int(1), x, y);
                    slots.entry(int(1)).or_default().at = (x as f32, y as f32);
                }
                "up" => seat.touches.up(int(1)),
                "shape" => {
                    let (major, minor) = (float(2), float(3));
                    seat.touches.shape(int(1), major, minor);
                    slots.entry(int(1)).or_default().shape = major > 0.0 && minor > 0.0;
                }
                "orientation" => {
                    seat.touches.orientation(int(1), float(2));
                    slots.entry(int(1)).or_default().orientation = true;
                }
                "frame" => {
                    replay.take(&at, seat.touches.frame(), &mut downs, &slots);
                    assert!(downs.is_empty(), "{at}: a down that never started");
                }
                "cancel" => {
                    downs.clear();
                    replay.take(&at, seat.touches.cancel(), &mut downs, &slots);
                }
                "expect" => {
                    expected += 1;
                    let want = int(2) as u32;
                    let have = match w[1] {
                        "contacts" => replay.contacts,
                        "peak" => replay.peak,
                        "ended" => replay.ended,
                        "cancelled" => replay.cancelled,
                        "live" => replay.live.len() as u32,
                        "max-touch-points" => max_touch_points(),
                        other => panic!("{at}: unknown expectation {other}"),
                    };
                    assert_eq!(have, want, "{at}: {}", w[1]);
                }
                other => panic!("{at}: unknown event {other}"),
            }
        }
        assert!(replay.live.is_empty(), "{name}: contacts left down");
        expected
    }

    #[test]
    fn every_trace_ends_every_contact_and_reports_only_what_it_carries() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/touch");
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "trace"))
            .collect();
        names.sort();
        assert!(names.len() >= 4, "the hardware-kind traces are missing");
        for path in names {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(replay(&name, &text) > 0, "{name}: no expectations");
        }
    }
}
