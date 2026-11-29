//! Touch traces: a seat's `wl_touch` events as text, one per line. The touch tests replay them
//! (`tests/fixtures/touch/*.trace`) through [`super::touch::Touches`]; setting
//! `GPUI_TOUCH_TRACE` to a file path records the same lines from a running app, each process to
//! its own file (`touch.trace` as `touch-<pid>.trace`); off unless set.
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

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use wayland_client::Proxy;
use wayland_client::protocol::wl_touch;

/// One line of a trace.
#[derive(Clone, Debug, PartialEq)]
enum Step {
    Capability(bool),
    Down {
        id: i32,
        surface: u32,
        x: f64,
        y: f64,
    },
    Motion {
        id: i32,
        x: f64,
        y: f64,
    },
    Up {
        id: i32,
    },
    Shape {
        id: i32,
        major: f64,
        minor: f64,
    },
    Orientation {
        id: i32,
        degrees: f64,
    },
    Frame,
    Cancel,
    #[cfg(test)]
    Expect(String, u32),
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Step::Capability(touch) => {
                write!(f, "capability {}", if *touch { "touch" } else { "none" })
            }
            Step::Down { id, surface, x, y } => write!(f, "down {id} {surface} {x} {y}"),
            Step::Motion { id, x, y } => write!(f, "motion {id} {x} {y}"),
            Step::Up { id } => write!(f, "up {id}"),
            Step::Shape { id, major, minor } => write!(f, "shape {id} {major} {minor}"),
            Step::Orientation { id, degrees } => write!(f, "orientation {id} {degrees}"),
            Step::Frame => write!(f, "frame"),
            Step::Cancel => write!(f, "cancel"),
            #[cfg(test)]
            Step::Expect(key, n) => write!(f, "expect {key} {n}"),
        }
    }
}

/// The line for an event; `None` for one a trace does not carry.
fn step(event: &wl_touch::Event) -> Option<Step> {
    Some(match *event {
        wl_touch::Event::Down {
            ref surface,
            id,
            x,
            y,
            ..
        } => Step::Down {
            id,
            surface: surface.id().protocol_id(),
            x,
            y,
        },
        wl_touch::Event::Motion { id, x, y, .. } => Step::Motion { id, x, y },
        wl_touch::Event::Up { id, .. } => Step::Up { id },
        wl_touch::Event::Shape { id, major, minor } => Step::Shape { id, major, minor },
        wl_touch::Event::Orientation { id, orientation } => Step::Orientation {
            id,
            degrees: orientation,
        },
        wl_touch::Event::Frame => Step::Frame,
        wl_touch::Event::Cancel => Step::Cancel,
        _ => return None,
    })
}

/// `touch.trace` becomes `touch-<pid>.trace`: a child process inherits the variable.
fn own_file(path: &Path, pid: u32) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.with_file_name(match path.extension() {
        Some(ext) => format!("{stem}-{pid}.{}", ext.to_string_lossy()),
        None => format!("{stem}-{pid}"),
    })
}

fn sink() -> Option<&'static Mutex<File>> {
    static SINK: OnceLock<Option<Mutex<File>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = own_file(
            Path::new(&std::env::var_os("GPUI_TOUCH_TRACE")?),
            std::process::id(),
        );
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| log::error!("touch trace {}: {e}", path.display()))
            .ok()?;
        let _ = writeln!(file, "# recorded from wl_touch");
        Some(Mutex::new(file))
    })
    .as_ref()
}

fn append(step: Step) {
    if let Some(Ok(mut file)) = sink().map(Mutex::lock) {
        let _ = writeln!(file, "{step}");
    }
}

/// Appends the event to the `GPUI_TOUCH_TRACE` file, when that is set.
pub(super) fn record(event: &wl_touch::Event) {
    if sink().is_some()
        && let Some(step) = step(event)
    {
        append(step);
    }
}

/// Appends the seat's touch capability to the `GPUI_TOUCH_TRACE` file, when that is set.
pub(super) fn record_capability(touch: bool) {
    if sink().is_some() {
        append(Step::Capability(touch));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use gpui::{TouchId, TouchPhase, point, px};

    use super::super::touch::{SeatTouch, max_touch_points, set_seat_touch};
    use super::Step;

    fn parse(line: &str) -> Result<Step, String> {
        let w: Vec<&str> = line.split_whitespace().collect();
        let field = |i: usize| w.get(i).copied().ok_or(format!("field {i} missing"));
        let int = |i: usize| -> Result<i32, String> {
            field(i)?.parse().map_err(|e| format!("field {i}: {e}"))
        };
        let float = |i: usize| -> Result<f64, String> {
            field(i)?.parse().map_err(|e| format!("field {i}: {e}"))
        };
        Ok(match field(0)? {
            "capability" => Step::Capability(field(1)? == "touch"),
            "down" => Step::Down {
                id: int(1)?,
                surface: int(2)? as u32,
                x: float(3)?,
                y: float(4)?,
            },
            "motion" => Step::Motion {
                id: int(1)?,
                x: float(2)?,
                y: float(3)?,
            },
            "up" => Step::Up { id: int(1)? },
            "shape" => Step::Shape {
                id: int(1)?,
                major: float(2)?,
                minor: float(3)?,
            },
            "orientation" => Step::Orientation {
                id: int(1)?,
                degrees: float(2)?,
            },
            "frame" => Step::Frame,
            "cancel" => Step::Cancel,
            "expect" => Step::Expect(field(1)?.into(), int(2)? as u32),
            other => return Err(format!("unknown event {other}")),
        })
    }

    fn steps(name: &str, text: &str) -> Vec<(String, Step)> {
        text.lines()
            .enumerate()
            .filter_map(|(n, raw)| {
                let line = raw.split('#').next().unwrap_or("").trim();
                (!line.is_empty()).then(|| {
                    let at = format!("{name}, line {}", n + 1);
                    let step = parse(line).unwrap_or_else(|e| panic!("{at}: {e}"));
                    (at, step)
                })
            })
            .collect()
    }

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
        for (at, step) in steps(name, text) {
            match step {
                Step::Capability(touch) => {
                    set_seat_touch(touch);
                    let (_, cancels) = seat.capability(touch, || 1);
                    if !touch {
                        downs.clear();
                    }
                    replay.take(&at, cancels, &mut downs, &slots);
                }
                Step::Down { id, surface, x, y } => {
                    serial += 1;
                    seat.touches.down(id, surface, serial, x, y);
                    downs.push(id);
                    slots.insert(
                        id,
                        Slot {
                            at: (x as f32, y as f32),
                            ..Slot::default()
                        },
                    );
                }
                Step::Motion { id, x, y } => {
                    seat.touches.motion(id, x, y);
                    slots.entry(id).or_default().at = (x as f32, y as f32);
                }
                Step::Up { id } => seat.touches.up(id),
                Step::Shape { id, major, minor } => {
                    seat.touches.shape(id, major, minor);
                    slots.entry(id).or_default().shape = major > 0.0 && minor > 0.0;
                }
                Step::Orientation { id, degrees } => {
                    seat.touches.orientation(id, degrees);
                    slots.entry(id).or_default().orientation = true;
                }
                Step::Frame => {
                    replay.take(&at, seat.touches.frame(), &mut downs, &slots);
                    assert!(downs.is_empty(), "{at}: a down that never started");
                }
                Step::Cancel => {
                    downs.clear();
                    replay.take(&at, seat.touches.cancel(), &mut downs, &slots);
                }
                Step::Expect(key, want) => {
                    expected += 1;
                    let have = match key.as_str() {
                        "contacts" => replay.contacts,
                        "peak" => replay.peak,
                        "ended" => replay.ended,
                        "cancelled" => replay.cancelled,
                        "live" => replay.live.len() as u32,
                        "max-touch-points" => max_touch_points(),
                        other => panic!("{at}: unknown expectation {other}"),
                    };
                    assert_eq!(have, want, "{at}: {key}");
                }
            }
        }
        assert!(replay.live.is_empty(), "{name}: contacts left down");
        expected
    }

    fn fixtures() -> Vec<(String, String)> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/touch");
        let mut all: Vec<(String, String)> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "trace"))
            .map(|p| {
                let name = p.file_name().unwrap().to_string_lossy().into_owned();
                (name, std::fs::read_to_string(&p).unwrap())
            })
            .collect();
        all.sort();
        all
    }

    #[test]
    fn every_trace_ends_every_contact_and_reports_only_what_it_carries() {
        let all = fixtures();
        assert!(all.len() >= 4, "the hardware-kind traces are missing");
        for (name, text) in all {
            assert!(replay(&name, &text) > 0, "{name}: no expectations");
        }
    }

    #[test]
    fn a_recorded_line_replays_as_the_event_it_came_from() {
        for (name, text) in fixtures() {
            for (at, step) in steps(&name, &text) {
                let line = step.to_string();
                assert_eq!(parse(&line), Ok(step), "{at}: {line}");
            }
        }
        let motion = super::step(&wayland_client::protocol::wl_touch::Event::Motion {
            time: 0,
            id: 3,
            x: 10.25,
            y: -4.5,
        })
        .unwrap();
        assert_eq!(parse(&motion.to_string()), Ok(motion));
    }
}
