//! Touch traces: a finger's pointer messages as text, one per line. The touch tests replay them
//! (`tests/fixtures/touch/*.trace`) through [`crate::touch::TouchTracker::apply`]; setting
//! `GPUI_TOUCH_TRACE` to a file path records the same lines from a running app, each process to
//! its own file (`touch.trace` as `touch-<pid>.trace`); off unless set.
//!
//! ```text
//! # a comment
//! scale 1.5        device pixels per window pixel, until the next `scale`
//! digitizer 0xc1   SM_DIGITIZER
//! maximum 10       SM_MAXIMUMTOUCHES
//! down 7 inrange|incontact|primary at=120.5,88 area=30,42 pressure=512 orientation=90
//! update 7 inrange|incontact at=121,90 area=30,42 pressure=530 orientation=90
//! up 7 inrange at=121,90
//! leave 7 -
//! expect contacts 1
//! ```
//!
//! A message is `down`, `update`, `up`, `leave` or `capture` (`WM_POINTERCAPTURECHANGED`), the
//! pointer id and its pointer flags (`new`, `inrange`, `incontact`, `firstbutton`, `primary`,
//! `confidence`, `canceled`, or hex; `-` for none). `at=` is the client position in device
//! pixels; a line without it is a pointer that could no longer be read, with only the message's
//! own flags. `area=`, `pressure=` and `orientation=` are there exactly when the touch mask has
//! the field. `expect` lines are for the tests: what the replay must find.

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use windows::Win32::UI::{Input::Pointer::*, WindowsAndMessaging::*};

use crate::touch::TouchReading;

const MESSAGES: [(u32, &str); 5] = [
    (WM_POINTERDOWN, "down"),
    (WM_POINTERUPDATE, "update"),
    (WM_POINTERUP, "up"),
    (WM_POINTERLEAVE, "leave"),
    (WM_POINTERCAPTURECHANGED, "capture"),
];

const FLAGS: [(POINTER_FLAGS, &str); 7] = [
    (POINTER_FLAG_NEW, "new"),
    (POINTER_FLAG_INRANGE, "inrange"),
    (POINTER_FLAG_INCONTACT, "incontact"),
    (POINTER_FLAG_FIRSTBUTTON, "firstbutton"),
    (POINTER_FLAG_PRIMARY, "primary"),
    (POINTER_FLAG_CONFIDENCE, "confidence"),
    (POINTER_FLAG_CANCELED, "canceled"),
];

fn flags_text(flags: u32) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut rest = flags;
    for (flag, name) in FLAGS {
        if flags & flag.0 != 0 {
            parts.push(name.into());
            rest &= !flag.0;
        }
    }
    if rest != 0 {
        parts.push(format!("{rest:#x}"));
    }
    if parts.is_empty() {
        "-".into()
    } else {
        parts.join("|")
    }
}

/// One message as a trace line; `None` for a message a trace does not carry.
pub(crate) fn line(
    msg: u32,
    pointer_id: u32,
    message_flags: u32,
    reading: Option<&TouchReading>,
) -> Option<String> {
    let (_, name) = MESSAGES.iter().find(|(m, _)| *m == msg)?;
    let flags = reading.map_or(message_flags, |r| r.pointer_flags);
    let mut out = format!("{name} {pointer_id} {}", flags_text(flags));
    if let Some(r) = reading {
        let has = |mask: u32| r.touch_mask & mask != 0;
        let _ = write!(out, " at={},{}", r.x, r.y);
        if has(TOUCH_MASK_CONTACTAREA) {
            let _ = write!(out, " area={},{}", r.contact.0, r.contact.1);
        }
        if has(TOUCH_MASK_PRESSURE) {
            let _ = write!(out, " pressure={}", r.pressure);
        }
        if has(TOUCH_MASK_ORIENTATION) {
            let _ = write!(out, " orientation={}", r.orientation);
        }
    }
    Some(out)
}

struct Sink {
    file: File,
    scale: Option<f32>,
}

/// `touch.trace` becomes `touch-<pid>.trace`: a child process inherits the variable.
fn own_file(path: &Path, pid: u32) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.with_file_name(match path.extension() {
        Some(ext) => format!("{stem}-{pid}.{}", ext.to_string_lossy()),
        None => format!("{stem}-{pid}"),
    })
}

fn open() -> Option<Mutex<Sink>> {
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
    // SAFETY: no pointers.
    let (digitizer, maximum) = unsafe {
        (
            GetSystemMetrics(SM_DIGITIZER),
            GetSystemMetrics(SM_MAXIMUMTOUCHES),
        )
    };
    let _ = writeln!(
        file,
        "# recorded from WM_POINTER\ndigitizer {digitizer:#x}\nmaximum {maximum}"
    );
    Some(Mutex::new(Sink { file, scale: None }))
}

/// Appends the message to the `GPUI_TOUCH_TRACE` file, when that is set.
pub(crate) fn record(
    msg: u32,
    pointer_id: u32,
    message_flags: u32,
    reading: Option<&TouchReading>,
    scale: f32,
) {
    static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();
    let Some(sink) = SINK.get_or_init(open) else {
        return;
    };
    let Some(line) = line(msg, pointer_id, message_flags, reading) else {
        return;
    };
    let Ok(mut sink) = sink.lock() else {
        return;
    };
    let mut text = String::new();
    if sink.scale != Some(scale) {
        sink.scale = Some(scale);
        let _ = writeln!(text, "scale {scale}");
    }
    let _ = writeln!(text, "{line}");
    let _ = sink.file.write_all(text.as_bytes());
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use gpui::{TouchId, TouchPhase, point, px};

    use super::*;
    use crate::touch::{TouchTracker, touch_points};

    #[derive(Clone, Debug, PartialEq)]
    enum Step {
        Message {
            msg: u32,
            pointer_id: u32,
            flags: u32,
            reading: Option<TouchReading>,
        },
        Scale(f32),
        Digitizer(i32),
        Maximum(i32),
        Expect(String, u32),
    }

    fn number(text: &str) -> Result<i64, String> {
        match text.strip_prefix("0x") {
            Some(hex) => i64::from_str_radix(hex, 16),
            None => text.parse(),
        }
        .map_err(|e| format!("{text}: {e}"))
    }

    fn pair(text: &str) -> Result<(f32, f32), String> {
        let (a, b) = text.split_once(',').ok_or(format!("{text}: not x,y"))?;
        let f = |s: &str| s.parse::<f32>().map_err(|e| format!("{s}: {e}"));
        Ok((f(a)?, f(b)?))
    }

    fn parse_flags(text: &str) -> Result<u32, String> {
        if text == "-" {
            return Ok(0);
        }
        text.split('|').try_fold(0, |acc, part| {
            let bit = match FLAGS.iter().find(|(_, name)| *name == part) {
                Some((flag, _)) => flag.0,
                None => number(part)? as u32,
            };
            Ok(acc | bit)
        })
    }

    fn parse(text: &str) -> Result<Vec<Step>, String> {
        let mut steps = Vec::new();
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let at_line = |e: String| format!("line {}: {e}", n + 1);
            let words: Vec<&str> = line.split_whitespace().collect();
            let arg = |i: usize| words.get(i).copied().ok_or(at_line("missing field".into()));
            let step = match words[0] {
                "scale" => Step::Scale(arg(1)?.parse().map_err(|e| at_line(format!("{e}")))?),
                "digitizer" => Step::Digitizer(number(arg(1)?).map_err(at_line)? as i32),
                "maximum" => Step::Maximum(number(arg(1)?).map_err(at_line)? as i32),
                "expect" => Step::Expect(arg(1)?.into(), number(arg(2)?).map_err(at_line)? as u32),
                name => {
                    let (msg, _) = MESSAGES
                        .iter()
                        .find(|(_, n)| *n == name)
                        .ok_or(at_line(format!("unknown message {name}")))?;
                    let pointer_id = number(arg(1)?).map_err(at_line)? as u32;
                    let flags = parse_flags(arg(2)?).map_err(at_line)?;
                    let mut reading: Option<TouchReading> = None;
                    for field in &words[3..] {
                        let (key, value) =
                            field.split_once('=').ok_or(at_line(format!("{field}")))?;
                        if key == "at" {
                            let (x, y) = pair(value).map_err(at_line)?;
                            reading = Some(TouchReading {
                                x,
                                y,
                                screen: (x, y),
                                pointer_flags: flags,
                                ..Default::default()
                            });
                            continue;
                        }
                        let r = reading
                            .as_mut()
                            .ok_or(at_line(format!("{key} before at=")))?;
                        match key {
                            "area" => {
                                r.touch_mask |= TOUCH_MASK_CONTACTAREA;
                                r.contact = pair(value).map_err(at_line)?;
                            }
                            "pressure" => {
                                r.touch_mask |= TOUCH_MASK_PRESSURE;
                                r.pressure = number(value).map_err(at_line)? as u32;
                            }
                            "orientation" => {
                                r.touch_mask |= TOUCH_MASK_ORIENTATION;
                                r.orientation = number(value).map_err(at_line)? as u32;
                            }
                            _ => return Err(at_line(format!("unknown field {key}"))),
                        }
                    }
                    Step::Message {
                        msg: *msg,
                        pointer_id,
                        flags,
                        reading,
                    }
                }
            };
            steps.push(step);
        }
        Ok(steps)
    }

    #[derive(Default, Debug)]
    struct Outcome {
        contacts: u32,
        peak: u32,
        ended: u32,
        cancelled: u32,
        max_touch_points: u32,
    }

    fn replay(name: &str, steps: &[Step]) -> Outcome {
        let tracker = TouchTracker::default();
        let (mut scale, mut digitizer, mut maximum) = (1.0, 0, 0);
        let mut live: HashMap<TouchId, ()> = HashMap::new();
        let mut done: Vec<TouchId> = Vec::new();
        let mut out = Outcome::default();
        for (i, step) in steps.iter().enumerate() {
            let at = format!("{name}, step {}", i + 1);
            let Step::Message {
                msg,
                pointer_id,
                flags,
                reading,
            } = step
            else {
                match step {
                    Step::Scale(s) => scale = *s,
                    Step::Digitizer(d) => digitizer = *d,
                    Step::Maximum(m) => maximum = *m,
                    _ => {}
                }
                continue;
            };
            for e in tracker.apply(*msg, *pointer_id, *flags, reading.as_ref(), scale) {
                match e.phase {
                    TouchPhase::Started => {
                        assert_eq!(*msg, WM_POINTERDOWN, "{at}: only a down starts a contact");
                        assert!(
                            !live.contains_key(&e.id) && !done.contains(&e.id),
                            "{at}: a contact id is never reused"
                        );
                        live.insert(e.id, ());
                        out.contacts += 1;
                        out.peak = out.peak.max(live.len() as u32);
                    }
                    TouchPhase::Moved => {
                        assert!(
                            live.contains_key(&e.id),
                            "{at}: a move of a contact not down"
                        )
                    }
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        assert!(
                            live.remove(&e.id).is_some(),
                            "{at}: an end of a contact not down"
                        );
                        done.push(e.id);
                        if e.phase == TouchPhase::Ended {
                            out.ended += 1;
                        } else {
                            out.cancelled += 1;
                        }
                    }
                }
                // The cancel of a contact a down replaced has nothing of the new reading.
                let from_reading =
                    reading.filter(|_| tracker.find(*pointer_id).is_none_or(|(id, _)| id == e.id));
                match from_reading {
                    Some(r) => {
                        let has = |mask: u32| r.touch_mask & mask != 0;
                        assert_eq!(e.position, point(px(r.x / scale), px(r.y / scale)), "{at}");
                        assert_eq!(e.force.is_some(), has(TOUCH_MASK_PRESSURE), "{at}: force");
                        assert_eq!(
                            e.orientation.is_some(),
                            has(TOUCH_MASK_ORIENTATION),
                            "{at}: orientation"
                        );
                        let area =
                            has(TOUCH_MASK_CONTACTAREA) && r.contact.0 > 0.0 && r.contact.1 > 0.0;
                        assert_eq!(e.size.is_some(), area, "{at}: size");
                    }
                    None => assert_eq!(
                        (e.force, e.size, e.orientation),
                        (None, None, None),
                        "{at}: nothing read, nothing reported"
                    ),
                }
            }
        }
        assert!(live.is_empty(), "{name}: contacts left down: {live:?}");
        out.max_touch_points = touch_points(digitizer, maximum);
        out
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
        assert!(all.len() >= 5, "the hardware-kind traces are missing");
        for (name, text) in all {
            let steps = parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
            let got = replay(&name, &steps);
            let mut expected = 0;
            for step in &steps {
                let Step::Expect(key, want) = step else {
                    continue;
                };
                expected += 1;
                let have = match key.as_str() {
                    "contacts" => got.contacts,
                    "peak" => got.peak,
                    "ended" => got.ended,
                    "cancelled" => got.cancelled,
                    "max-touch-points" => got.max_touch_points,
                    other => panic!("{name}: unknown expectation {other}"),
                };
                assert_eq!(have, *want, "{name}: {key}");
            }
            assert!(expected > 0, "{name}: no expectations");
        }
    }

    #[test]
    fn a_recorded_line_replays_as_the_message_it_came_from() {
        for (name, text) in fixtures() {
            for step in parse(&text).unwrap() {
                let Step::Message {
                    msg,
                    pointer_id,
                    flags,
                    reading,
                } = step
                else {
                    continue;
                };
                let line = line(msg, pointer_id, flags, reading.as_ref()).unwrap();
                assert_eq!(parse(&line).unwrap(), [step], "{name}: {line}");
            }
        }
    }

    #[test]
    fn a_pen_digitizer_or_one_not_ready_has_no_touch_points() {
        let ready = NID_READY as i32;
        assert_eq!(touch_points(ready | NID_INTEGRATED_TOUCH as i32, 10), 10);
        assert_eq!(touch_points(ready | NID_EXTERNAL_TOUCH as i32, 32), 32);
        assert_eq!(touch_points(ready | NID_INTEGRATED_PEN as i32, 1), 0);
        assert_eq!(touch_points(NID_INTEGRATED_TOUCH as i32, 10), 0);
    }
}
