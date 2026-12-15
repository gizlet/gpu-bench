//! Keyboard, controllers and the handheld's buttons through gizlet-device-input.
//! Adapted from gizlet/hop-relay and gizlet/overeaten (MIT).

use gizlet_device_input::{self as device, Frame, InputConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Button {
    Up,
    Down,
    Left,
    Right,
    A,
    B,
    X,
    Y,
    L1,
    R1,
    L2,
    R2,
    Select,
    Start,
    L3,
    R3,
}

pub const BUTTONS: usize = device::BUTTONS;
const DIRS: [Button; 4] = [Button::Up, Button::Down, Button::Left, Button::Right];
const STEER: f32 = 0.55;

/// Held D-pad directions repeat after a short delay, like a menu should.
fn repeat(held: f32, down: bool, dt: f32) -> (f32, bool) {
    const FIRST: f32 = 0.36;
    const EVERY: f32 = 0.11;
    if !down {
        return (0.0, false);
    }
    let now = held + dt;
    let fires = held >= FIRST && ((held - FIRST) / EVERY).floor() != ((now - FIRST) / EVERY).floor();
    (now, fires)
}

pub struct Controls {
    input: device::Input,
    cur: [bool; BUTTONS],
    prev: [bool; BUTTONS],
    taps: [bool; BUTTONS],
    held: [f32; 4],
    repeat: [bool; 4],
    swap_ab: bool,
    #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
    evdev_mtime: Option<std::time::SystemTime>,
    #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
    evdev_checked: f64,
    #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
    evdev_scan_time: f64,
}

impl Controls {
    pub fn new() -> Self {
        let swap = std::env::var("GIZLET_SWAP_AB").is_ok_and(|v| v == "1");
        let mut config = InputConfig::load_mapping();
        config.swap_ab(swap);
        Self::with_config(config, swap)
    }

    pub fn with_config(config: InputConfig, swap: bool) -> Self {
        let swap_ab = swap && !config.from_file;
        Self {
            input: device::Input::new(config),
            cur: [false; BUTTONS],
            prev: [false; BUTTONS],
            taps: [false; BUTTONS],
            held: [0.0; 4],
            repeat: [false; 4],
            swap_ab,
            #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
            evdev_mtime: None,
            #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
            evdev_checked: -10.0,
            #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
            evdev_scan_time: 0.0,
        }
    }

    pub fn poll(&mut self, dt: f32, time: f64) {
        // Rescan /dev/input only when it changes, so slow nodes are not reopened
        // every two seconds (see the Rust + raylib performance guide).
        #[cfg(all(target_os = "linux", feature = "gizlet-os"))]
        let read_time = {
            if time - self.evdev_checked >= 2.0 {
                self.evdev_checked = time;
                let mtime = std::fs::metadata("/dev/input").and_then(|m| m.modified()).ok();
                if self.evdev_mtime.is_none() {
                    self.evdev_mtime = mtime;
                } else if mtime != self.evdev_mtime {
                    self.evdev_mtime = mtime;
                    self.evdev_scan_time += 3.0;
                }
            }
            self.evdev_scan_time
        };
        #[cfg(not(all(target_os = "linux", feature = "gizlet-os")))]
        let read_time = time;
        let frame = self.input.read(read_time);
        self.update(&frame, dt);
    }

    pub fn update(&mut self, frame: &Frame, dt: f32) {
        let mut buttons = frame.mapped.buttons;
        let steer = STEER.max(self.input.config.deadzone[0]);
        let raw = frame.mapped.raw[0];
        for (b, on) in [
            (Button::Up, raw.1 < -steer),
            (Button::Down, raw.1 > steer),
            (Button::Left, raw.0 < -steer),
            (Button::Right, raw.0 > steer),
        ] {
            buttons[b as usize] |= on;
        }
        self.prev = self.cur;
        self.cur = buttons;
        self.taps = frame.presses;
        for (i, d) in DIRS.iter().enumerate() {
            (self.held[i], self.repeat[i]) = repeat(self.held[i], self.cur[*d as usize], dt);
        }
    }

    pub fn pressed(&self, b: Button) -> bool {
        (self.cur[b as usize] && !self.prev[b as usize]) || self.taps[b as usize]
    }

    /// A press, or a held direction repeating.
    pub fn nav(&self, b: Button) -> bool {
        self.pressed(b) || DIRS.iter().position(|d| *d == b).is_some_and(|i| self.repeat[i])
    }

    /// The label printed on the handheld for `b`, after Gizlet OS's A/B swap.
    pub fn label(&self, b: Button) -> &'static str {
        match (b, self.swap_ab) {
            (Button::A, false) | (Button::B, true) => "A",
            (Button::A, true) | (Button::B, false) => "B",
            (Button::X, _) => "X",
            (Button::Y, _) => "Y",
            (Button::L1, _) => "L1",
            (Button::R1, _) => "R1",
            (Button::Start, _) => "START",
            (Button::Select, _) => "SELECT",
            _ => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gizlet_device_input::{Pad, Raw};

    fn frame(config: &InputConfig, keys: &[&str], pad: Option<Pad>) -> Frame {
        let mut raw = Raw::default();
        for k in keys {
            raw.set_key(k);
        }
        raw.pads.extend(pad);
        Frame { mapped: config.resolve(&raw), ..Frame::default() }
    }

    #[test]
    fn custom_mapping_and_swap_ab_work() {
        let config =
            InputConfig::parse(r#"{"version":1,"keyboard":{"a":["Space","Enter"],"b":["Backspace","KeyJ","KeyK"]}}"#)
                .unwrap();
        let mut c = Controls::with_config(config.clone(), false);
        c.update(&frame(&config, &["KeyK"], None), 1.0 / 60.0);
        assert!(c.pressed(Button::B) && !c.pressed(Button::A));

        let mut def = InputConfig::default();
        def.swap_ab(true);
        let mut c2 = Controls::with_config(def.clone(), true);
        let mut east = Pad::default();
        east.buttons[device::position_index("east").unwrap()] = true;
        c2.update(&frame(&def, &[], Some(east)), 1.0 / 60.0);
        assert!(c2.pressed(Button::B));
        assert_eq!(c2.label(Button::B), "A");
    }

    #[test]
    fn reserved_keys_do_not_fire() {
        let config = InputConfig::default();
        let mut c = Controls::with_config(config.clone(), false);
        c.update(&frame(&config, &["Escape", "Tab"], None), 1.0 / 60.0);
        assert!(!c.pressed(Button::Start) && !c.pressed(Button::Select) && !c.pressed(Button::B));
    }

    #[test]
    fn held_directions_repeat() {
        let config = InputConfig::default();
        let mut c = Controls::with_config(config.clone(), false);
        let down = frame(&config, &["ArrowDown"], None);
        c.update(&down, 1.0 / 60.0);
        assert!(c.nav(Button::Down));
        let mut repeats = 0;
        for _ in 0..60 {
            c.update(&down, 1.0 / 60.0);
            repeats += c.nav(Button::Down) as u32;
        }
        assert!((4..=7).contains(&repeats), "{repeats}");
    }
}
