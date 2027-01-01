//! What the machine can still give a model, read before memory is taken.
//!
//! On an integrated AMD GPU everything lives in system memory, except that page tables come
//! from a small fixed part of it (VRAM, often 512 MiB or 1 GiB) and from nowhere else. When
//! that part is full the kernel cannot enter a new buffer into the tables. It says so in its
//! log only: the allocation succeeds, and the next submission can lose the device. So the room is
//! read before buffers are made, and a start that does not fit ends with a sentence instead.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{Error, Result};

/// Distance to the end of the memory of the device a load keeps.
pub const DEVICE_MARGIN: u64 = 4_000_000_000;
/// Memory that stays available to the rest of the machine.
pub const HOST_MARGIN: u64 = 16_000_000_000;
/// Free fixed memory a load starts with, and again before the working buffers.
pub const TABLES_AT_START: u64 = 256 << 20;
/// Free fixed memory below which no further large buffer is made.
pub const TABLES_AT_LEAST: u64 = 64 << 20;
/// Buffers from this size on are checked one by one.
pub const LARGE_BUFFER: u64 = 1 << 20;
/// Longest wait for the memory of a process that has just ended.
pub const WAIT: Duration = Duration::from_secs(60);

/// Free bytes; `None` where the system does not tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Room {
    /// System memory available without swapping.
    pub host: Option<u64>,
    /// System memory the GPU may still map (GTT).
    pub mapped: Option<u64>,
    /// The fixed part of the GPU (VRAM), where page tables live.
    pub fixed: Option<u64>,
}

/// What the system says about its memory, as `/proc/meminfo` has it; `None` where there is no
/// such file. The only place that reads it: under [`crate::null_driver`] the answer is
/// [`crate::null_driver::FREE_MEMORY`], whatever the machine has.
pub fn meminfo() -> Option<String> {
    let file = PathBuf::from("/proc/meminfo");
    // Tests put a small machine here; a released program does not look.
    #[cfg(debug_assertions)]
    let file = std::env::var_os("MOE_TEST_MEMINFO").map_or(file, PathBuf::from);
    meminfo_of(crate::null_driver::enabled(), &file)
}

fn meminfo_of(nothing_computes: bool, file: &Path) -> Option<String> {
    if nothing_computes {
        let kib = crate::null_driver::FREE_MEMORY / 1024;
        return Some(format!("MemTotal: {kib} kB\nMemAvailable: {kib} kB\n"));
    }
    std::fs::read_to_string(file).ok()
}

/// Where the numbers of one card are read.
#[derive(Debug, Clone)]
pub struct Source {
    card: PathBuf,
}

impl Source {
    /// The card at a PCI address, if its driver reports its memory.
    pub(crate) fn of_card(domain: u32, bus: u32, device: u32, function: u32) -> Option<Source> {
        if crate::null_driver::enabled() {
            return None;
        }
        Self::at(
            &Path::new("/sys/bus/pci/devices")
                .join(format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}")),
        )
    }

    fn at(card: &Path) -> Option<Source> {
        let s = Source { card: card.into() };
        s.fixed().is_some().then_some(s)
    }

    fn free(&self, what: &str) -> Option<u64> {
        let read = |k: &str| -> Option<u64> {
            let path = self.card.join(format!("mem_info_{what}_{k}"));
            std::fs::read_to_string(path).ok()?.trim().parse().ok()
        };
        Some(read("total")?.saturating_sub(read("used")?))
    }

    /// Free bytes of the fixed part.
    pub fn fixed(&self) -> Option<u64> {
        self.free("vram")
    }

    /// All numbers now.
    pub fn room(&self) -> Room {
        self.room_with(meminfo())
    }

    fn room_with(&self, host: Option<String>) -> Room {
        Room {
            host: host.and_then(|text| for_buffers(&text)),
            mapped: self.free("gtt"),
            fixed: self.fixed(),
        }
    }
}

/// Bytes of system memory new buffers of the device can take, from the text of `/proc/meminfo`.
/// Freed graphics memory the kernel keeps for the next buffer (`GPUReclaim`, where it has that
/// line) is not in `MemAvailable`, but new buffers are made from it first.
pub fn for_buffers(meminfo: &str) -> Option<u64> {
    let kib = |name: &str| -> Option<u64> {
        let line = meminfo.lines().find_map(|l| l.strip_prefix(name))?;
        line.trim().strip_suffix("kB")?.trim().parse().ok()
    };
    Some((kib("MemAvailable:")? + kib("GPUReclaim:").unwrap_or(0)) * 1024)
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

/// Why `need` more bytes must not be taken, in words for the user. `host_margin`: system memory
/// that has to be left then, [`HOST_MARGIN`] or more.
pub fn refusal(room: Room, need: u64, host_margin: u64) -> Option<String> {
    let short = |have: Option<u64>, least: u64| have.filter(|&h| h < least);
    if let Some(have) = short(room.fixed, TABLES_AT_START) {
        return Some(format!(
            "only {} MB of the fixed GPU memory are free, {} MB are needed for page tables",
            have / 1_000_000,
            TABLES_AT_START / 1_000_000
        ));
    }
    if let Some(have) = short(room.mapped, need + DEVICE_MARGIN) {
        return Some(format!(
            "the GPU can take {:.1} GB more, {:.1} GB are needed ({:.1} GB of them stay free)",
            gb(have),
            gb(need + DEVICE_MARGIN),
            gb(DEVICE_MARGIN)
        ));
    }
    if let Some(have) = short(room.host, need.saturating_add(host_margin)) {
        return Some(format!(
            "{:.1} GB of system memory are available, {:.1} GB are needed ({:.1} GB of them for the rest of the system)",
            gb(have),
            gb(need.saturating_add(host_margin)),
            gb(host_margin)
        ));
    }
    None
}

/// Waits until `need` bytes fit: a process that ended gives its memory back with a delay.
pub(crate) fn wait_for(
    mut room: impl FnMut() -> Room,
    (need, host_margin): (u64, u64),
    longest: Duration,
    mut pause: impl FnMut(Duration),
) -> Result<()> {
    const STEP: Duration = Duration::from_millis(500);
    let mut waited = Duration::ZERO;
    loop {
        let Some(why) = refusal(room(), need, host_margin) else {
            return Ok(());
        };
        if waited >= longest {
            return Err(Error::Memory(format!(
                "not started: {why}. No model computation has run. Close other programs that use the GPU or memory, or restart the machine, and try again"
            )));
        }
        if waited.is_zero() {
            eprintln!("waiting up to {} s for memory: {why}", longest.as_secs());
        }
        pause(STEP);
        waited += STEP;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREE: Room = Room {
        host: Some(105_900_000_000),
        mapped: Some(116_400_000_000),
        fixed: Some(918_800_000),
    };
    const NEED: u64 = 72_634_510_344;

    #[test]
    fn each_kind_of_memory_can_refuse() {
        assert_eq!(refusal(FREE, NEED, HOST_MARGIN), None);
        // Enough of everything but the fixed part.
        let full = Room {
            fixed: Some(8_000_000),
            ..FREE
        };
        assert!(
            refusal(full, 0, HOST_MARGIN)
                .unwrap()
                .contains("only 8 MB of the fixed")
        );
        let held = Room {
            mapped: Some(NEED + DEVICE_MARGIN - 1),
            ..FREE
        };
        assert!(
            refusal(held, NEED, HOST_MARGIN)
                .unwrap()
                .contains("76.6 GB are needed")
        );
        let busy = Room {
            host: Some(NEED + HOST_MARGIN - 1),
            ..FREE
        };
        assert!(
            refusal(busy, NEED, HOST_MARGIN)
                .unwrap()
                .contains("system memory")
        );
        // Somebody wants more to stay free: the start says so, not the first conversation.
        let more = FREE.host.unwrap() - NEED;
        assert_eq!(refusal(FREE, NEED, more), None);
        assert!(refusal(FREE, NEED, more + 1).is_some());
        // A system that tells nothing is not refused.
        assert_eq!(refusal(Room::default(), NEED, HOST_MARGIN), None);
    }

    #[test]
    fn a_start_waits_for_memory_that_comes_back() {
        let held = Room {
            mapped: Some(43_000_000_000),
            ..FREE
        };
        let mut reads = 0;
        let mut slept = Duration::ZERO;
        let room = || {
            reads += 1;
            if reads < 6 { held } else { FREE }
        };
        wait_for(room, (NEED, HOST_MARGIN), WAIT, |d| slept += d).unwrap();
        assert_eq!((reads, slept), (6, Duration::from_millis(2500)));
        let mut slept = Duration::ZERO;
        let e = wait_for(|| held, (NEED, HOST_MARGIN), WAIT, |d| slept += d).unwrap_err();
        assert_eq!(slept, WAIT);
        assert!(
            e.to_string()
                .starts_with("not started: the GPU can take 43.0 GB more")
        );
        assert!(!e.is_device_lost());
    }

    #[test]
    fn memory_kept_for_the_next_buffer_counts() {
        let text = "MemAvailable:   90 kB\nGPUActive: 7 kB\nGPUReclaim:   27 kB\n";
        assert_eq!(for_buffers(text), Some(117 * 1024));
        assert_eq!(for_buffers("MemAvailable: 90 kB\n"), Some(90 * 1024));
        assert_eq!(for_buffers("GPUReclaim: 27 kB\n"), None);
    }

    /// A device that computes is judged by its machine, one that does not never is.
    #[test]
    fn only_a_driver_that_computes_asks_the_machine() {
        let file = std::env::temp_dir().join(format!("moe-meminfo-{}", std::process::id()));
        std::fs::write(&file, "MemTotal: 1024 kB\nMemAvailable: 1024 kB\n").unwrap();
        let free = |nothing_computes| for_buffers(&meminfo_of(nothing_computes, &file).unwrap());
        assert_eq!(free(false), Some(1 << 20));
        assert_eq!(free(true), Some(crate::null_driver::FREE_MEMORY));
        std::fs::remove_file(&file).unwrap();
        assert_eq!(meminfo_of(false, &file), None);
    }

    #[test]
    fn the_numbers_of_a_card_are_read() {
        let dir = std::env::temp_dir().join(format!("moe-headroom-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        let host = Some("MemTotal: 9 kB\nMemAvailable:   2000 kB\n".to_owned());
        assert!(Source::at(&dir).is_none());
        put("mem_info_vram_total", "1073741824\n");
        put("mem_info_vram_used", "154935296\n");
        put("mem_info_gtt_total", "1000\n");
        put("mem_info_gtt_used", "400\n");
        let room = Source::at(&dir).unwrap().room_with(host);
        std::fs::remove_dir_all(&dir).unwrap();
        let want = Room {
            host: Some(2_048_000),
            mapped: Some(600),
            fixed: Some(918_806_528),
        };
        assert_eq!(room, want);
    }
}
