//! Describes the class of this machine without identifying the machine.
//!
//! Sources are listed next to every value so that `--dry-run` can show where each value
//! comes from. Never read: host name, user name, addresses, serial numbers, identifiers,
//! environment variables, the process list.

use std::process::Command;
use std::time::Duration;

use serde_json::{Map, Value, json};

/// One captured value and where it came from.
#[derive(Debug, Clone)]
pub struct Captured {
    /// Position in the result file, for example `hardware.cpu.model`.
    pub field: &'static str,
    /// The value as it would be written.
    pub value: String,
    /// The source that was read.
    pub source: &'static str,
}

/// What was captured about the machine.
#[derive(Debug, Clone, Default)]
pub struct MachineInfo {
    /// The `hardware` object of the result format, without `class_id`.
    pub hardware: Map<String, Value>,
    /// The `software` object of the result format.
    pub software: Map<String, Value>,
    /// Base processor load in percent, measured before the session.
    pub idle_cpu_pct: f64,
    /// Every value with its source.
    pub captured: Vec<Captured>,
}

/// Options of the capture.
#[derive(Debug, Clone, Copy)]
pub struct CaptureOptions {
    /// Leave out the product or board model name.
    pub no_board: bool,
    /// How long the base load is observed (Linux; macOS reads the one-minute load average).
    pub idle_window: Duration,
}

/// Restricts a string to the character set of product names in the result format.
#[must_use]
pub fn clean_name(text: &str) -> String {
    let mapped: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || " ._+()/-".contains(c) {
                c
            } else {
                ' '
            }
        })
        .collect();
    let joined = mapped.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = joined.trim_start_matches(|c: char| !c.is_ascii_alphanumeric());
    trimmed
        .chars()
        .take(80)
        .collect::<String>()
        .trim_end()
        .to_owned()
}

/// Turns a string into a lower-case identifier of the result format.
#[must_use]
pub fn clean_slug(text: &str) -> String {
    let mapped: String = text
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '-'
            }
        })
        .collect();
    mapped
        .trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .chars()
        .take(64)
        .collect()
}

fn command(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_owned())
    }
}

fn read(path: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_owned())
    }
}

struct Builder {
    info: MachineInfo,
}

impl Builder {
    fn note(&mut self, field: &'static str, value: &impl ToString, source: &'static str) {
        self.info.captured.push(Captured {
            field,
            value: value.to_string(),
            source,
        });
    }
}

/// Captures the machine description for the current operating system.
#[must_use]
pub fn capture(options: CaptureOptions) -> MachineInfo {
    let mut builder = Builder {
        info: MachineInfo::default(),
    };
    if cfg!(target_os = "macos") {
        capture_macos(&mut builder, options);
    } else {
        capture_linux(&mut builder, options);
    }
    builder.info
}

fn vendor_of(model: &str) -> &'static str {
    let lower = model.to_lowercase();
    if lower.contains("amd") {
        "AMD"
    } else if lower.contains("intel") {
        "Intel"
    } else if lower.contains("apple") {
        "Apple"
    } else if lower.contains("qualcomm") || lower.contains("snapdragon") {
        "Qualcomm"
    } else {
        "unknown"
    }
}

fn round_gib(bytes: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    ((bytes + GIB / 2) / GIB).max(1)
}

fn capture_macos(builder: &mut Builder, options: CaptureOptions) {
    let sysctl = |name: &str| command("sysctl", &["-n", name]);
    let model = clean_name(&sysctl("machdep.cpu.brand_string").unwrap_or_else(|| "unknown".into()));
    let cores: u64 = sysctl("hw.physicalcpu")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let threads: u64 = sysctl("hw.logicalcpu")
        .and_then(|v| v.parse().ok())
        .unwrap_or(cores);
    let memory = round_gib(
        sysctl("hw.memsize")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
    );
    let vendor = vendor_of(&model);
    builder.note(
        "hardware.cpu.model",
        &model,
        "sysctl machdep.cpu.brand_string",
    );
    builder.note("hardware.cpu.cores", &cores, "sysctl hw.physicalcpu");
    builder.note("hardware.cpu.threads", &threads, "sysctl hw.logicalcpu");
    builder.note(
        "hardware.memory.total_gib",
        &memory,
        "sysctl hw.memsize, rounded to GiB",
    );
    builder.info.hardware.insert(
        "cpu".into(),
        json!({"vendor": vendor, "model": model, "cores": cores, "threads": threads}),
    );
    builder.info.hardware.insert(
        "memory".into(),
        json!({"total_gib": memory, "source": "detected"}),
    );
    if vendor == "Apple" {
        builder.note(
            "hardware.gpu.model",
            &model,
            "same chip as the processor (integrated)",
        );
        builder.info.hardware.insert(
            "gpu".into(),
            json!({"vendor": "Apple", "model": model, "shared": true}),
        );
    }
    if !options.no_board
        && let Some(board) = sysctl("hw.model")
            .map(|v| clean_name(&v))
            .filter(|v| !v.is_empty())
    {
        builder.note(
            "hardware.board",
            &board,
            "sysctl hw.model (model name, not a serial number)",
        );
        builder.info.hardware.insert("board".into(), json!(board));
    }
    let power = match command("pmset", &["-g", "batt"]) {
        Some(text) if text.contains("AC Power") => "ac",
        Some(text) if text.contains("Battery Power") => "battery",
        _ => "unknown",
    };
    builder.note(
        "hardware.power.source",
        &power,
        "pmset -g batt (first line only)",
    );
    builder
        .info
        .hardware
        .insert("power".into(), json!({"source": power}));

    let version = clean_name(&sysctl("kern.osproductversion").unwrap_or_else(|| "unknown".into()));
    let kernel = kernel_string(&sysctl("kern.osrelease").unwrap_or_default());
    builder.note(
        "software.os.version",
        &version,
        "sysctl kern.osproductversion",
    );
    builder.note(
        "software.kernel",
        &kernel,
        "sysctl kern.osrelease (never the node name)",
    );
    builder
        .info
        .software
        .insert("os".into(), json!({"name": "macOS", "version": version}));
    builder.info.software.insert("kernel".into(), json!(kernel));

    let load: f64 = sysctl("vm.loadavg")
        .and_then(|text| text.split_whitespace().find_map(|part| part.parse().ok()))
        .unwrap_or(0.0);
    #[allow(clippy::cast_precision_loss)]
    let idle = (load / threads.max(1) as f64 * 100.0).clamp(0.0, 100.0);
    builder.info.idle_cpu_pct = (idle * 10.0).round() / 10.0;
    builder.note(
        "conditions.idle_cpu_pct",
        &builder.info.idle_cpu_pct.to_string(),
        "sysctl vm.loadavg (one minute) per logical core",
    );
}

fn kernel_string(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || ".+_-".contains(*c))
        .take(64)
        .collect();
    if cleaned.is_empty() {
        "unknown".into()
    } else {
        cleaned
    }
}

fn cpu_times() -> Option<(u64, u64)> {
    let stat = read("/proc/stat")?;
    let line = stat.lines().next()?;
    let numbers: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    if numbers.len() < 5 {
        return None;
    }
    let idle = numbers[3] + numbers[4];
    Some((numbers.iter().take(8).sum(), idle))
}

fn capture_linux(builder: &mut Builder, options: CaptureOptions) {
    let cpuinfo = read("/proc/cpuinfo").unwrap_or_default();
    let field = |name: &str| {
        cpuinfo
            .lines()
            .find(|line| line.starts_with(name))
            .and_then(|line| line.split_once(':'))
            .map(|(_, value)| value.trim().to_owned())
    };
    let model = clean_name(&field("model name").unwrap_or_else(|| "unknown".into()));
    let threads = cpuinfo
        .lines()
        .filter(|line| line.starts_with("processor"))
        .count()
        .max(1) as u64;
    let cores: u64 = field("cpu cores")
        .and_then(|v| v.parse().ok())
        .unwrap_or(threads)
        .min(threads);
    let vendor = match field("vendor_id").as_deref() {
        Some("AuthenticAMD") => "AMD",
        Some("GenuineIntel") => "Intel",
        _ => vendor_of(&model),
    };
    builder.note("hardware.cpu.model", &model, "/proc/cpuinfo: model name");
    builder.note("hardware.cpu.cores", &cores, "/proc/cpuinfo: cpu cores");
    builder.note(
        "hardware.cpu.threads",
        &threads,
        "/proc/cpuinfo: processor entries",
    );
    builder.info.hardware.insert(
        "cpu".into(),
        json!({"vendor": vendor, "model": model, "cores": cores, "threads": threads}),
    );

    let kib: u64 = read("/proc/meminfo")
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("MemTotal:"))
                .and_then(|line| line.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0);
    let memory = round_gib(kib * 1024);
    builder.note(
        "hardware.memory.total_gib",
        &memory,
        "/proc/meminfo: MemTotal, rounded to GiB",
    );
    builder.info.hardware.insert(
        "memory".into(),
        json!({"total_gib": memory, "source": "detected"}),
    );

    let mut drivers = Vec::new();
    for card in 0..4 {
        let Some(uevent) = read(&format!("/sys/class/drm/card{card}/device/uevent")) else {
            continue;
        };
        let value = |key: &str| {
            uevent
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .map(|v| v.trim().to_owned())
        };
        let pci = value("PCI_ID=").unwrap_or_default();
        let gpu_vendor = match pci.split(':').next().unwrap_or("").to_lowercase().as_str() {
            "1002" => "AMD",
            "10de" => "NVIDIA",
            "8086" => "Intel",
            _ => "unknown",
        };
        let gpu_model = clean_name(&format!("PCI {}", pci.replace(':', " ")));
        let mut gpu = json!({"vendor": gpu_vendor, "model": gpu_model});
        if let Some(bytes) = read(&format!(
            "/sys/class/drm/card{card}/device/mem_info_vram_total"
        ))
        .and_then(|v| v.parse::<u64>().ok())
        {
            gpu["memory_mib"] = json!(bytes >> 20);
        }
        builder.note(
            "hardware.gpu.model",
            &gpu_model,
            "/sys/class/drm/card*/device/uevent: PCI_ID (vendor and device id)",
        );
        builder.info.hardware.insert("gpu".into(), gpu);
        if let Some(driver) = value("DRIVER=")
            .map(|v| clean_slug(&v))
            .filter(|v| !v.is_empty())
        {
            let version = read(&format!("/sys/module/{driver}/version"))
                .map_or_else(|| "in-kernel".to_owned(), |v| clean_name(&v));
            builder.note(
                "software.drivers",
                &format!("{driver} {version}"),
                "/sys/class/drm/card*/device/uevent: DRIVER, /sys/module/*/version",
            );
            drivers.push(json!({"name": driver, "version": version}));
        }
        break;
    }
    if !options.no_board
        && let Some(board) = read("/sys/class/dmi/id/product_name")
            .or_else(|| read("/sys/class/dmi/id/board_name"))
            .map(|v| clean_name(&v))
            .filter(|v| !v.is_empty())
    {
        builder.note(
            "hardware.board",
            &board,
            "/sys/class/dmi/id/product_name (model name, not a serial number)",
        );
        builder.info.hardware.insert("board".into(), json!(board));
    }
    let mut power = "unknown";
    for supply in ["AC", "AC0", "ACAD", "ADP0", "ADP1"] {
        match read(&format!("/sys/class/power_supply/{supply}/online")).as_deref() {
            Some("1") => power = "ac",
            Some("0") => power = "battery",
            _ => continue,
        }
        break;
    }
    let mut power_object = json!({"source": power});
    if let Some(profile) = read("/sys/firmware/acpi/platform_profile")
        .map(|v| clean_slug(&v))
        .filter(|v| !v.is_empty())
    {
        builder.note(
            "hardware.power.profile",
            &profile,
            "/sys/firmware/acpi/platform_profile",
        );
        power_object["profile"] = json!(profile);
    }
    builder.note(
        "hardware.power.source",
        &power,
        "/sys/class/power_supply/*/online",
    );
    builder.info.hardware.insert("power".into(), power_object);

    let os_release = read("/etc/os-release").unwrap_or_default();
    let os_field = |key: &str| {
        os_release
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .map(|v| clean_name(v.trim_matches('"')))
            .filter(|v| !v.is_empty())
    };
    let os_name = os_field("NAME=").unwrap_or_else(|| "Linux".into());
    let os_version = os_field("VERSION_ID=").unwrap_or_else(|| "unknown".into());
    let kernel = kernel_string(&read("/proc/sys/kernel/osrelease").unwrap_or_default());
    builder.note(
        "software.os",
        &format!("{os_name} {os_version}"),
        "/etc/os-release: NAME, VERSION_ID",
    );
    builder.note(
        "software.kernel",
        &kernel,
        "/proc/sys/kernel/osrelease (never the node name)",
    );
    builder
        .info
        .software
        .insert("os".into(), json!({"name": os_name, "version": os_version}));
    builder.info.software.insert("kernel".into(), json!(kernel));
    if !drivers.is_empty() {
        builder
            .info
            .software
            .insert("drivers".into(), Value::Array(drivers));
    }
    if let Some(governor) = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .map(|v| clean_slug(&v))
        .filter(|v| !v.is_empty())
    {
        builder.note(
            "software.governor",
            &governor,
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
        );
        builder
            .info
            .software
            .insert("governor".into(), json!(governor));
    }

    if let Some((total_a, idle_a)) = cpu_times() {
        std::thread::sleep(options.idle_window.max(Duration::from_millis(200)));
        if let Some((total_b, idle_b)) = cpu_times() {
            let total = total_b.saturating_sub(total_a).max(1);
            let idle = idle_b.saturating_sub(idle_a).min(total);
            #[allow(clippy::cast_precision_loss)]
            let busy = (total - idle) as f64 / total as f64 * 100.0;
            builder.info.idle_cpu_pct = (busy * 10.0).round() / 10.0;
        }
    }
    builder.note(
        "conditions.idle_cpu_pct",
        &builder.info.idle_cpu_pct.to_string(),
        "/proc/stat: first line, two samples",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_restricted_to_the_schema_character_set() {
        assert_eq!(
            clean_name("Intel(R) Core(TM) i7 CPU @ 2.80GHz"),
            "Intel(R) Core(TM) i7 CPU 2.80GHz"
        );
        assert_eq!(clean_name("  \"Mac16,5\"\n"), "Mac16 5");
        assert_eq!(clean_slug("Balanced Performance!"), "balanced-performance");
        assert_eq!(kernel_string("6.14.0-37-generic #1"), "6.14.0-37-generic1");
        assert_eq!(round_gib(137_438_953_472), 128);
    }

    #[test]
    fn capture_yields_the_mandatory_fields() {
        let info = capture(CaptureOptions {
            no_board: true,
            idle_window: Duration::from_millis(200),
        });
        assert!(info.hardware.contains_key("cpu"));
        assert!(info.hardware.contains_key("memory"));
        assert!(info.hardware.contains_key("power"));
        assert!(!info.hardware.contains_key("board"));
        assert!(info.software.contains_key("os"));
        assert!(info.software.contains_key("kernel"));
        assert!((0.0..=100.0).contains(&info.idle_cpu_pct));
        assert!(!info.captured.is_empty());
    }
}
