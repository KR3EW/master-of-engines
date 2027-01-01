//! The file `moe tune` leaves for `moe serve --tuned`: which switches were faster on this machine.
//!
//! It holds for one device, driver, version of this program and power setting, and lies beside
//! the other files this program keeps for itself. A server never uses it unasked, and one that
//! does not fit is left alone with a line that says why.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::tune_rules::{self as rules, Set};

const FORMAT: u32 = 1;

/// What the results hold for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Key {
    pub device: String,
    /// Name and version.
    pub driver: String,
    /// Which build of it ([`moe_vk::drivers::Driver::build`]). Files of 0.2.2 do not say it.
    #[serde(default)]
    pub driver_build: Option<String>,
    /// Version, and the beginning of the digest of the list of kernels.
    pub program: String,
    pub power: String,
}

impl Key {
    /// The key of this machine. Asks the driver, but opens no device.
    pub fn here() -> Result<Key, String> {
        let c = moe_vk::device::in_use().map_err(|e| format!("the driver cannot be read: {e}"))?;
        Ok(Key::of(c.device_name.clone(), c.driver()))
    }

    fn of(device: String, driver: moe_vk::drivers::Driver) -> Key {
        Key {
            device,
            driver: format!("{} {}", driver.name, driver.info),
            driver_build: Some(driver.build),
            program: program(),
            power: power(Path::new("/sys")),
        }
    }

    /// A key for tests: they run without a driver.
    #[cfg(test)]
    pub fn sample() -> Key {
        let id = &moe_vk::device::WALK_DEVICES[0];
        let driver = moe_vk::drivers::Driver {
            name: id.driver_name.into(),
            info: id.driver_info.into(),
            build: "00aa".into(),
        };
        Key::of(id.device_name.into(), driver)
    }

    fn file(&self) -> String {
        let text = serde_json::to_string(self).unwrap_or_default();
        let digest = moe_pack::Digest::of(text.as_bytes()).to_string();
        format!("tuned-{}.json", &digest[..16])
    }

    /// The first part that is another one.
    fn differs(&self, other: &Key) -> Option<String> {
        let build = |k: &Key| k.driver_build.clone().unwrap_or_else(|| "not named".into());
        let parts = [
            ("device", &self.device, &other.device),
            ("driver", &self.driver, &other.driver),
            ("build of the driver", &build(self), &build(other)),
            ("version of moe", &self.program, &other.program),
            ("power setting", &self.power, &other.power),
        ];
        let (name, now, then) = parts.into_iter().find(|(_, a, b)| a != b)?;
        Some(format!("another {name}: `{then}` then, `{now}` now"))
    }
}

/// Something has changed since the measurement.
fn again(why: String) -> String {
    format!("{why}; measure again with `moe tune`")
}

fn program() -> String {
    let kernels = moe_pack::Digest::of(crate::profile::KEYS.as_bytes()).to_string();
    format!("{} kernels {}", env!("CARGO_PKG_VERSION"), &kernels[..12])
}

/// The directory of the first AMD graphics device under hwmon.
pub fn sensors(sys: &Path) -> Option<PathBuf> {
    let list = std::fs::read_dir(sys.join("class/hwmon")).ok()?;
    let mut dirs: Vec<PathBuf> = list.flatten().map(|e| e.path()).collect();
    dirs.sort();
    let name = |d: &PathBuf| std::fs::read_to_string(d.join("name")).unwrap_or_default();
    dirs.into_iter().find(|d| name(d).trim() == "amdgpu")
}

pub fn number(file: &Path) -> Option<f64> {
    std::fs::read_to_string(file).ok()?.trim().parse().ok()
}

/// The power profile of the machine and the limit of the graphics device, as far as they can be
/// read.
fn power(sys: &Path) -> String {
    let profile = std::fs::read_to_string(sys.join("firmware/acpi/platform_profile"));
    let profile = profile.map_or("unknown".to_owned(), |p| p.trim().to_owned());
    match sensors(sys).and_then(|d| number(&d.join("power1_cap"))) {
        Some(limit) => format!("{profile}, limit {:.0} W", limit / 1e6),
        None => profile,
    }
}

/// The power setting now, as in [`Key::power`].
pub fn power_now() -> String {
    power(Path::new("/sys"))
}

/// What was found for one number of users.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Found {
    /// The switches that are on together.
    pub switches: Vec<String>,
    /// Where each is set, for people.
    pub settings: BTreeMap<String, Value>,
    /// All of them against none.
    pub together: Value,
    /// Every switch: its verdict and what was measured.
    pub measured: BTreeMap<String, Value>,
    /// Median power and clock while measuring.
    pub watts: Option<f64>,
    pub clock_mhz: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tuned {
    pub format: u32,
    pub about: String,
    pub key: Key,
    /// Kernels that only a device can check: `passed`, or what was wrong.
    pub checks: BTreeMap<String, String>,
    /// By number of users.
    pub users: BTreeMap<u32, Found>,
}

/// Name of the check that `--accuracy close` needs.
pub const FP8_WAVES: &str = "fp8_products_by_waves";
pub const MATRIX: &str = "matrix_instruction";
pub const PASSED: &str = "passed";

impl Tuned {
    pub fn new(key: Key) -> Tuned {
        Tuned {
            format: FORMAT,
            about: "Made by `moe tune`; used by `moe serve --tuned`. Safe to delete.".into(),
            key,
            checks: BTreeMap::new(),
            users: BTreeMap::new(),
        }
    }

    pub fn path(dir: &Path, key: &Key) -> PathBuf {
        dir.join(key.file())
    }

    fn open(file: &Path) -> Result<Tuned, String> {
        let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
        let t: Tuned = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if t.format != FORMAT {
            return Err(format!("format {} instead of {FORMAT}", t.format));
        }
        let unknown = |n: &&String| rules::find(n).is_none();
        if let Some(name) = t.users.values().flat_map(|f| &f.switches).find(unknown) {
            return Err(format!("unknown switch `{name}`"));
        }
        Ok(t)
    }

    /// The file for this key, or why there is none.
    pub fn find(dir: &Path, key: &Key) -> Result<Tuned, String> {
        let file = Tuned::path(dir, key);
        if file.is_file() {
            let t = Tuned::open(&file).map_err(|e| format!("the file cannot be used: {e}"))?;
            return match key.differs(&t.key) {
                None => Ok(t),
                Some(why) => Err(again(why)),
            };
        }
        // One for something else says what has changed.
        Err(Tuned::all(dir)
            .into_iter()
            .next()
            .and_then(|t| key.differs(&t.key))
            .map(again)
            .unwrap_or_else(|| "nothing was measured on this machine yet".into()))
    }

    /// Every file that can be read, the latest first.
    fn all(dir: &Path) -> Vec<Tuned> {
        let list = std::fs::read_dir(dir).into_iter().flatten().flatten();
        let mut files: Vec<PathBuf> = list
            .map(|e| e.path())
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                name.starts_with("tuned-") && name.ends_with(".json")
            })
            .collect();
        files.sort_by_key(|p| p.metadata().and_then(|m| m.modified()).ok());
        let files = files.iter().rev();
        files.filter_map(|p| Tuned::open(p).ok()).collect()
    }

    pub fn save(&self, dir: &Path) -> Result<PathBuf, String> {
        let file = Tuned::path(dir, &self.key);
        write(
            &file,
            &serde_json::to_string_pretty(self).map_err(|e| e.to_string())?,
        )?;
        Ok(file)
    }

    /// The switches for a server with this many users: only a set that was measured with them.
    fn switches(&self, users: u32) -> Result<&[String], String> {
        let found = self.users.get(&users);
        found.map(|f| &f.switches[..]).ok_or_else(|| {
            format!("nothing was measured for {users} users yet: moe tune --users {users}")
        })
    }

    /// For an issue in the repository, if somebody wants to share it. Nothing sends it.
    pub fn text_to_share(&self) -> String {
        let mut out = format!(
            "### moe tune\n\n- Device: {}\n- Driver: {}, build {}\n- moe: {}\n- Power setting: {}\n",
            self.key.device,
            self.key.driver,
            self.key.driver_build.as_deref().unwrap_or("not named"),
            self.key.program,
            self.key.power
        );
        for (name, result) in &self.checks {
            // Only what happened: the details of an error may name a directory.
            let result = result.split(':').next().unwrap_or_default();
            out += &format!("- Check `{name}`: {result}\n");
        }
        for (users, f) in &self.users {
            let number = |v: Option<f64>, unit| {
                v.map_or("not readable".into(), |v| format!("{v:.0} {unit}"))
            };
            out += &format!(
                "\n**{users} user{}**, {} and {} while measuring\n\n| Switch | Verdict | Gain |\n|---|---|---|\n",
                if *users == 1 { "" } else { "s" },
                number(f.watts, "W"),
                number(f.clock_mhz, "MHz"),
            );
            for (name, m) in &f.measured {
                let gains: Vec<String> = m["gains"]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(k, v)| {
                        format!("{k} {:+.1} %", v["gain_percent"].as_f64().unwrap_or(0.0))
                    })
                    .collect();
                let verdict = m["verdict"].as_str().unwrap_or_default();
                out += &format!("| `{name}` | {verdict} | {} |\n", gains.join(", "));
            }
            let on = if f.switches.is_empty() {
                "none".to_owned()
            } else {
                f.switches.join(", ")
            };
            out += &format!("\nOn together: {on}\n");
            for (k, v) in f.together.as_object().into_iter().flatten() {
                out += &format!(
                    "- {k}: {:+.1} %\n",
                    v["gain_percent"].as_f64().unwrap_or(0.0)
                );
            }
        }
        out
    }
}

/// Not in tests: they write thousands of files.
const TO_THE_DISK: bool = !cfg!(test);

/// A file as a whole or not at all, readable by its owner's programs only as others here are.
///
/// It is on the disk when this returns. A switch may take the whole machine down with it, and the
/// note that says which one it was is written just before.
pub fn write(file: &Path, text: &str) -> Result<(), String> {
    let io = |e: std::io::Error| format!("{}: {e}", file.display());
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let new = file.with_extension("new");
    std::fs::write(&new, format!("{}\n", text.trim_end())).map_err(io)?;
    if TO_THE_DISK {
        let written = std::fs::OpenOptions::new().write(true).open(&new);
        written.and_then(|f| f.sync_all()).map_err(io)?;
    }
    std::fs::rename(&new, file).map_err(io)?;
    // The new name as well. Some file systems cannot do that for a directory.
    if let Some(dir) = file.parent().filter(|_| TO_THE_DISK)
        && let Ok(dir) = std::fs::File::open(dir)
    {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Where the switches are set, for the file.
pub fn settings(names: &[&str]) -> BTreeMap<String, Value> {
    let mut plain = json!({"prefill": {}, "write": {"fast": {}}});
    rules::apply(&mut plain, names);
    let fast = |k: &str| (format!("write.fast.{k}"), plain["write"]["fast"][k].clone());
    let place = |n: &&str| match rules::find(n).map(|s| s.set) {
        None => Vec::new(),
        Some(Set::Prefill(k) | Set::PrefillRows(k, _)) => {
            vec![(format!("prefill.{k}"), plain["prefill"][k].clone())]
        }
        Some(Set::Write(k, _)) => vec![fast(k)],
        Some(Set::Writes(list)) => list.iter().map(|(k, _)| fast(k)).collect(),
        Some(Set::Top(k, _)) => vec![(k.to_owned(), plain[k].clone())],
        Some(Set::Option(k, v)) => vec![(format!("--{}", k.replace('_', "-")), v.into())],
    };
    names.iter().flat_map(place).collect()
}

/// For `moe serve --tuned`: puts the profile and the options into the arguments. What was used,
/// or why nothing was, for the log.
pub fn use_in(args: &mut crate::serve::Args) -> Result<Value, String> {
    use_from(args, crate::model::own_cache_dir(), Key::here())
}

fn use_from(
    args: &mut crate::serve::Args,
    dir: Result<PathBuf, String>,
    key: Result<Key, String>,
) -> Result<Value, String> {
    let backend = &args.backend;
    if backend.device_profile.as_deref() != Some(crate::profile::NAME) {
        return Err(format!(
            "--tuned goes with --device-profile {}: it changes switches of that profile",
            crate::profile::NAME
        ));
    }
    let not = |why: String| json!({"event": "tuned", "used": false, "reason": why});
    if backend.accuracy == Some(crate::calibrate::Accuracy::Close) {
        return Ok(not(
            "--accuracy close goes with the kernels of the profile only".into(),
        ));
    }
    let found = dir.and_then(|dir| Tuned::find(&dir, &key?));
    let users = backend.users.unwrap_or(1);
    let chosen = found.and_then(|t| t.switches(users).map(<[String]>::to_vec));
    let names = match chosen {
        Ok(names) => names,
        Err(why) => return Ok(not(why)),
    };
    let list: Vec<&'static str> = names
        .iter()
        .filter_map(|n| rules::find(n))
        .map(|s| s.name)
        .collect();
    let mut profile = crate::profile::preset()?;
    rules::apply(&mut profile, &list);
    args.backend.tuned = Some(profile.to_string());
    let stay = args.take_options(&list);
    Ok(json!({"event": "tuned", "used": true, "switches": names,
        "command_line_wins": stay}))
}

/// Refuses `--accuracy close` where its kernels gave wrong numbers on this machine.
pub fn allow_close() -> Result<(), String> {
    close_in(&crate::model::own_cache_dir()?, Key::here().ok().as_ref())
}

/// A measurement for exactly this key decides. Without one, wrong numbers with any driver and any
/// version of this program lock it: that another one does better has to be measured first.
fn close_in(dir: &Path, key: Option<&Key>) -> Result<(), String> {
    let result = |t: &Tuned| t.checks.get(FP8_WAVES).cloned();
    let here = key.and_then(|k| Tuned::find(dir, k).ok());
    let result = here.as_ref().and_then(result).or_else(|| {
        let same = |t: &Tuned| key.is_none_or(|k| k.device == t.key.device);
        let old = Tuned::all(dir).into_iter().filter(same);
        old.filter_map(|t| result(&t)).find(|r| r != PASSED)
    });
    match result {
        Some(result) if result != PASSED => Err(format!(
            "--accuracy close is locked on this machine: `moe tune` found wrong numbers from its \
             kernels ({result}). Run `moe tune` to check them again, or start without --accuracy close"
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("moe-tuned-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn sample() -> Tuned {
        let mut t = Tuned::new(Key::sample());
        let found = |names: &[&str]| Found {
            switches: names.iter().map(|n| (*n).to_owned()).collect(),
            settings: settings(names),
            ..Found::default()
        };
        t.users.insert(1, found(&["gdp_beside", "join"]));
        t.users.insert(4, found(&["pass_rule"]));
        t
    }

    #[test]
    fn a_file_for_something_else_is_left_alone() {
        let d = dir("key");
        let t = sample();
        assert!(Tuned::find(&d, &t.key).unwrap_err().contains("yet"));
        t.save(&d).unwrap();
        assert_eq!(Tuned::find(&d, &t.key).unwrap(), t);
        for (part, change) in [
            ("device", (|k| k.device = "x".into()) as fn(&mut Key)),
            ("driver", |k| k.driver = "x".into()),
            ("build of the driver", |k| k.driver_build = Some("x".into())),
            ("version of moe", |k| k.program = "x".into()),
            ("power setting", |k| k.power = "x".into()),
        ] {
            let mut key = t.key.clone();
            change(&mut key);
            let why = Tuned::find(&d, &key).unwrap_err();
            assert!(why.contains(part) && why.contains("`x` now"), "{why}");
            assert!(why.ends_with("measure again with `moe tune`"), "{why}");
        }
        std::fs::write(Tuned::path(&d, &t.key), "{}").unwrap();
        assert!(
            Tuned::find(&d, &t.key)
                .unwrap_err()
                .contains("cannot be used")
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Files of 0.2.2 name the version of the driver, but not its build: like another driver.
    #[test]
    fn a_file_that_does_not_name_the_build_is_not_used() {
        let d = dir("build");
        let mut t = sample();
        t.key.driver_build = None;
        let mut old = serde_json::to_value(&t).unwrap();
        old["key"].as_object_mut().unwrap().remove("driver_build");
        write(&d.join("tuned-0123456789abcdef.json"), &old.to_string()).unwrap();
        let why = Tuned::find(&d, &Key::sample()).unwrap_err();
        assert_eq!(
            why,
            "another build of the driver: `not named` then, `00aa` now; measure again with `moe tune`"
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Wrong numbers are not forgotten because the driver has changed since.
    #[test]
    fn close_stays_locked_until_it_is_measured_again() {
        let d = dir("close");
        let close = |key: Option<&Key>| close_in(&d, key);
        let here = Key::sample();
        assert_eq!(close(Some(&here)), Ok(()));
        let mut t = sample();
        t.checks.insert(FP8_WAVES.into(), "wrong".into());
        t.save(&d).unwrap();
        let mut next = here.clone();
        next.driver_build = Some("bb".into());
        for key in [Some(&here), Some(&next), None] {
            assert!(close(key).unwrap_err().contains("locked"));
        }
        let mut device = here.clone();
        device.device = "x".into();
        assert_eq!(close(Some(&device)), Ok(()));
        // Measured with the new one, and good there. The old one stays locked.
        let mut t = Tuned::new(next.clone());
        t.checks.insert(FP8_WAVES.into(), PASSED.into());
        t.save(&d).unwrap();
        assert_eq!(close(Some(&next)), Ok(()));
        assert!(close(Some(&here)).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Nor because there is another version of this program now.
    #[test]
    fn close_stays_locked_after_an_update() {
        let d = dir("close-update");
        let close = |key: Option<&Key>| close_in(&d, key);
        let mut here = Key::sample();
        here.program = program();
        let mut before = here.clone();
        before.program = "a version before".into();
        let mut t = Tuned::new(before);
        t.checks.insert(FP8_WAVES.into(), "wrong".into());
        t.save(&d).unwrap();
        for key in [Some(&here), None] {
            assert!(close(key).unwrap_err().contains("locked"));
        }
        let mut t = Tuned::new(here.clone());
        t.checks.insert(FP8_WAVES.into(), PASSED.into());
        t.save(&d).unwrap();
        assert_eq!(close(Some(&here)), Ok(()));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn users_get_what_was_measured_for_them() {
        let t = sample();
        assert_eq!(t.switches(1).unwrap(), ["gdp_beside", "join"]);
        assert_eq!(t.switches(4).unwrap(), ["pass_rule"]);
        assert!(t.switches(8).unwrap_err().contains("--users 8"));
    }

    #[derive(clap::Parser)]
    struct Line {
        #[command(flatten)]
        serve: crate::serve::Args,
    }

    /// From the file to the profile and the options of the server, and the reasons against it.
    #[test]
    fn a_server_gets_what_the_file_says() {
        use clap::Parser as _;
        let d = dir("serve");
        let t = sample();
        t.save(&d).unwrap();
        let go = |more: &str, key: Result<&Key, &str>| {
            let key = key.cloned().map_err(str::to_owned);
            let line = format!("moe --model m --tuned {more}");
            let mut args = Line::try_parse_from(line.split(' ')).unwrap().serve;
            let said = use_from(&mut args, Ok(d.clone()), key);
            said.map(|v| {
                let mut b = args.backend.clone();
                b.resolve_profile().unwrap();
                (v, b.tuned.is_some(), b.profile.unwrap())
            })
        };
        let named = "--device-profile radeon-8060s";
        let (said, used, profile) = go(named, Ok(&t.key)).unwrap();
        assert!(said["used"] == true && used && profile.join, "{said}");
        // With other users only what was measured with them.
        let (said, used, profile) = go(&format!("{named} --users 4"), Ok(&t.key)).unwrap();
        assert!(said["used"] == true && used && !profile.join, "{said}");
        assert_eq!(said["command_line_wins"], json!([]));
        let own = format!("{named} --users 4 --pass-rule count");
        let (said, ..) = go(&own, Ok(&t.key)).unwrap();
        assert_eq!(said["command_line_wins"], json!(["pass_rule"]));
        let mut other = t.key.clone();
        other.driver = "x".into();
        for (more, key, why) in [
            (" --users 8", Ok(&t.key), "--users 8"),
            (" --accuracy close", Ok(&t.key), "--accuracy close"),
            ("", Ok(&other), "another driver"),
            ("", Err("no driver"), "no driver"),
        ] {
            let (said, used, profile) = go(&format!("{named}{more}"), key).unwrap();
            assert!(said["used"] == false && !used && !profile.join, "{said}");
            assert!(said["reason"].as_str().unwrap().contains(why), "{said}");
        }
        assert!(
            go("--users 1", Ok(&t.key))
                .unwrap_err()
                .contains("--device-profile")
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Every switch gives a profile the sealed device profile accepts.
    #[test]
    fn every_switch_is_a_valid_profile() {
        for s in rules::SWITCHES {
            let mut v = crate::profile::preset().unwrap();
            rules::apply(&mut v, &[s.name]);
            let settings = settings(&[s.name]);
            let several = match s.set {
                Set::Writes(list) => list.len(),
                _ => 1,
            };
            assert_eq!(settings.len(), several);
            if !matches!(s.set, Set::Option(..)) {
                assert_ne!(v, crate::profile::preset().unwrap(), "{}", s.name);
                assert!(
                    crate::profile::Profile::from_value(&v).is_ok(),
                    "{}",
                    s.name
                );
            }
        }
    }

    #[test]
    fn what_can_be_shared_names_nobody() {
        let mut t = sample();
        t.checks.insert(MATRIX.into(), PASSED.into());
        let e = "did not run: /srv/somebody/cache: no such file";
        t.checks.insert(FP8_WAVES.into(), e.into());
        let f = t.users.get_mut(&1).unwrap();
        f.watts = Some(91.4);
        f.measured.insert(
            "join".into(),
            json!({"verdict": "faster", "gains": {"write_tokens_per_s": {"gain_percent": 1.4}}}),
        );
        let text = t.text_to_share();
        assert!(text.contains("91 W") && text.contains("+1.4 %") && text.contains("4 users"));
        for private in ["/", "\\", "@", "http"] {
            assert!(!text.contains(private), "{private}: {text}");
        }
        if let Ok(user) = std::env::var("USER") {
            assert!(user.len() < 4 || !text.contains(&user));
        }
    }

    #[test]
    fn the_power_setting_is_read() {
        let d = dir("power");
        assert_eq!(power(&d), "unknown");
        std::fs::create_dir_all(d.join("firmware/acpi")).unwrap();
        std::fs::write(d.join("firmware/acpi/platform_profile"), "performance\n").unwrap();
        for (n, name) in [("hwmon0", "k10temp"), ("hwmon1", "amdgpu")] {
            let h = d.join("class/hwmon").join(n);
            std::fs::create_dir_all(&h).unwrap();
            std::fs::write(h.join("name"), format!("{name}\n")).unwrap();
            std::fs::write(h.join("power1_cap"), "120000000\n").unwrap();
        }
        assert_eq!(power(&d), "performance, limit 120 W");
        std::fs::remove_dir_all(d).unwrap();
    }
}
