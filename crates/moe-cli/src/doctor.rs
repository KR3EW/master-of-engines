//! `moe doctor`: what is known about the Linux version of this machine, and the memory limit of the
//! container ([`crate::limit`]). Reads a few files, opens no device and needs no model. It says what is known about a version, not what is the case here:
//! a distribution can have repairs under an older number.

use std::path::Path;

/// Where Linux says its version; in a container that of the host.
const RELEASE: &str = "/proc/sys/kernel/osrelease";

/// A version of Linux: the numbers, and whether it is a release candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Linux {
    number: (u32, u32, u32),
    candidate: bool,
}

/// Reads `7.3.4+deb13-amd64`, `7.4.0-rc7` or `7.4.0-0.rc7.20261213git1.fc45.x86_64`.
fn parse(release: &str) -> Option<Linux> {
    let release = release.trim();
    let end = release.find(|c: char| !c.is_ascii_digit() && c != '.');
    let (numbers, rest) = release.split_at(end.unwrap_or(release.len()));
    let mut n = numbers.split('.').map(str::parse::<u32>);
    let (major, minor) = (n.next()?.ok()?, n.next()?.ok()?);
    let patch = match n.next() {
        Some(p) => p.ok()?,
        None => 0,
    };
    // `rc` and a number, as a word of its own: `-arch1` is none.
    let candidate = rest
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter_map(|word| word.strip_prefix("rc"))
        .any(|n| n.starts_with(|c: char| c.is_ascii_digit()));
    Some(Linux {
        number: (major, minor, patch),
        candidate,
    })
}

/// The versions that use a second graphics pipe of this chip: 7.3 to 7.3.10 and the candidates of
/// 7.4. Linux 7.3.11 and 7.4 turn it off.
fn can_hang(v: Linux) -> bool {
    let (major, minor, patch) = v.number;
    match (major, minor) {
        (7, 3) => patch <= 10,
        (7, 4) => v.candidate,
        _ => false,
    }
}

fn warning(release: &str) -> Option<String> {
    let release = release.trim();
    parse(release).filter(|v| can_hang(*v)).map(|_| {
        format!(
            "Linux {release}: versions 7.3 to 7.3.10 and the release candidates of 7.4 can hang the \
             GPU of the Radeon 8060S (https://github.com/ROCm/amdgpu/issues/251). Linux 7.3.11 and \
             7.4 repair it. A distribution can have the repair under an older number: its list of \
             changes says so. No such report with moe is known, but it cannot be ruled out"
        )
    })
}

/// The warning for this machine, if there is one. Nothing where the version cannot be read.
pub fn warning_here() -> Option<String> {
    warning(&std::fs::read_to_string(RELEASE).ok()?)
}

fn report(release: Result<String, String>) -> String {
    let release = match release {
        Ok(text) => text.trim().to_owned(),
        Err(e) => {
            return format!("The version of Linux cannot be read, so nothing was checked: {e}");
        }
    };
    let Some(version) = parse(&release) else {
        return format!(
            "The version of Linux is not understood, so nothing was checked: `{release}`"
        );
    };
    let mut out = match warning(&release) {
        Some(text) => format!("WARNING: {text}."),
        None => format!("Linux {release}: nothing is known against this version."),
    };
    if version.number < (7, 4, 0) || (version.number.1 == 4 && version.candidate) {
        out += "\nNOTE: Linux 7.4 has a faster way for the GPU of this chip to reach memory. Others \
                measured typically 2 to 4 % with it. With moe it is not measured.";
    }
    out
}

/// Major and minor version of the Linux here.
pub fn linux_here() -> Option<(u32, u32)> {
    let version = parse(&std::fs::read_to_string(RELEASE).ok()?)?;
    Some((version.number.0, version.number.1))
}

pub fn run() -> String {
    let text = std::fs::read_to_string(Path::new(RELEASE));
    let linux = report(text.map_err(|e| format!("{RELEASE}: {e}")));
    let limit = crate::limit::report(&crate::limit::read(&crate::limit::root()), linux_here());
    format!(
        "{linux}\n{limit}\nOnly the version of Linux and the memory limit were looked at. No device was \
         opened, no setting was read."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_versions_that_can_hang_are_named() {
        for (release, warned) in [
            ("7.3", true),
            ("7.3.0-rc2", true),
            ("7.3.4+deb13-amd64", true),
            ("7.3.8-1~bpo13+1", true),
            ("7.3.10-arch1-1", true),
            ("7.3.10\n", true),
            ("7.4-rc1", true),
            ("7.4.0-rc7", true),
            ("7.4.0-0.rc7.20261213git1.fc45.x86_64", true),
            ("7.3.11", false),
            ("7.3.11-arch1-1", false),
            ("7.3.100", false),
            ("7.4.0", false),
            ("7.4.0-2-cachyos", false),
            ("7.4.0-arch1-1", false),
            ("7.4.1", false),
            ("7.5.0-rc1", false),
            ("7.2.12", false),
            ("6.12.117", false),
            ("17.3.4", false),
        ] {
            assert_eq!(warning(release).is_some(), warned, "{release}");
            let said = report(Ok(release.into()));
            assert_eq!(said.starts_with("WARNING"), warned, "{said}");
        }
    }

    #[test]
    fn the_warning_says_what_repairs_it() {
        let said = warning("7.3.4+deb13-amd64").unwrap();
        for part in [
            "7.3.4+deb13-amd64",
            "7.3.11",
            "7.4",
            "amdgpu/issues/251",
            "distribution",
        ] {
            assert!(said.contains(part), "{part}: {said}");
        }
    }

    #[test]
    fn the_note_on_7_4_is_for_older_versions() {
        for (release, noted) in [
            ("6.12.117", true),
            ("7.3.11", true),
            ("7.3.4", true),
            ("7.4.0-rc7", true),
            ("7.4.0", false),
            ("7.4.2-arch1-1", false),
            ("7.5.0-rc1", false),
            ("8.0.1", false),
        ] {
            let said = report(Ok(release.into()));
            assert_eq!(said.contains("NOTE: Linux 7.4"), noted, "{said}");
            // Whether it is in use here is not known, so nothing says it.
            for word in ["PerfOpt", "active", "enabled"] {
                assert!(!said.contains(word), "{said}");
            }
        }
    }

    #[test]
    fn what_cannot_be_read_is_not_guessed() {
        for release in [
            "",
            "\n",
            "7",
            "linux",
            "a.b.c",
            "7.x.1",
            ".7.3",
            "99999999999.3",
        ] {
            assert_eq!(parse(release), None, "{release}");
            assert_eq!(warning(release), None);
            assert!(report(Ok(release.into())).contains("nothing was checked"));
        }
        assert!(report(Err("no file".into())).contains("nothing was checked: no file"));
    }
}
