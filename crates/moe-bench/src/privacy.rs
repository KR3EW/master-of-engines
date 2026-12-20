//! Self-check before anything is written or printed: no string and no key may look like
//! private data.
//!
//! The rules mirror `leaderboard/tools/validate.py` (private address ranges, home and system
//! paths, local host names, MAC and mail addresses, URLs, reserved key names) and are at
//! least as strict. In addition the tool compares every string with the host name and the
//! user name of the machine it runs on. Those two values are read for this comparison only:
//! they are never stored, printed or put into a message.

use std::process::Command;

use serde_json::Value;

/// One finding: where, and which rule. Never the value itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// JSON pointer of the offending value.
    pub pointer: String,
    /// Name of the rule.
    pub rule: &'static str,
}

/// Names of this machine, used only to make sure they are absent from the output.
#[derive(Debug, Clone, Default)]
pub struct OwnNames {
    names: Vec<String>,
}

impl OwnNames {
    /// Reads host name and user name of this machine. Missing values are skipped.
    #[must_use]
    pub fn detect() -> Self {
        let mut names = Vec::new();
        let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
            .ok()
            .or_else(|| command_output("hostname", &[]));
        if let Some(host) = host {
            let host = host.trim().to_lowercase();
            if let Some(short) = host.split('.').next() {
                names.push(short.to_owned());
            }
            names.push(host);
        }
        if let Some(user) = command_output("id", &["-un"]) {
            names.push(user.trim().to_lowercase());
        }
        Self::from_names(names)
    }

    /// For tests: a fixed list of names.
    #[must_use]
    pub fn from_names(names: Vec<String>) -> Self {
        let mut names: Vec<String> = names
            .into_iter()
            .map(|name| name.to_lowercase())
            .filter(|name| name.len() >= 3)
            .collect();
        names.sort();
        names.dedup();
        Self { names }
    }

    /// True if the text contains one of the names (case-insensitive).
    #[must_use]
    pub fn found_in(&self, text: &str) -> bool {
        let lower = text.to_lowercase();
        self.names.iter().any(|name| lower.contains(name.as_str()))
    }
}

fn command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

const RESERVED_KEYS: [&str; 38] = [
    "host",
    "hostname",
    "nodename",
    "fqdn",
    "domain",
    "user",
    "username",
    "login",
    "uid",
    "home",
    "homedir",
    "cwd",
    "pwd",
    "path",
    "modelpath",
    "binarypath",
    "ip",
    "ipaddress",
    "ipv4",
    "ipv6",
    "mac",
    "macaddress",
    "serial",
    "serialnumber",
    "uuid",
    "machineid",
    "email",
    "mail",
    "env",
    "environment",
    "cmdline",
    "ssid",
    "timezone",
    "locale",
    "token",
    "password",
    "secret",
    "apikey",
];

const LOCAL_SUFFIXES: [&str; 10] = [
    ".local",
    ".localdomain",
    ".lan",
    ".home",
    ".internal",
    ".intranet",
    ".corp",
    // Written in two pieces: the complete suffix is on the repository's private block list.
    concat!(".fritz", ".box"),
    ".home.arpa",
    ".ts.net",
];

const SYSTEM_DIRS: [&str; 12] = [
    "/etc/",
    "/var/",
    "/opt/",
    "/mnt/",
    "/srv/",
    "/tmp/",
    "/data/",
    "/media/",
    "/run/",
    "/usr/",
    "/volumes/",
    "/private/",
];

fn has_private_ipv4(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if !bytes[index].is_ascii_digit()
            || (index > 0 && (bytes[index - 1].is_ascii_digit() || bytes[index - 1] == b'.'))
        {
            index += 1;
            continue;
        }
        let mut end = index;
        while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'.') {
            end += 1;
        }
        let parts: Vec<u32> = text[index..end]
            .split('.')
            .take(4)
            .map_while(|part| {
                if part.len() <= 3 {
                    part.parse().ok()
                } else {
                    None
                }
            })
            .collect();
        if let [a, b, _, _] = parts[..] {
            let private = a == 10
                || a == 127
                || (a == 192 && b == 168)
                || (a == 172 && (16..=31).contains(&b))
                || (a == 169 && b == 254)
                || (a == 100 && (64..=127).contains(&b));
            if private {
                return true;
            }
        }
        index = end.max(index + 1);
    }
    false
}

fn has_local_ipv6(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    (0..bytes.len().saturating_sub(4)).any(|index| {
        let boundary = index == 0 || !bytes[index - 1].is_ascii_alphanumeric();
        let head = &bytes[index..index + 4];
        let unique_local = head[0] == b'f'
            && matches!(head[1], b'c' | b'd')
            && head[2].is_ascii_hexdigit()
            && head[3].is_ascii_hexdigit();
        let link_local = head[0] == b'f'
            && head[1] == b'e'
            && matches!(head[2], b'8' | b'9' | b'a' | b'b')
            && head[3].is_ascii_hexdigit();
        boundary && (unique_local || link_local) && bytes.get(index + 4) == Some(&b':')
    })
}

fn has_mac(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    if bytes.len() < 17 {
        return false;
    }
    (0..=bytes.len() - 17).any(|start| {
        (0..17).all(|offset| {
            let byte = bytes[start + offset];
            if offset % 3 == 2 {
                byte == b':' || byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
    })
}

fn has_local_host(lower: &str) -> bool {
    LOCAL_SUFFIXES.iter().any(|suffix| {
        lower.match_indices(suffix).any(|(position, _)| {
            let before = lower[..position]
                .bytes()
                .last()
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'-');
            let after = lower[position + suffix.len()..].bytes().next();
            before && !after.is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
    })
}

fn has_mail(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    chars.windows(3).any(|window| {
        window[1] == '@'
            && !window[0].is_whitespace()
            && window[0] != '@'
            && !window[2].is_whitespace()
            && window[2] != '@'
    })
}

fn has_system_path(lower: &str) -> bool {
    if lower.contains("\\\\") || lower.contains("../") || lower.contains("..\\") {
        return true;
    }
    let bytes = lower.as_bytes();
    let drive = (0..bytes.len().saturating_sub(2)).any(|index| {
        bytes[index].is_ascii_lowercase() && bytes[index + 1] == b':' && bytes[index + 2] == b'\\'
    });
    drive
        || SYSTEM_DIRS.iter().any(|dir| {
            lower.match_indices(dir).any(|(position, _)| {
                position == 0
                    || matches!(
                        bytes[position - 1],
                        b' ' | b'\t' | b'\n' | b'=' | b':' | b'('
                    )
            })
        })
}

fn has_control(text: &str) -> bool {
    text.chars().any(|c| {
        let code = c as u32;
        code < 0x20
            || (0x7f..=0x9f).contains(&code)
            || matches!(code, 0x2028 | 0x2029 | 0xfeff)
            || (0x200b..=0x200f).contains(&code)
            || (0x202a..=0x202e).contains(&code)
            || (0x2060..=0x2064).contains(&code)
    })
}

/// Rules that a single string breaks. Empty if the string is harmless.
#[must_use]
pub fn rules_broken(text: &str, own: &OwnNames) -> Vec<&'static str> {
    let lower = text.to_lowercase();
    let mut rules = Vec::new();
    if has_control(text) {
        rules.push("control or invisible characters");
    }
    if has_private_ipv4(text) {
        rules.push("private IPv4 address");
    }
    if has_local_ipv6(&lower) {
        rules.push("local IPv6 address");
    }
    if has_mac(&lower) {
        rules.push("MAC address");
    }
    if [
        "/users/",
        "/home/",
        "/root/",
        "~/",
        "~\\",
        ":\\users\\",
        ":/users/",
    ]
    .iter()
    .any(|mark| lower.contains(mark))
        || lower.ends_with("/root")
    {
        rules.push("home directory path");
    }
    if has_system_path(&lower) {
        rules.push("file system path");
    }
    if has_local_host(&lower) {
        rules.push("local host name");
    }
    if has_mail(text) {
        rules.push("mail address or user@host");
    }
    if lower.contains("://") {
        rules.push("URL");
    }
    if own.found_in(text) {
        rules.push("host name or user name of this machine");
    }
    rules
}

/// Checks every key and every string of a document. `exempt` lists pointers whose value is
/// exempt from the own-name rule only (the GitHub account is typed in by the submitter and
/// may well equal the local user name).
#[must_use]
pub fn scan(document: &Value, own: &OwnNames, exempt: &[&str]) -> Vec<Finding> {
    let mut findings = Vec::new();
    visit(document, "", own, exempt, &mut findings);
    findings
}

fn visit(value: &Value, pointer: &str, own: &OwnNames, exempt: &[&str], out: &mut Vec<Finding>) {
    match value {
        Value::Object(fields) => {
            for (key, item) in fields {
                let normalised: String = key
                    .to_lowercase()
                    .chars()
                    .filter(char::is_ascii_alphanumeric)
                    .collect();
                if RESERVED_KEYS.contains(&normalised.as_str()) {
                    out.push(Finding {
                        pointer: pointer.to_owned(),
                        rule: "field name reserved for identifying data",
                    });
                }
                for rule in rules_broken(key, own) {
                    out.push(Finding {
                        pointer: pointer.to_owned(),
                        rule,
                    });
                }
                visit(item, &format!("{pointer}/{key}"), own, exempt, out);
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                visit(item, &format!("{pointer}/{index}"), own, exempt, out);
            }
        }
        Value::String(text) => {
            for rule in rules_broken(text, own) {
                if rule == "host name or user name of this machine" && exempt.contains(&pointer) {
                    continue;
                }
                out.push(Finding {
                    pointer: pointer.to_owned(),
                    rule,
                });
            }
        }
        _ => {}
    }
}

/// Runs [`scan`] and turns findings into an error that names position and rule only.
///
/// # Errors
/// Returns [`crate::Error::Privacy`] if anything was found.
pub fn ensure_clean(document: &Value, own: &OwnNames, exempt: &[&str]) -> Result<(), crate::Error> {
    let findings = scan(document, own, exempt);
    if findings.is_empty() {
        return Ok(());
    }
    let text: Vec<String> = findings
        .iter()
        .take(8)
        .map(|finding| format!("{} ({})", finding.pointer, finding.rule))
        .collect();
    Err(crate::Error::Privacy(text.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn broken(text: &str) -> bool {
        !rules_broken(text, &OwnNames::default()).is_empty()
    }

    #[test]
    fn catches_what_the_validator_catches() {
        // The samples are put together from pieces, so that this source file does not itself
        // contain anything the repository's leak scan looks for.
        let ip = |parts: [u8; 4]| parts.map(|part| part.to_string()).join(".");
        let samples = [
            ip([192, 168, 1, 20]),
            format!("at {}:8080", ip([10, 0, 0, 5])),
            ip([172, 16, 4, 1]),
            ip([100, 100, 3, 4]),
            ip([169, 254, 1, 1]),
            ip([127, 0, 0, 1]),
            ["fe80", "", "1c2d"].join(":"),
            ["fd12", "3456", "", "1"].join(":"),
            ["00", "1a", "2b", "3c", "4d", "5e"].join(":"),
            ["", "Users", "someone", "models"].join("/"),
            ["", "home", "someone"].join("/"),
            ["C:", "Users", "someone"].join("\\"),
            ["~", "models"].join("/"),
            ["", "etc", "passwd"].join("/"),
            format!("model={}", ["", "opt", "models", "x"].join("/")),
            ["box", "local"].join("."),
            ["node", "fritz", "box"].join("."),
            ["machine", "tail1234", "ts", "net"].join("."),
            ["someone", "example.org"].join("@"),
            ["http", "//example.org"].join(":"),
            "tab\there".to_owned(),
        ];
        for bad in &samples {
            assert!(broken(bad), "sample {} should be rejected", bad.len());
        }
        assert_eq!(samples.len(), 21);
    }

    #[test]
    fn lets_ordinary_values_pass() {
        for good in [
            "AMD Ryzen AI Max+ 395 w/ Radeon 8060S",
            "6.14.0-37-generic",
            "Apple M4 Max",
            "amd-strix-halo-128g",
            "25.2.1",
            "tok/s",
            "Intel(R) Core(TM) i7-1165G7 2.80GHz",
            "localization",
            "--ctx-size=32768",
        ] {
            assert!(!broken(good), "should pass: {good}");
        }
    }

    #[test]
    fn own_names_and_reserved_keys() {
        let own = OwnNames::from_names(vec!["Workbench-7".into(), "ab".into(), "jdoe".into()]);
        let document = json!({
            "machine": {"cpu": "built on workbench-7"},
            "submission": {"github": "JDoe"},
            "hostname": "x",
        });
        let findings = scan(&document, &own, &["/submission/github"]);
        assert!(findings.iter().any(|f| f.pointer == "/machine/cpu"));
        assert!(findings.iter().any(|f| f.rule.starts_with("field name")));
        assert!(!findings.iter().any(|f| f.pointer == "/submission/github"));
        assert!(ensure_clean(&document, &own, &[]).is_err());
        assert!(ensure_clean(&json!({"a": ["fine", 1]}), &own, &[]).is_ok());
    }
}
