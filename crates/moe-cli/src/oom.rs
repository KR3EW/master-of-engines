//! Which program the system ends first when the memory of the machine is used up.
//!
//! Linux ends the program with the highest score, and the score counts the memory of the process.
//! Memory of the GPU is not in it, so a server that holds most of the machine looks small, and
//! something else goes: a name server, a media server. A process may raise its own score without
//! any rights. This one does, because its end frees the most and its conversations can come back.

use std::path::Path;

use serde_json::{Value, json};

/// The own score of the calling process.
pub const FILE: &str = "/proc/self/oom_score_adj";
/// The highest there is: before all others, whatever they hold.
const FIRST: i32 = 1000;

/// Raises the score in `file` and returns the line for the start log. A score somebody has set
/// (`docker run --oom-score-adj`, `OOMScoreAdjust` of a service) stays. Never an error: where
/// there is no such file, or it cannot be written, the server runs as before.
pub fn go_first(file: &Path) -> Value {
    let line = |state: &str, score: Option<i32>, message: &str| json!({"event": "oom_score", "state": state, "score": score, "message": message});
    let now = std::fs::read_to_string(file).ok();
    match now.and_then(|text| text.trim().parse::<i32>().ok()) {
        None => line(
            "unknown",
            None,
            "This system does not say which program it ends first when memory runs out.",
        ),
        Some(0) => match std::fs::write(file, FIRST.to_string()) {
            Ok(()) => line(
                "first",
                Some(FIRST),
                "If the memory of this machine runs out, the system ends this server before other \
                 programs. --oom-first off leaves the choice to the system.",
            ),
            Err(e) => line(
                "unchanged",
                Some(0),
                &format!(
                    "The score could not be raised ({e}): if the memory of this machine runs out, the \
                     system may end other programs instead of this server."
                ),
            ),
        },
        Some(set) => line(
            "as set",
            Some(set),
            "The score was set from outside and stays.",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_score_nobody_has_set_is_raised() {
        let file = std::env::temp_dir().join(format!("moe-oom-{}", std::process::id()));
        for (before, state, after) in [
            ("0\n", "first", "1000"),
            ("-500\n", "as set", "-500\n"),
            ("300\n", "as set", "300\n"),
            ("1000\n", "as set", "1000\n"),
            ("what", "unknown", "what"),
        ] {
            std::fs::write(&file, before).unwrap();
            let line = go_first(&file);
            assert_eq!(line["state"], state, "{before}");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), after);
        }
        // Read-only, as in a locked container; and nothing there, as on a Mac.
        std::fs::write(&file, "0\n").unwrap();
        let mut rights = std::fs::metadata(&file).unwrap().permissions();
        rights.set_readonly(true);
        std::fs::set_permissions(&file, rights).unwrap();
        // Who may write everything (root) can still raise it.
        let state = go_first(&file)["state"].clone();
        assert!(state == "unchanged" || state == "first", "{state}");
        std::fs::remove_file(&file).unwrap();
        assert_eq!(go_first(&file)["state"], "unknown");
    }

    /// On Linux the real file takes it, from a process without rights too.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_process_can_raise_its_own_score() {
        let child = std::process::Command::new("sh")
            .args([
                "-c",
                "echo 1000 > /proc/self/oom_score_adj && cat /proc/$$/oom_score_adj",
            ])
            .output()
            .unwrap();
        // A locked container may refuse; then the server says so.
        if child.status.success() {
            assert_eq!(String::from_utf8_lossy(&child.stdout).trim(), "1000");
        }
    }
}
