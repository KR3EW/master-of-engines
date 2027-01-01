//! Switches the built-in profile can take along although no device has measured them
//! (`moe serve --ready-switches`).
//!
//! `moe tune` finds out what is faster on a machine. Until it has run there, a server has the
//! profile as it is, and everything in [`crate::tune_rules`] is off. A few of those need no
//! device to be safe: they keep every token, use only modules the profile runs anyway, and move
//! nothing on the GPU. [`LIST`] names them, and tests hold them to that. The same bits are not
//! the same speed, so each also needs a reason why it cannot cost any, and has it there.
//!
//! What was measured counts more, and so does what somebody asks for: results of `--tuned` and
//! options on the command line win, and a profile file stays as it is.

use serde_json::{Value, json};

use crate::tune_rules as rules;

/// By their names in [`rules::SWITCHES`].
pub const LIST: &[&str] = &[
    // Short prompts that wait together share a chunk, and with it the weights of the experts that
    // each would read for itself. Who waits alone reads as before. The price is not speed but
    // order: the first of them gets its first token with the others.
    "join_prompts",
    // Copies a packed row from memory of the host where it would read the same row from memory it
    // reads slowly, and pack it again.
    "draft_group_kept",
];

/// Whether they are on where nobody says so: `on` or `off`. The switch for all of them.
pub const DEFAULT: &str = "off";

/// Puts them into the arguments of a server, after [`crate::tuned::use_in`]. Returns a line for
/// the log: what is on, or why nothing is. Nothing where they were not asked for.
pub fn use_in(args: &mut crate::serve::Args) -> Result<Option<Value>, String> {
    let named = args.ready_switches.clone();
    if named.as_deref().unwrap_or(DEFAULT) != "on" {
        return Ok(None);
    }
    let backend = &args.backend;
    if backend.device_profile.as_deref() != Some(crate::profile::NAME) {
        return match named {
            // By default they come with the built-in profile, and with nothing else.
            None => Ok(None),
            Some(_) => Err(format!(
                "--ready-switches on goes with --device-profile {}: a file says itself what is on",
                crate::profile::NAME
            )),
        };
    }
    let not = |why: &str| {
        Ok(Some(
            json!({"event": "ready_switches", "used": false, "reason": why}),
        ))
    };
    if backend.tuned.is_some() {
        return not("--tuned has results of this machine, and they decide");
    }
    if backend.copy_blocks {
        // Where a block ends depends on the schedule and on the drafts, and blocks round
        // differently.
        return not("with --copy-blocks another schedule can change tokens");
    }
    // Those weights go with the kernel choices of the profile only; options are none.
    let close = backend.accuracy == Some(crate::calibrate::Accuracy::Close);
    let option = |n: &str| matches!(rules::find(n).map(|s| s.set), Some(rules::Set::Option(..)));
    let list: Vec<&'static str> = LIST
        .iter()
        .copied()
        .filter(|n| !close || option(n))
        .collect();
    if !close {
        let mut profile = crate::profile::preset()?;
        rules::apply(&mut profile, &list);
        args.backend.tuned = Some(profile.to_string());
    }
    let stay = args.take_options(&list);
    let on: Vec<&str> = list.iter().copied().filter(|n| !stay.contains(n)).collect();
    Ok(Some(
        json!({"event": "ready_switches", "used": true, "switches": on,
        "command_line_wins": stay, "measured": false}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    #[derive(clap::Parser)]
    struct Line {
        #[command(flatten)]
        serve: crate::serve::Args,
    }

    fn args(more: &str) -> crate::serve::Args {
        let line = format!("moe --model m {more}");
        Line::try_parse_from(line.split_whitespace()).unwrap().serve
    }

    /// The profile as a start has it, and the line of the log.
    fn start(more: &str) -> (Value, crate::serve::Args) {
        let mut args = args(more);
        let said = use_in(&mut args).unwrap().unwrap_or(Value::Null);
        args.backend.resolve_profile().unwrap();
        (said, args)
    }

    const ON: &str = "--device-profile radeon-8060s --ready-switches on";

    #[test]
    fn a_start_without_them_is_as_before() {
        for off in ["", " --ready-switches off"] {
            let mut args = args(&format!("--device-profile radeon-8060s --users 8{off}"));
            if DEFAULT == "off" || !off.is_empty() {
                assert_eq!(use_in(&mut args), Ok(None));
                assert!(args.backend.tuned.is_none());
                assert_eq!(args.sharing(), crate::serve::Sharing::default());
            }
        }
    }

    #[test]
    fn a_start_with_them_has_every_one() {
        let (said, args) = start(&format!("{ON} --users 8"));
        assert_eq!(said["used"], true, "{said}");
        assert_eq!(said["measured"], false);
        assert_eq!(said["switches"], json!(LIST));
        let mut want = crate::profile::preset().unwrap();
        rules::apply(&mut want, LIST);
        let got: Value = serde_json::from_str(args.backend.tuned.as_deref().unwrap()).unwrap();
        assert_eq!(got, want);
        assert_eq!(args.sharing(), crate::serve::Sharing::of(&["join_prompts"]));
    }

    #[test]
    fn the_command_line_wins() {
        let (said, args) = start(&format!("{ON} --users 8 --join-prompts 1"));
        assert_eq!(said["command_line_wins"], json!(["join_prompts"]));
        assert!(!said["switches"].to_string().contains("join_prompts"));
        assert_ne!(args.sharing(), crate::serve::Sharing::of(&["join_prompts"]));
    }

    #[test]
    fn what_was_measured_wins() {
        let mut args = args(&format!("{ON} --users 8 --tuned"));
        let measured = crate::profile::preset().unwrap().to_string();
        args.backend.tuned = Some(measured.clone());
        let said = use_in(&mut args).unwrap().unwrap();
        assert_eq!(said["used"], false, "{said}");
        assert_eq!(args.backend.tuned, Some(measured));
        assert_eq!(args.sharing(), crate::serve::Sharing::default());
    }

    /// The probes of `--pass-rule cost` go with them: neither takes the other away.
    #[test]
    fn draft_probes_go_with_them() {
        let probes = "--users 4 --pass-rule cost --probe-drafts";
        let (said, args) = start(&format!("{ON} {probes}"));
        assert_eq!(said["switches"], json!(LIST), "{said}");
        let mut config = moe_engine::EngineConfig::default();
        crate::serve::share_passes(&mut config, &args.sharing(), 4).unwrap();
        assert!(config.probe_drafts && !config.probe_widths);
        assert_eq!(config.join_prompts, 4);
        let (_, off) = start(&format!("--device-profile radeon-8060s {probes}"));
        let mut plain = moe_engine::EngineConfig::default();
        crate::serve::share_passes(&mut plain, &off.sharing(), 4).unwrap();
        assert!(plain.probe_drafts);
        assert_eq!(plain.join_prompts, 1);
        // Without the rule the start is refused as before.
        let (_, args) = start(&format!("{ON} --users 4 --probe-drafts"));
        let error = crate::serve::share_passes(&mut config, &args.sharing(), 4).unwrap_err();
        assert!(error.contains("--probe-drafts belongs to"), "{error}");
    }

    /// Blocks make the tokens depend on the schedule.
    #[test]
    fn beside_blocks_nothing_changes() {
        let (said, args) = start(&format!("{ON} --users 8 --copy-blocks"));
        assert_eq!(said["used"], false, "{said}");
        assert!(args.backend.tuned.is_none());
        assert_eq!(args.sharing(), crate::serve::Sharing::default());
    }

    #[test]
    fn close_weights_take_the_options_only() {
        let (said, args) = start(&format!("{ON} --users 8 --accuracy close"));
        assert_eq!(said["switches"], json!(["join_prompts"]), "{said}");
        assert!(args.backend.tuned.is_none());
    }

    #[test]
    fn a_profile_file_stays_as_it_is() {
        for profile in ["", "--device-profile my.json"] {
            let asked = use_in(&mut args(&format!("{profile} --ready-switches on")));
            assert!(asked.unwrap_err().contains("--device-profile"), "{profile}");
            assert_eq!(use_in(&mut args(profile)), Ok(None), "{profile}");
        }
    }

    /// What needs no device: the switch is known, keeps every token and is not one that has to be
    /// asked for. That it brings no module is a test in `kernels.rs`.
    #[test]
    fn none_of_them_rounds_differently() {
        assert!(["on", "off"].contains(&DEFAULT));
        for name in LIST {
            let s = rules::find(name).unwrap_or_else(|| panic!("{name}"));
            assert!(!s.rounds && rules::asked_for(name, false), "{name}");
            let others = LIST.iter().filter(|n| *n != name);
            for other in others {
                assert!(!rules::exclude_each_other(name, other), "{name} {other}");
            }
        }
    }
}
