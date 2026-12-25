//! Pass times of a device by row count, for the draft gate ([`moe_draft::CostProfile`]).
//!
//! The gate decides how many draft rows a pass computes and how deep the draft head is asked
//! by the rate of the whole pass. On a device that computes passes in row stages (one, two,
//! four, eight rows), the time of a pass jumps where a new stage begins: a constant price per
//! row overestimates small passes and badly underestimates large ones. The engine therefore
//! starts the gate from the shape of the pass times of the device it runs on, and the gate
//! corrects them with every pass it observes.
//!
//! The built-in profiles are a small data file: per device (matched against the backend's
//! description) and precision tier, the time of a pass with 1 to 8 rows and of one draft
//! step of the model's draft head, as ratios to a pass with one row. The gate needs only
//! the ratios: the engine scales them by the modelled time of a one-row pass
//! ([`moe_draft::CostTable::planning_baseline`]) and the gate learns the real scale from the
//! passes it observes. Where a device has no profile, the gate keeps its linear cost table
//! and learns from the passes it sees.

use moe_draft::CostProfile;
use serde_json::Value;

/// The built-in profiles.
const PROFILES: &str = include_str!("../data/cost-profiles.json");

/// Pass times of a device and the cost of one draft step there.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceCost {
    /// Name of the profile.
    pub name: String,
    /// Pass time by row count.
    pub profile: CostProfile,
    /// Seconds of one step of the model's draft head.
    pub draft_step_s: f64,
    /// Seconds of one step of the draft head when it draws from a short list
    /// (`draft_step_list_rel` in the profile file), if the profile names it.
    pub draft_step_list_s: Option<f64>,
    /// Most rows a pass with drafts may have on this device (`max_rows` in
    /// the profile file): where passes of more rows cost far more per row,
    /// the gate does not plan them. `None`: no limit beyond the engine's.
    pub max_rows: Option<usize>,
}

/// Which pass times the gate starts from.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum CostChoice {
    /// The built-in profile that matches the backend's description, if any.
    #[default]
    Builtin,
    /// The given profile.
    Given(DeviceCost),
    /// No profile: the linear cost table of the gate.
    Off,
}

fn parse(profile: &Value) -> Option<DeviceCost> {
    // The unit of the ratios: the modelled time of a pass with one row.
    let unit = moe_draft::CostTable::planning_baseline().pass_seconds(1);
    let pass_s: Vec<f64> = profile["pass_rel"]
        .as_array()?
        .iter()
        .map(|v| v.as_f64().map(|r| r * unit))
        .collect::<Option<_>>()?;
    let draft_step_s = profile["draft_step_rel"].as_f64()? * unit;
    if !draft_step_s.is_finite() || draft_step_s <= 0.0 {
        return None;
    }
    Some(DeviceCost {
        name: profile["name"].as_str()?.to_owned(),
        profile: CostProfile::new(pass_s)?,
        draft_step_s,
        draft_step_list_s: profile["draft_step_list_rel"]
            .as_f64()
            .map(|r| r * unit)
            .filter(|s| s.is_finite() && *s > 0.0),
        max_rows: profile["max_rows"]
            .as_u64()
            .and_then(|m| usize::try_from(m).ok())
            .filter(|m| *m >= 1),
    })
}

impl DeviceCost {
    /// The share of generated tokens missing from a draft short list above which drafting from
    /// the whole vocabulary is faster on this device
    /// ([`crate::shortlist::break_even_miss_share`]), if the profile names the draft step with
    /// a list.
    pub fn shortlist_max_miss(&self) -> Option<f64> {
        let unit = self.profile.pass_seconds(1);
        let list = self.draft_step_list_s?;
        (unit > 0.0).then(|| {
            crate::shortlist::break_even_miss_share(
                self.profile.pass_seconds(2) / unit,
                list / unit,
                self.draft_step_s / unit,
                moe_draft::GateConfig::default().prior_accept,
                crate::shortlist::DEFAULT_LOST_SHARE,
            )
        })
    }
}

/// The built-in profile for a backend described as `backend` (the backend name the engine is
/// configured with): the first profile all of whose `match` strings occur in it and whose
/// tier occurs as `tier <name>`.
pub fn builtin_cost(backend: &str) -> Option<DeviceCost> {
    let data: Value = serde_json::from_str(PROFILES).ok()?;
    data["profiles"].as_array()?.iter().find_map(|p| {
        let matches = p["match"]
            .as_array()?
            .iter()
            .all(|m| m.as_str().is_some_and(|m| backend.contains(m)));
        let tier = p["tier"].as_str()?;
        let tier_ok = backend.contains(&format!("tier {tier},"))
            || backend.contains(&format!("tier {tier})"))
            || backend.ends_with(&format!("tier {tier}"));
        (matches && tier_ok).then(|| parse(p)).flatten()
    })
}

/// The cost the gate starts from for this choice and backend.
pub fn resolve(choice: &CostChoice, backend: &str) -> Option<DeviceCost> {
    match choice {
        CostChoice::Builtin => builtin_cost(backend),
        CostChoice::Given(cost) => Some(cost.clone()),
        CostChoice::Off => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_builtin_profiles_parse_and_match_by_device_and_tier() {
        let data: Value = serde_json::from_str(PROFILES).unwrap();
        assert_eq!(data["format"], "moe-cost-profiles/2");
        for p in data["profiles"].as_array().unwrap() {
            assert_eq!(p["pass_rel"][0].as_f64(), Some(1.0), "{p}");
            // No absolute times in the data.
            assert!(p.get("pass_ms").is_none() && p.get("draft_step_ms").is_none());
            let cost = parse(p).unwrap_or_else(|| panic!("profile {p}"));
            assert!(cost.profile.pass_s.len() >= 8);
        }
        let name = "moe-vk (Vulkan, AMD Radeon 8060S Graphics (RADV STRIX_HALO), tier fast-v0, \
                    kernels radeon-8060s)";
        let cost = builtin_cost(name).unwrap();
        assert!(cost.name.contains("fast-v0"));
        assert_eq!(cost.max_rows, Some(4));
        // A pass of five rows costs far more than one of four (a new row stage).
        assert!(cost.profile.pass_seconds(5) > 1.5 * cost.profile.pass_seconds(4));
        let exact = builtin_cost(&name.replace("fast-v0", "exact")).unwrap();
        assert!(exact.name.contains("exact"));
        // Ratios only: a pass of one row is the unit of every profile.
        assert_eq!(cost.profile.pass_seconds(1), exact.profile.pass_seconds(1));
        // The shipped timing table has no separate shortlist measurement. The
        // engine uses its configured threshold rather than inventing a time.
        assert_eq!(cost.shortlist_max_miss(), None);
        let mut with_list = data["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"] == cost.name)
            .unwrap()
            .clone();
        // Half the time of the step with the whole head.
        let step = with_list["draft_step_rel"].as_f64().unwrap();
        with_list["draft_step_list_rel"] = serde_json::json!(step / 2.0);
        let cost = parse(&with_list).unwrap();
        // When the profile names a draft step with a list, it pays unless a large share
        // of the generated tokens is missing from it, and never if it saves nothing.
        let max_miss = cost.shortlist_max_miss().unwrap();
        assert!((0.1..0.8).contains(&max_miss), "{max_miss}");
        let same = DeviceCost {
            draft_step_list_s: Some(cost.draft_step_s),
            ..cost.clone()
        };
        assert_eq!(same.shortlist_max_miss(), Some(0.0));
        assert!(builtin_cost("moe-ref (CPU)").is_none());
        assert!(resolve(&CostChoice::Off, name).is_none());
    }
}
