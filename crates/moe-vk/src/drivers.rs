//! Which driver a device runs on, and which versions of it the device profile was proven with.
//!
//! What a kernel computes, and how long it takes, depends on what the driver makes of it. So the
//! profile takes the versions of [`DRIVERS`] only, each with a proof of its own, and what is kept
//! over a restart (conversations, measurements) names the driver it comes from.

use std::fmt;

/// A driver, as it reports itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Driver {
    /// Its name (`radv`).
    pub name: String,
    /// Its version (`Mesa 26.3.2`). RADV adds the compiler if it is not its own.
    pub info: String,
    /// Which build of it, in hex: the identity its own cache of translated kernels goes by
    /// (`pipelineCacheUUID`). Two packages of one version differ here. The field Vulkan has for
    /// drivers, `driverUUID`, is the same for every version of Mesa.
    pub build: String,
}

impl fmt::Display for Driver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}, build {}", self.name, self.info, self.build)
    }
}

/// Why a version of the driver is good for the kernels of the profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proof {
    /// The profile was measured with it, answers and times.
    Measured,
    /// It translates every kernel to the same machine code as a measured version. That says
    /// nothing about barriers and submissions, which are the driver's own work: without a short
    /// run on the device it is not accepted.
    SameCode {
        /// SHA-256 of the list of kernels that were compared. Another list needs another
        /// comparison.
        kernels: &'static str,
        /// Where the run on the device is written down.
        run: Option<&'static str>,
    },
}

/// A version of the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version {
    /// [`Driver::name`].
    pub name: &'static str,
    /// [`Driver::info`], to the letter: there is no "or later".
    pub info: &'static str,
    /// What is known about it.
    pub proof: Proof,
}

/// The versions the device profile knows. The first is the one its kernels were chosen with
/// ([`crate::device::WALK_DEVICES`]).
pub const DRIVERS: &[Version] = &[
    Version {
        name: "radv",
        info: "Mesa 26.3.2",
        proof: Proof::Measured,
    },
    // Prepared, not accepted: the run on the device is missing. All 1494 kernels of 0.2.2 have the
    // machine code of 26.3.2, in waves of 32 and of 64 lanes.
    Version {
        name: "radv",
        info: "Mesa 26.3.3",
        proof: Proof::SameCode {
            kernels: "42942295344cffed7ed8a49bb355c6111561f63a129bc144670e94019b1779aa",
            run: None,
        },
    },
];

/// Variables that make RADV translate or run kernels in another way.
pub const SWITCHES: [&str; 3] = ["RADV_DEBUG", "RADV_PERFTEST", "RADV_EXPERIMENTAL"];

/// Those of [`SWITCHES`] that are set.
fn switched() -> Vec<&'static str> {
    let set = |n: &&str| std::env::var_os(n).is_some_and(|v| !v.is_empty());
    SWITCHES.into_iter().filter(set).collect()
}

/// Whether the device profile runs on this driver, with the list of kernels of this SHA-256; or
/// why not.
pub fn accept(driver: &Driver, kernels: &str) -> Result<(), String> {
    judge(DRIVERS, driver, kernels, &switched())
}

fn judge(
    versions: &[Version],
    driver: &Driver,
    kernels: &str,
    switched: &[&str],
) -> Result<(), String> {
    let known = versions
        .iter()
        .find(|v| v.name == driver.name && v.info == driver.info);
    let why = match known.map(|v| v.proof) {
        Some(Proof::Measured) => return Ok(()),
        Some(Proof::SameCode { run: None, .. }) => {
            "it is prepared, but its check on the device is still missing".to_owned()
        }
        Some(Proof::SameCode { kernels: k, .. }) if k != kernels => {
            "it was compared for the kernels of another version of moe".to_owned()
        }
        Some(Proof::SameCode { .. }) if !switched.is_empty() => {
            format!("it was compared without {}", switched.join(" and "))
        }
        Some(Proof::SameCode { .. }) => return Ok(()),
        None => "it was not checked".to_owned(),
    };
    let good: Vec<String> = versions
        .iter()
        .filter(|v| {
            let same = Driver {
                name: v.name.into(),
                info: v.info.into(),
                build: String::new(),
            };
            // Itself is not an answer to why it is refused.
            Some(*v) != known && judge(&[**v], &same, kernels, switched).is_ok()
        })
        .map(|v| format!("{} {}", v.name, v.info))
        .collect();
    Err(format!(
        "the device profile does not run on the driver {} {}: {why}. Checked: {}",
        driver.name,
        driver.info,
        good.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = "42942295344cffed7ed8a49bb355c6111561f63a129bc144670e94019b1779aa";

    fn driver(name: &str, info: &str) -> Driver {
        Driver {
            name: name.into(),
            info: info.into(),
            build: "00".into(),
        }
    }

    /// Whoever adds a version here has to have the proof.
    #[test]
    fn one_version_is_accepted() {
        let first = crate::device::WALK_DEVICES[0];
        assert_eq!(
            (DRIVERS[0].name, DRIVERS[0].info, DRIVERS[0].proof),
            (first.driver_name, first.driver_info, Proof::Measured)
        );
        let good = |v: &&Version| judge(DRIVERS, &driver(v.name, v.info), LIST, &[]).is_ok();
        let good: Vec<&str> = DRIVERS.iter().filter(good).map(|v| v.info).collect();
        assert_eq!(good, ["Mesa 26.3.2"]);
    }

    #[test]
    fn no_other_version_is_taken_for_a_known_one() {
        for (name, info, why) in [
            ("radv", "Mesa 26.3.3", "still missing"),
            ("radv", "Mesa 26.3.1", "not checked"),
            ("radv", "Mesa 26.3.4", "not checked"),
            ("radv", "Mesa 26.3.20", "not checked"),
            ("radv", "Mesa 27.0.0-devel (git-31ffcd5c60)", "not checked"),
            // Another compiler in the same version.
            ("radv", "Mesa 26.3.2 (LLVM 22.1.8)", "not checked"),
            ("llvmpipe", "Mesa 26.3.2", "not checked"),
            ("", "", "not checked"),
        ] {
            let said = judge(DRIVERS, &driver(name, info), LIST, &[]).unwrap_err();
            assert!(said.contains(why), "{said}");
            assert!(said.ends_with("Checked: radv Mesa 26.3.2"), "{said}");
        }
    }

    /// The same machine code is half of a proof, and only for the kernels it was seen for.
    #[test]
    fn the_same_code_needs_a_run_and_the_same_kernels() {
        let with = |run| {
            let proof = Proof::SameCode { kernels: LIST, run };
            [
                DRIVERS[0],
                Version {
                    proof,
                    ..DRIVERS[1]
                },
            ]
        };
        let next = driver("radv", "Mesa 26.3.3");
        assert!(judge(&with(None), &next, LIST, &[]).is_err());
        let run = with(Some("a run"));
        assert_eq!(judge(&run, &next, LIST, &[]), Ok(()));
        for (list, switched, why) in [
            ("another", &[][..], "another version of moe"),
            (LIST, &["RADV_DEBUG"][..], "without RADV_DEBUG"),
        ] {
            let said = judge(&run, &next, list, switched).unwrap_err();
            assert!(said.contains(why), "{said}");
            assert!(said.ends_with("Checked: radv Mesa 26.3.2"), "{said}");
        }
    }
}
