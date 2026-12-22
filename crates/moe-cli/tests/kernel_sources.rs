//! Where the modules of the device profile come from. The code of this tree generates the
//! sources of all kernels the profile can ask for; the list of modules and the file of their
//! origins must name exactly these. A module without an origin, one the code does not ask for
//! and one whose source has changed since fail here. Needs no GPU, no shader compiler and no
//! model.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

use moe_format::testing::TempDir;
use moe_pack::Digest;
use serde_json::Value;

const LIST: &str = include_str!("../src/radeon-8060s.keys");
const ORIGIN: &str = include_str!("../src/radeon-8060s.origin.json");

/// SHA-256 of the source, and the generator keys.
type Source = (String, Vec<String>);

fn keys(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|k| Some(k.as_str()?.to_owned()))
        .collect()
}

/// What is wrong with a list and its origins, given the sources the code generates.
fn faults(list: &str, origin: &str, generated: &BTreeMap<String, Source>) -> Vec<String> {
    let origin: Value = serde_json::from_str(origin).unwrap();
    let compilers = origin["glslc"].as_array().map_or(0, Vec::len);
    let modules = origin["modules"].as_object().unwrap();
    let listed: BTreeSet<&str> = list
        .lines()
        .skip(1)
        .filter_map(|l| l.split(' ').next())
        .collect();
    let mut out = Vec::new();
    for name in &listed {
        let Some(o) = modules.get(*name) else {
            out.push(format!("{name}: listed without an origin"));
            continue;
        };
        if o["glslc"].as_u64().is_none_or(|i| i as usize >= compilers) {
            out.push(format!("{name}: no version of glslc"));
        }
        match generated.get(*name) {
            None => out.push(format!("{name}: listed, but the code does not generate it")),
            Some((digest, names)) => {
                if o["source_sha256"] != digest.as_str() {
                    out.push(format!("{name}: another source"));
                }
                if names.is_empty() || keys(&o["generator_keys"]) != *names {
                    out.push(format!("{name}: other generator keys"));
                }
            }
        }
    }
    for name in modules.keys().filter(|n| !listed.contains(n.as_str())) {
        out.push(format!("{name}: an origin, but not listed"));
    }
    for (name, (_, names)) in generated {
        if !listed.contains(name.as_str()) {
            out.push(format!(
                "{name}: needed, but not listed ({})",
                names.join(", ")
            ));
        }
    }
    out
}

fn generate(out: &Path) -> BTreeMap<String, Source> {
    let done = Command::new(env!("CARGO_BIN_EXE_moe"))
        .args(["kernels", "--out"])
        .arg(out)
        .env("GLSLC", "/nonexistent/glslc")
        .env("MOE_VULKAN_LIB", "/nonexistent/vulkan")
        // Every walk asks for tens of gigabytes of zero memory and writes little of it. The
        // allocator of macOS keeps large blocks that were freed and clears them by hand when it
        // hands them out again, so that every page counts: the system then ends the command on
        // a small machine. Without that cache each block is new. Other systems ignore this.
        .env("MallocLargeCache", "0")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&done.stderr);
    // The status names a signal: a command ended from outside leaves no message of its own.
    assert!(
        done.status.success(),
        "moe kernels ended with {}\n{text}",
        done.status
    );
    let report: Value =
        serde_json::from_slice(&std::fs::read(out.join("kernels.json")).unwrap()).unwrap();
    report["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| {
            let name = k["module"].as_str().unwrap().to_owned();
            let source = std::fs::read(out.join(format!("{name}.glsl"))).unwrap();
            let digest = Digest::of(&source).to_string();
            (name, (digest, keys(&k["generator_keys"])))
        })
        .collect()
}

#[test]
fn every_module_comes_from_the_generator() {
    let dir = TempDir::new("kernel-sources").unwrap();
    let generated = generate(&dir.path().join("sources"));
    let found = faults(LIST, ORIGIN, &generated);
    assert!(
        found.is_empty(),
        "{} faults; after a change of the kernels build and record the modules anew \
         (crates/moe-cli/scripts/kernel_cache.py):\n{}",
        found.len(),
        found.join("\n")
    );

    // The check notices each kind of fault.
    let (name, (_, names)) = generated.first_key_value().unwrap();
    let one = |list: &str, origin: &str, sources: &BTreeMap<_, _>, what: &str| {
        let found = faults(list, origin, sources);
        assert!(
            found.len() == 1 && found[0].starts_with(name.as_str()) && found[0].contains(what),
            "{what}: {found:?}"
        );
    };
    let origin: Value = serde_json::from_str(ORIGIN).unwrap();
    let mut without = origin.clone();
    without["modules"].as_object_mut().unwrap().remove(name);
    one(LIST, &without.to_string(), &generated, "without an origin");
    let mut unknown = origin.clone();
    unknown["modules"][name]["glslc"] = 99.into();
    one(
        LIST,
        &unknown.to_string(),
        &generated,
        "no version of glslc",
    );
    let short: String = LIST
        .lines()
        .filter(|l| !l.starts_with(name.as_str()))
        .map(|l| format!("{l}\n"))
        .collect();
    one(&short, &without.to_string(), &generated, "not listed");
    let mut fewer = generated.clone();
    fewer.remove(name);
    one(LIST, ORIGIN, &fewer, "does not generate");
    let mut other = generated.clone();
    other.insert(name.clone(), ("0".repeat(64), names.clone()));
    one(LIST, ORIGIN, &other, "another source");
}
