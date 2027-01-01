//! Where the modules of the device profile come from. The code of this tree generates the
//! sources of all kernels the profile can ask for; the list of modules and the file of their
//! origins must name exactly these. A module without an origin, one the code does not ask for
//! and one whose source has changed since fail here. Needs no GPU, no shader compiler and no
//! model.
//!
//! The walk over all settings takes long. `MOE_KERNEL_PART=K/N` goes through one of N parts of
//! them (CI has a job for each) and prints what it made; `.github/scripts/join-kernel-parts.sh`
//! says whether the parts are together the whole walk. Without it the test does all of it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

use moe_format::testing::TempDir;
use moe_pack::Digest;
use moe_vk::compile::Compiler;
use serde_json::Value;

const LIST: &str = include_str!("../src/radeon-8060s.keys");
const ORIGIN: &str = include_str!("../src/radeon-8060s.origin.json");
const ACCESS: &str = include_str!("../src/radeon-8060s.access");
const ROWS: &str = include_str!("../src/radeon-8060s.rows");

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

/// Runs `moe kernels` and returns what it says. On a machine with next to no free memory:
/// nothing here is allocated, so that must not matter.
fn moe_kernels(out: &Path, more: &[&str]) -> String {
    let (ok, text) = moe_kernels_without(None, out, more);
    assert!(ok, "{text}");
    assert!(text.contains("barriers: checked with what all"), "{text}");
    text
}

/// The same for a check that does not see barrier `omitted` of each sequence.
fn moe_kernels_without(omitted: Option<usize>, out: &Path, more: &[&str]) -> (bool, String) {
    let small = out.with_extension("meminfo");
    std::fs::write(&small, "MemAvailable:   1000 kB\n").unwrap();
    let omitted = omitted.map_or(String::new(), |n| n.to_string());
    let done = Command::new(env!("CARGO_BIN_EXE_moe"))
        .env("MOE_TEST_OMIT_BARRIER", omitted)
        .args(["kernels", "--out"])
        .arg(out)
        .args(more)
        .env("GLSLC", "/nonexistent/glslc")
        .env("MOE_TEST_MEMINFO", &small)
        .env("MOE_VK_CHECK_BARRIERS", "1")
        .env("MOE_VULKAN_LIB", "/nonexistent/vulkan")
        // On macOS the allocator would keep large freed blocks from one setting to the next.
        // Other systems ignore this.
        .env("MallocLargeCache", "0")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&done.stderr);
    // The status names a signal: a command ended from outside leaves no message of its own.
    let text = format!("moe kernels ended with {}\n{text}", done.status);
    (done.status.success(), text)
}

/// The report of `moe kernels`, and what it generated.
fn generate(out: &Path, more: &[&str]) -> (Value, BTreeMap<String, Source>) {
    moe_kernels(out, more);
    let report: Value =
        serde_json::from_slice(&std::fs::read(out.join("kernels.json")).unwrap()).unwrap();
    let kernels = report["kernels"].as_array().unwrap().iter().map(|k| {
        let name = k["module"].as_str().unwrap().to_owned();
        let source = std::fs::read(out.join(format!("{name}.glsl"))).unwrap();
        let digest = Digest::of(&source).to_string();
        (name, (digest, keys(&k["generator_keys"])))
    });
    let kernels = kernels.collect();
    (report, kernels)
}

/// Asks for each of the listed kernels in `dir` with `weight_loads` = `stream`, as a start that
/// read the modules and as a walk that knows only their names. Whatever the kernel, both have to
/// come to one that is listed, and to the same. Returns how many of them load past the caches.
fn streams_only_what_is_listed(dir: &Path, made: &BTreeMap<String, Source>) -> usize {
    let listed: BTreeSet<&str> = LIST
        .lines()
        .skip(1)
        .filter_map(|l| l.split(' ').next())
        .collect();
    let mut start = Compiler::new(None);
    start.pin_stand_ins(LIST, ACCESS).unwrap();
    let mut walk = Compiler::new(None);
    walk.record_sources();
    walk.set_listed(LIST).unwrap();
    let mut blind = Compiler::new(None);
    blind.record_sources();
    for c in [&mut start, &mut walk, &mut blind] {
        c.set_weight_stream(true);
    }
    let plain = |n: &&String| listed.contains(n.as_str()) && !n.ends_with(".coop.spv");
    for name in made.keys().filter(plain) {
        let glsl = std::fs::read_to_string(dir.join(format!("{name}.glsl"))).unwrap();
        start.spirv(&glsl).unwrap_or_else(|e| panic!("{name}: {e}"));
        walk.spirv(&glsl).unwrap();
        blind.spirv(&glsl).unwrap();
    }
    let sources = walk.recorded_sources();
    for s in &sources {
        assert!(listed.contains(s.module.as_str()), "{}", s.module);
    }
    assert_eq!(start.unstreamed(), walk.unstreamed());
    // Without the list some would be missing, else this shows nothing.
    if !walk.unstreamed().is_empty() {
        let missing = |s: &moe_vk::compile::KernelSource| !listed.contains(s.module.as_str());
        assert!(blind.recorded_sources().iter().any(missing));
    }
    let end = format!("{}\n", moe_vk::weight_loads::MARK);
    sources.iter().filter(|s| s.glsl.contains(&end)).count()
}

/// Part `part` of the walk. Whatever it makes has to be as listed. What it does not make another
/// part has to: for that it prints one digit for every generator key of every listed module.
fn one_part(part: &str) {
    let dir = TempDir::new("kernel-part").unwrap();
    let (report, made) = generate(&dir.path().join("sources"), &["--part", part]);
    let origin: Value = serde_json::from_str(ORIGIN).unwrap();
    let mut digits = String::new();
    let mut whole = made.clone();
    for (name, o) in origin["modules"].as_object().unwrap() {
        let listed = keys(&o["generator_keys"]);
        let here = made.get(name).map_or(&[][..], |(_, names)| names);
        digits.extend(
            listed
                .iter()
                .map(|k| if here.contains(k) { '1' } else { '0' }),
        );
        // The names this part has no setting for.
        if here.iter().all(|k| listed.contains(k)) {
            let digest = o["source_sha256"].as_str().unwrap().to_owned();
            whole.entry(name.clone()).or_insert((digest, Vec::new())).1 = listed;
        }
    }
    streams_only_what_is_listed(&dir.path().join("sources"), &made);
    let found = faults(LIST, ORIGIN, &whole);
    assert!(found.is_empty(), "part {part}: {}", found.join("\n"));
    println!(
        "kernel part {part}: {} of {} settings, made {digits}",
        report["settings"], report["settings_in_all"]
    );
}

/// The walks of this file check the barriers with what the listed modules read and write. A
/// module without a line would count as one that does nothing.
#[test]
fn every_module_says_what_it_reads_and_writes() {
    let names = |text: &'static str| -> Vec<&str> {
        let lines = text.lines().skip(1);
        lines.filter_map(|l| l.split(' ').next()).collect()
    };
    assert_eq!(
        names(ACCESS),
        names(LIST),
        "run `moe kernels --modules DIR` and take its access.txt"
    );
    let writes = |l: &&str| !l.ends_with(" 0");
    assert!(ACCESS.lines().skip(1).filter(writes).count() > LIST.lines().count() * 9 / 10);
}

/// Every listed module with matrix instructions says how far apart its rows lie, and every one
/// whose distances break the rule of Vulkan has a twin that keeps it: the kernel `even_rows`
/// takes instead. So a new kernel that breaks the rule fails here until it has one.
#[test]
fn every_kernel_with_odd_rows_has_an_even_twin() {
    let rows = moe_vk::cache_list::parse_rows(ROWS).unwrap();
    let matrix = moe_vk::matrix_rows::CAPABILITY.to_string();
    let with_matrices: BTreeSet<&str> = ACCESS
        .lines()
        .skip(1)
        .filter_map(|l| {
            let fields: Vec<&str> = l.split(' ').collect();
            let has = fields[3].split(',').any(|c| c == matrix);
            has.then_some(fields[0])
        })
        .collect();
    let said: BTreeSet<&str> = rows.keys().map(String::as_str).collect();
    assert!(with_matrices.len() > 300);
    assert_eq!(
        said, with_matrices,
        "run `moe kernels --modules DIR` and take its rows.txt"
    );
    let origin: Value = serde_json::from_str(ORIGIN).unwrap();
    let names = |module: &str| keys(&origin["modules"][module]["generator_keys"]);
    let mut odd = BTreeSet::new();
    let mut even = BTreeSet::new();
    for (module, r) in &rows {
        let into = if r.odd { &mut odd } else { &mut even };
        into.extend(names(module));
    }
    let twin = |key: &String| format!("{key}{}", moe_vk::even_rows::MARK);
    let alone: Vec<&String> = odd.iter().filter(|k| !even.contains(&twin(k))).collect();
    assert!(alone.is_empty(), "odd rows and no even twin: {alone:#?}");
}

/// The kernels that load their weights past the caches have a twin that does not, reads and writes
/// the same and is hardly smaller: the hint takes a word per load at most. No other kernel of the
/// list says it is one of them.
#[test]
fn every_kernel_that_streams_its_weights_has_a_twin() {
    let origin: Value = serde_json::from_str(ORIGIN).unwrap();
    let modules = origin["modules"].as_object().unwrap();
    let table = |text: &'static str| -> BTreeMap<&str, &str> {
        let lines = text.lines().skip(1);
        lines.filter_map(|l| l.split_once(' ')).collect()
    };
    let (access, list) = (table(ACCESS), table(LIST));
    let size = |m: &str| -> usize { list[m].split(' ').next().unwrap().parse().unwrap() };
    let mark = moe_vk::weight_loads::MARK;
    let mut twins = BTreeMap::new();
    for (name, o) in modules {
        for key in keys(&o["generator_keys"]) {
            twins.entry(key).or_insert_with(Vec::new).push(name);
        }
    }
    let mut n = 0;
    for (name, o) in modules {
        let names = keys(&o["generator_keys"]);
        if !names.iter().any(|k| k.ends_with(mark)) {
            continue;
        }
        n += 1;
        for key in names {
            let plain = key.strip_suffix(mark).unwrap();
            assert!(moe_vk::weight_loads::weights(plain).is_some(), "{key}");
            let same = |t: &&&String| {
                access[t.as_str()] == access[name.as_str()]
                    && (0..1024).contains(&(size(name) as i64 - size(t) as i64))
            };
            assert!(twins[plain].iter().any(|t| same(&t)), "{key}: no twin");
        }
    }
    assert!(n > 50, "{n}");
}

/// The check of barriers is worth nothing if it finds nothing: with one barrier less in every
/// sequence, whichever it is, the walk has to stop at it.
#[test]
fn a_barrier_left_out_is_noticed() {
    for omitted in [1, 4, 9] {
        let dir = TempDir::new("one-barrier-less").unwrap();
        let out = dir.path().join("sources");
        let only = ["--only", "preset/c24576/p10240"];
        let (ok, text) = moe_kernels_without(Some(omitted), &out, &only);
        assert!(!ok, "barrier {omitted} was not missed");
        assert!(text.contains("missing barrier"), "{text}");
    }
}

/// A server opens one setting per process. Whatever a process does only once, the walk over all
/// settings sees with the switches of the first: here the test of the matrix instruction.
#[test]
fn a_setting_alone_needs_no_other_kernels() {
    let dir = TempDir::new("one-setting").unwrap();
    for (i, only) in ["even-rows/c24576", "all-on/"].into_iter().enumerate() {
        // Fails if a kernel is not in the list.
        moe_kernels(&dir.path().join(i.to_string()), &["--only", only]);
    }
    let (ok, text) = moe_kernels_without(None, &dir.path().join("none"), &["--only", "no-such"]);
    assert!(!ok && text.contains("no setting"), "{text}");
}

#[test]
fn every_module_comes_from_the_generator() {
    if let Ok(part) = std::env::var("MOE_KERNEL_PART") {
        return one_part(&part);
    }
    let dir = TempDir::new("kernel-sources").unwrap();
    let (_, generated) = generate(&dir.path().join("sources"), &[]);
    let found = faults(LIST, ORIGIN, &generated);
    assert!(
        found.is_empty(),
        "{} faults; after a change of the kernels build and record the modules anew \
         (crates/moe-cli/scripts/kernel_cache.py):\n{}",
        found.len(),
        found.join("\n")
    );
    let names = generated.values().map(|(_, names)| names);
    let streamed = |n: &&Vec<String>| n.iter().any(|k| k.ends_with(moe_vk::weight_loads::MARK));
    assert_eq!(
        streams_only_what_is_listed(&dir.path().join("sources"), &generated),
        names.filter(streamed).count()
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

/// The warm-up reads the long prompt as a whole only once. Still every kernel that serves later
/// ran alone in both of the first rounds: for one user and for eight, and
/// with growing memory. A device stops at the first kernel for which that is not so.
#[test]
fn every_kernel_runs_alone_in_two_rounds() {
    for (setting, users) in [
        ("preset/c24576/p10240", "1"),
        ("preset/c24576/p10240", "8"),
        // Memory that grows with the conversations warms up at its first size.
        ("grow-f32/c131072/p4096", "1"),
        ("grow-fp8/c131072/p4096", "1"),
        ("direct-kv/c24576/p4096", "1"),
        ("direct-kv/c24576/p4096", "8"),
        ("compact-cross-111/c24576/p4096", "8"),
        ("compact/c65536/p12288", "1"),
        // Two forms of the experts, by the length of the chunk.
        ("small-limit/c24576/p4096", "1"),
        ("small-limit-all/c24576/p10240", "8"),
    ] {
        let dir = TempDir::new("warm-rounds").unwrap();
        let text = moe_kernels(
            &dir.path().join("sources"),
            &["--only", setting, "--rounds", users],
        );
        let proven: Vec<&str> = text.lines().filter(|l| l.starts_with("rounds: ")).collect();
        println!("{setting}, {users}: {proven:?}");
        assert!(!proven.is_empty());
    }
}

/// `--open-at`: requests before and between the later rounds use only kernels of the first
/// proof, the later rounds run every kernel alone twice again at the full context, and a prompt
/// beyond the proven length is refused until then.
#[test]
fn an_early_server_uses_no_kernel_before_its_two_rounds() {
    for (setting, users) in [
        ("preset/c24576/p10240", "1"),
        ("preset/c24576/p10240", "8"),
        ("small-limit/c24576/p4096", "1"),
    ] {
        let dir = TempDir::new("open-at").unwrap();
        let text = moe_kernels(
            &dir.path().join("sources"),
            &["--only", setting, "--rounds", users, "--open-at", "4096"],
        );
        for step in [
            "rounds: ",
            "requests before: ",
            "later rounds: ",
            "requests after: ",
        ] {
            let proven = text.lines().find(|l| l.starts_with(step));
            println!("{setting}, {users}: {proven:?}");
            assert!(proven.is_some(), "{step}");
        }
    }
}

/// The same with memory that grows: the server opens when conversations of the first size are
/// proven as ever, and the later rounds run the prompt kernels of the longer ones.
#[test]
fn a_growing_server_opens_before_its_longer_sizes_are_proven() {
    for (setting, users) in [
        ("grow-f32/c262144/p4096", "1"),
        ("grow-f32/c262144/p4096", "8"),
        ("grow-fp8/c262144/p4096", "1"),
    ] {
        let dir = TempDir::new("open-at-grow").unwrap();
        let text = moe_kernels(
            &dir.path().join("sources"),
            &["--only", setting, "--rounds", users, "--open-at", "24576"],
        );
        for step in [
            "rounds: ",
            "requests before: ",
            "later rounds: ",
            "requests after: ",
        ] {
            let proven = text.lines().find(|l| l.starts_with(step));
            println!("{setting}, {users}: {proven:?}");
            assert!(proven.is_some(), "{step}");
        }
    }
}
