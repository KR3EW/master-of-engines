//! A walk over a kernel cache (`DeviceConfig::cache_walk`): the backend goes
//! through its programs like a run, every kernel is looked up in the cache
//! and compiled into it, and nothing runs. The walk must find exactly the
//! kernels a real run of the same steps uses; a device opened for a walk
//! must refuse to compute.

mod backend_support;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use backend_support::{Checkpoint, Golden};
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{DeviceConfig, WalkDevice};
use moe_vk::head::SampleSpec;
use moe_vk::model::{LoadOptions, Precision};
use moe_vk::{Error, Gpu};

/// Largest buffer the tiny test model needs of a device.
const MIN_BUFFER_BYTES: u64 = 64 << 20;

fn chain(start: usize, tokens: &[u32], logits: bool) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits,
        })
        .collect()
}

/// The steps an engine takes with a conversation: write passes of every row
/// stage with the head drawing, a pass with logits, a draft, a checkpoint, a
/// prompt past the selection size of the indexer, write passes again, back
/// to the checkpoint.
fn exercise(b: &mut VkBackend, tokens: &[u32]) -> moe_vk::Result<()> {
    let desc = b.desc().clone();
    let options = PassOptions {
        mtp_context: desc.mtp.is_some(),
    };
    let write = |b: &mut VkBackend, at: &mut usize| -> moe_vk::Result<()> {
        for size in [8usize, 4, 3, 2, 1] {
            let rows = chain(*at, &tokens[*at..*at + size], true);
            let draws: Vec<Option<SampleSpec>> = (0..size)
                .map(|i| {
                    Some(SampleSpec {
                        position: (*at + i + 1) as u64,
                        ..SampleSpec::greedy()
                    })
                })
                .collect();
            b.forward_draw(&rows, &options, &draws)?;
            b.commit(&(0..size as u32).collect::<Vec<_>>())?;
            *at += size;
        }
        let rows = chain(*at, &tokens[*at..=*at], true);
        b.forward(&rows, &options)?;
        b.commit(&[0])?;
        *at += 1;
        if desc.mtp.is_some() {
            b.mtp_draft(1, tokens[*at], 3)?;
        }
        Ok(())
    };
    b.open(1)?;
    let mut at = 0;
    write(b, &mut at)?;
    let checkpoint = b.checkpoint(1)?;
    let prompt = desc.attn.topk + 64;
    let rows = chain(at, &tokens[at..at + prompt], false);
    b.forward(&rows, &options)?;
    b.commit(&(0..prompt as u32).collect::<Vec<_>>())?;
    at += prompt;
    write(b, &mut at)?;
    b.rollback(1, &checkpoint)?;
    b.close(1)
}

fn options(cache: &Path, walk: Option<WalkDevice>) -> VkOptions {
    VkOptions {
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        device: DeviceConfig {
            cache_walk: walk,
            ..DeviceConfig::for_test(MIN_BUFFER_BYTES)
        },
        cache_dir: Some(cache.to_path_buf()),
        max_context: 4096,
        ..VkOptions::default()
    }
}

/// The kernels in a cache directory.
fn kernels_in(dir: &Path) -> BTreeSet<String> {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".spv"))
                .collect()
        })
        .unwrap_or_default()
}

/// An empty directory of its own for a cache.
fn fresh(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("kernel-cache-walk-{name}-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("clear the cache directory");
    }
    std::fs::create_dir_all(&dir).expect("create the cache directory");
    dir
}

#[test]
fn a_walk_finds_the_kernels_of_a_run_and_runs_none() {
    let test = "a_walk_finds_the_kernels_of_a_run_and_runs_none";
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    if let Err(e) = Gpu::new(DeviceConfig::for_test(MIN_BUFFER_BYTES)) {
        eprintln!("SKIP {test}: no usable Vulkan device ({e})");
        return;
    }
    if !moe_vk::Kernels::new(None).compiler.glslc_available() {
        eprintln!("SKIP {test}: no `glslc` (install shaderc)");
        return;
    }
    let tokens = Golden::open(Checkpoint::Tiny).tokens("s2304");

    // A real run fills its cache.
    let ran = fresh("run");
    let mut real = VkBackend::open(&dir, options(&ran, None)).unwrap();
    assert!(
        real.kernel_cache_walk().is_none(),
        "a backend that computes"
    );
    exercise(&mut real, &tokens).unwrap();
    assert!(real.gpu().counters.submissions > 0);
    drop(real);
    let of_run = kernels_in(&ran);
    assert!(of_run.len() > 20, "{} kernels of the run", of_run.len());

    // The walk for this device: the same kernels, nothing submitted.
    let walked = fresh("walk");
    let mut walk = VkBackend::open(&dir, options(&walked, Some(WalkDevice::This))).unwrap();
    exercise(&mut walk, &tokens).unwrap();
    let report = walk.kernel_cache_walk().expect("a walk");
    // The counters follow the plan; every submission of it was skipped.
    assert!(report.skipped_submissions > 0);
    assert_eq!(
        walk.gpu().counters.submissions,
        report.skipped_submissions,
        "a walk submits nothing"
    );
    assert!(report.missing.is_empty(), "{:?}", report.missing);
    assert!(report.not_created.is_empty(), "{:?}", report.not_created);
    drop(walk);
    let of_walk = kernels_in(&walked);
    let only_run: Vec<&String> = of_run.difference(&of_walk).collect();
    let only_walk: Vec<&String> = of_walk.difference(&of_run).collect();
    assert!(
        only_run.is_empty() && only_walk.is_empty(),
        "kernels only the run used: {only_run:?}; only the walk: {only_walk:?}"
    );
    assert_eq!(report.compiled.len(), of_walk.len());
    println!(
        "{} kernels, the same for the run and the walk; the walk skipped {} submissions",
        of_walk.len(),
        report.skipped_submissions
    );

    // A walk over the filled cache compiles nothing and reports it complete.
    let mut again = VkBackend::open(&dir, options(&walked, Some(WalkDevice::This))).unwrap();
    exercise(&mut again, &tokens).unwrap();
    let report = again.kernel_cache_walk().expect("a walk");
    assert!(report.compiled.is_empty() && report.missing.is_empty());
    assert_eq!(report.from_cache as usize, of_walk.len());
    drop(again);

    // The walk for another device makes that device's choices.
    let other = fresh("other");
    let named = WalkDevice::from_name("radeon-8060s-radv").unwrap();
    let mut walk = VkBackend::open(&dir, options(&other, Some(named))).unwrap();
    assert!(walk.gpu().caps().device_name.contains("Radeon 8060S"));
    exercise(&mut walk, &tokens).unwrap();
    let report = walk.kernel_cache_walk().expect("a walk");
    assert_eq!(report.device, "radeon-8060s-radv");
    assert_eq!(walk.gpu().counters.submissions, report.skipped_submissions);
    assert!(report.missing.is_empty(), "{:?}", report.missing);
    assert!(!kernels_in(&other).is_empty());
    for dir in [ran, walked, other] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn a_device_opened_for_a_walk_refuses_to_compute() {
    let test = "a_device_opened_for_a_walk_refuses_to_compute";
    let config = |walk| DeviceConfig {
        cache_walk: walk,
        ..DeviceConfig::for_test(MIN_BUFFER_BYTES)
    };
    let mut gpu = match Gpu::new(config(Some(
        WalkDevice::from_name("radeon-8060s-radv").unwrap(),
    ))) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return;
        }
    };
    // It reports the other device, and no run is taken.
    assert_eq!(gpu.caps().driver_name, "radv");
    let buffer = gpu.create_buffer(64).unwrap();
    let fill = vec![vec![moe_vk::device::Cmd::Fill {
        buffer,
        offset: 0,
        bytes: 64,
        value: 7,
    }]];
    let refused = gpu.run_once(&fill).unwrap_err();
    assert!(matches!(refused, Error::CacheWalk(_)), "{refused}");
    assert!(refused.to_string().contains("runs none"), "{refused}");
    assert_eq!(gpu.counters.submissions, 0);
    assert_eq!(gpu.read_u32(buffer, 0, 1).unwrap(), vec![0]);
    // After the walk began, a run is skipped: the buffer keeps its zeros.
    gpu.begin_cache_walk().unwrap();
    gpu.run_once(&fill).unwrap();
    assert_eq!(gpu.read_u32(buffer, 0, 1).unwrap(), vec![0]);
    assert_eq!(gpu.cache_walk().unwrap().skipped_submissions, 1);
    drop(gpu);

    // A device that computes never skips a run.
    let mut gpu = Gpu::new(config(None)).unwrap();
    assert!(gpu.cache_walk().is_none());
    let e = gpu.begin_cache_walk().unwrap_err();
    assert!(matches!(e, Error::CacheWalk(_)), "{e}");
    let buffer = gpu.create_buffer(64).unwrap();
    let fill = vec![vec![moe_vk::device::Cmd::Fill {
        buffer,
        offset: 0,
        bytes: 64,
        value: 7,
    }]];
    gpu.run_once(&fill).unwrap();
    assert_eq!(gpu.read_u32(buffer, 0, 1).unwrap(), vec![7]);
    assert!(WalkDevice::from_name("no-such-device").is_err());
    assert_eq!(WalkDevice::from_name("this").unwrap(), WalkDevice::This);
}
