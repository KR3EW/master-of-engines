//! Device tests of the foundation: capabilities, arenas, upload modes,
//! recorded sequences and their split at the time budget, kernel cache.
//! Every test skips itself with a note when no Vulkan device is present.

mod common;

use moe_vk::arena::{Arena, ArenaPlan, UploadMode, UploadStats, host_checksum};
use moe_vk::compile::Compiler;
use moe_vk::kernelgen::{DenseKey, ExpertShape, KernelKey, RowPlan};
use moe_vk::{DeviceConfig, Gpu, Kernels};

#[test]
fn capabilities_pass_the_required_checklist() {
    let Some((gpu, _)) = common::gpu("capabilities") else {
        return;
    };
    let caps = gpu.caps();
    let minimum = gpu.config().min_buffer_bytes;
    assert!(
        caps.missing_required_for(minimum).is_empty(),
        "{:?}",
        caps.missing_required_for(minimum)
    );
    assert!(caps.max_buffer_bytes() <= moe_vk::device::BUFFER_LIMIT);
    let list = caps.checklist();
    assert!(list.iter().any(|c| c.name == "storage-8bit"));
    assert!(list.iter().any(|c| c.name == "subgroup-size"));
    for c in &list {
        eprintln!(
            "{} {:<34} {}",
            if c.ok {
                "ok  "
            } else if c.required {
                "FAIL"
            } else {
                "miss"
            },
            c.name,
            c.detail
        );
    }
    // The chosen memory types are mappable; a small host-exchanged buffer
    // and an untouched arena-style buffer both work.
    let (weights, _, io) = gpu.memory_types_used();
    assert!(caps.memory_types[weights as usize].host_visible);
    if let Some(io) = io {
        assert!(caps.memory_types[io as usize].host_cached);
    }
    assert!(!caps.tuning_key().is_empty());
    let json = caps.to_json().to_string();
    assert!(!json.contains("/Users/") && !json.contains("/home/"));
}

#[test]
fn probing_lists_devices_without_opening_one() {
    match moe_vk::device::probe() {
        Ok(list) => assert!(list.iter().all(|c| !c.device_name.is_empty())),
        Err(e) => eprintln!("SKIP probe: {e}"),
    }
}

#[test]
fn all_upload_modes_store_the_same_bytes_across_chunks() {
    let Some((mut gpu, mut kernels)) = common::gpu("upload modes") else {
        return;
    };
    // 10 units of 100 KiB into chunks of 256 KiB: the tensor spans 5 chunks.
    let unit = 100u64 << 10;
    let mut rng = common::Rng(11);
    let data: Vec<u8> = (0..10 * unit).map(|_| rng.next_u64() as u8).collect();
    for mode in [
        UploadMode::Direct,
        UploadMode::GpuCopy,
        UploadMode::DirectThenTouch,
    ] {
        let mut plan = ArenaPlan::new(256 << 10, 4096).unwrap();
        let small = plan.place("small", 4, 1024).unwrap();
        let big = plan.place("big", 10, unit).unwrap();
        assert_eq!(plan.placement(big).unwrap().segments.len(), 5);
        let mut arena = Arena::create(&mut gpu, plan).unwrap();
        arena.staging_bytes = 64 << 10;
        let stats = arena
            .upload(&mut gpu, &mut kernels, big, &data, mode)
            .unwrap();
        arena
            .upload(&mut gpu, &mut kernels, small, &data[..4096], mode)
            .unwrap();
        assert_eq!(stats.bytes, data.len() as u64);
        assert_eq!(arena.read_back(&gpu, big).unwrap(), data, "{mode:?}");
        assert_eq!(
            arena.read_back(&gpu, small).unwrap(),
            &data[..4096],
            "{mode:?}"
        );
        match mode {
            UploadMode::Direct => assert_eq!(stats.submissions, 0),
            // 200 KiB per segment in pieces of 64 KiB: 4 copies per segment.
            UploadMode::GpuCopy => assert_eq!(stats.submissions, 20),
            UploadMode::DirectThenTouch => assert!(stats.submissions >= 5),
        }
        assert!(
            arena
                .upload(&mut gpu, &mut kernels, big, &data[1..], mode)
                .is_err()
        );
        arena.free(&mut gpu);
    }
}

#[test]
fn a_long_sequence_is_split_and_still_correct() {
    let Some((mut gpu, mut kernels)) = common::gpu("sequence split") else {
        return;
    };
    let bytes = 4u64 << 20;
    let mut rng = common::Rng(5);
    let data: Vec<u8> = (0..bytes).map(|_| rng.next_u64() as u8).collect();
    let mut plan = ArenaPlan::new(8 << 20, 4096).unwrap();
    let t = plan.place("t", 1, bytes).unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    arena
        .upload(&mut gpu, &mut kernels, t, &data, UploadMode::Direct)
        .unwrap();
    let buffer = arena.buffer(0);

    // At the default estimate the whole range is one short submission.
    let mut fast = UploadStats::default();
    let sum = arena
        .touch(&mut gpu, &mut kernels, buffer, 0, bytes, &mut fast)
        .unwrap();
    assert_eq!(sum, host_checksum(&data));
    assert_eq!(fast.submissions, 1);

    // Pretend the device reads 900 kB/s: 4 units of 64 KiB fit into 0.3 s,
    // so the 64 units must become 16 submissions, and the result is the same.
    arena.touch_bytes_per_s = 900e3;
    let mut slow = UploadStats::default();
    let sum = arena
        .touch(&mut gpu, &mut kernels, buffer, 0, bytes, &mut slow)
        .unwrap();
    assert_eq!(sum, host_checksum(&data));
    assert_eq!(slow.submissions, 16);

    // A range that does not start at zero and does not end on a unit.
    let (off, len) = (4096u64, (1u64 << 20) + 12);
    let mut part = UploadStats::default();
    let sum = arena
        .touch(&mut gpu, &mut kernels, buffer, off, len, &mut part)
        .unwrap();
    assert_eq!(
        sum,
        host_checksum(&data[off as usize..(off + len) as usize])
    );

    // One unit estimated above the budget is refused at planning time.
    arena.touch_bytes_per_s = 100e3;
    let mut none = UploadStats::default();
    let err = arena
        .touch(&mut gpu, &mut kernels, buffer, 0, bytes, &mut none)
        .unwrap_err();
    assert!(matches!(err, moe_vk::Error::Plan(_)), "{err}");

    assert!(gpu.counters.submissions >= 18);
    assert!(gpu.counters.longest_submission_s > 0.0);
    arena.free(&mut gpu);
}

/// An upper bound of the abort limit holds for the limit the device is opened
/// with and against every later raise (an upload, a first use), and a
/// submission that takes longer than it stops the run. The environment may
/// hold a bound of its own (`MOE_VK_MAX_ABORT_S`, on a shared device); the
/// smaller one counts.
#[test]
fn the_bound_of_the_abort_limit_holds_against_later_raises() {
    let test = "the_bound_of_the_abort_limit_holds_against_later_raises";
    let config = |bound: f64| DeviceConfig {
        max_abort_s: Some(bound),
        ..DeviceConfig::for_test(common::SMALL_SHAPES_MIN_BUFFER_BYTES)
    };
    let mut gpu = match Gpu::new(config(0.2)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return;
        }
    };
    let bound = gpu.abort_bound().seconds().expect("a bound");
    assert!(bound <= 0.2, "{bound}");
    // Opened with the default limit (or a limit raised for the tests): under the bound.
    assert_eq!(gpu.config().abort_s, bound);
    let budget = gpu.config().budget_s;
    // A raise is lowered to the bound, a limit below it stays, and a raise
    // after that is lowered again.
    gpu.set_limits(budget, 30.0);
    assert_eq!(gpu.config().abort_s, bound);
    gpu.set_limits(budget, 0.5 * bound);
    assert_eq!(gpu.config().abort_s, 0.5 * bound);
    gpu.set_limits(budget, f64::INFINITY);
    assert_eq!(gpu.config().abort_s, bound);
    assert_eq!(gpu.config().budget_s, budget, "the budget is not bounded");
    // Work within the bound runs.
    let buffer = gpu.create_buffer(64).unwrap();
    let fill = vec![vec![moe_vk::device::Cmd::Fill {
        buffer,
        offset: 0,
        bytes: 64,
        value: 5,
    }]];
    if common::timings_count(&gpu) {
        gpu.run_once(&fill).unwrap();
        assert_eq!(gpu.read_u32(buffer, 0, 1).unwrap(), vec![5]);
    }
    drop(gpu);
    // A bound no submission can keep: the run stops although the limit was
    // raised to half a minute afterwards.
    let mut gpu = Gpu::new(config(1e-9)).unwrap();
    gpu.set_limits(budget, 30.0);
    let buffer = gpu.create_buffer(64).unwrap();
    let fill = vec![vec![moe_vk::device::Cmd::Fill {
        buffer,
        offset: 0,
        bytes: 64,
        value: 5,
    }]];
    match gpu.run_once(&fill).unwrap_err() {
        moe_vk::Error::SafetyStop { limit, .. } => assert!(limit <= 1e-9, "{limit}"),
        other => panic!("unexpected error: {other}"),
    }
    // Without a bound of its own a device has the bound of the environment, or none.
    let gpu = Gpu::new(DeviceConfig::for_test(
        common::SMALL_SHAPES_MIN_BUFFER_BYTES,
    ))
    .unwrap();
    match gpu.abort_bound().seconds() {
        Some(env) => assert!(gpu.config().abort_s <= env),
        None => {
            assert!(std::env::var_os(moe_vk::device::MAX_ABORT_ENV).is_none_or(|v| v.is_empty()))
        }
    }
}

/// A core kept awake changes neither results nor limits: the same words, no fault of the
/// guard, the same stop of a submission that takes too long; and a closed device leaves no
/// thread behind.
#[test]
fn an_awake_core_changes_no_result_and_no_limit() {
    let config = |max_abort_s| DeviceConfig {
        max_abort_s,
        stir: Some(moe_vk::stir::Stir {
            awake_us: 1000,
            every_us: 4000,
        }),
        ..DeviceConfig::for_test(common::SMALL_SHAPES_MIN_BUFFER_BYTES)
    };
    let mut gpu = match Gpu::new(config(None)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP an_awake_core: no usable Vulkan device ({e})");
            return;
        }
    };
    let fill = |buffer, value| {
        vec![vec![moe_vk::device::Cmd::Fill {
            buffer,
            offset: 0,
            bytes: 4096,
            value,
        }]]
    };
    let buffer = gpu.create_buffer(4096).unwrap();
    for value in 1..=40 {
        let stats = gpu.run_once(&fill(buffer, value)).unwrap();
        assert_eq!(stats.submissions, 1);
        assert_eq!(gpu.read_u32(buffer, 0, 1024).unwrap(), vec![value; 1024]);
        if value % 10 == 0 {
            // Longer than the thread waits before it rests: it comes back with the next work.
            std::thread::sleep(std::time::Duration::from_millis(120));
        }
    }
    assert_eq!(gpu.guard_faults(), 0);
    let start = std::time::Instant::now();
    drop(gpu);
    assert!(
        start.elapsed().as_secs_f64() < 5.0,
        "the thread did not end"
    );

    let mut gpu = Gpu::new(config(Some(1e-9))).unwrap();
    let buffer = gpu.create_buffer(4096).unwrap();
    match gpu.run_once(&fill(buffer, 5)).unwrap_err() {
        moe_vk::Error::SafetyStop { limit, .. } => assert!(limit <= 1e-9, "{limit}"),
        other => panic!("unexpected error: {other}"),
    }

    let bad = DeviceConfig {
        stir: Some(moe_vk::stir::Stir {
            awake_us: 4000,
            every_us: 4000,
        }),
        ..config(None)
    };
    assert!(matches!(Gpu::new(bad), Err(moe_vk::Error::Plan(_))));
}

#[test]
fn kernels_are_cached_by_key() {
    let Some((mut gpu, mut kernels)) = common::gpu("kernel cache") else {
        return;
    };
    let a = kernels
        .pipeline(&mut gpu, &KernelKey::Touch { local_size: 64 })
        .unwrap();
    let b = kernels
        .pipeline(&mut gpu, &KernelKey::Touch { local_size: 64 })
        .unwrap();
    let c = kernels
        .pipeline(&mut gpu, &KernelKey::Touch { local_size: 32 })
        .unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(kernels.len(), 2);
    assert_eq!(gpu.pipeline_count(), 2);
    let s = kernels.compiler.stats;
    assert_eq!(s.compiled + s.disk_hits, 2);
}

#[test]
fn every_kernel_translates_without_a_device() {
    let mut compiler = Compiler::new(None);
    if !compiler.glslc_available() {
        eprintln!("SKIP kernel translation: no `glslc` (install shaderc)");
        return;
    }
    let shape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };
    let mut keys = vec![KernelKey::Touch { local_size: 64 }];
    for strict in [true, false] {
        for rows in [1, 2, 4, 8] {
            for format in moe_vk::selftest::DENSE_FORMATS {
                for plan in [
                    RowPlan::WIDE,
                    RowPlan {
                        local_size: 128,
                        group_rows: 4,
                        grid_width: 3,
                        stagger: 9,
                        ahead: 3,
                    },
                ] {
                    keys.push(KernelKey::Dense(DenseKey {
                        format,
                        cols: 3072,
                        rows,
                        plan,
                        strict,
                    }));
                }
            }
            for group_rows in [64, 8] {
                keys.push(KernelKey::ExpertUp {
                    shape,
                    rows,
                    local_size: 64,
                    group_rows,
                    stagger: 3,
                    ahead: 2,
                    strict,
                });
            }
            for skip_zero in [false, true] {
                keys.push(KernelKey::ExpertDown {
                    shape,
                    rows,
                    local_size: 96,
                    skip_zero,
                    strict,
                });
            }
        }
        keys.push(KernelKey::ExpertMix {
            shape,
            local_size: 64,
            strict,
        });
    }
    for key in &keys {
        let glsl = key.glsl().unwrap();
        let spirv = compiler
            .spirv(&glsl)
            .unwrap_or_else(|e| panic!("{}: {e}", key.id()));
        assert!(spirv.len() > 100, "{}", key.id());
    }
    assert_eq!(compiler.stats.compiled as usize, keys.len());
    // The same source again comes from the cache.
    compiler.spirv(&keys[1].glsl().unwrap()).unwrap();
    assert_eq!(compiler.stats.memory_hits, 1);
    // A broken source is an error with the compiler's message.
    let err = compiler
        .spirv("#version 450\nvoid main() { nonsense }")
        .unwrap_err();
    assert!(matches!(err, moe_vk::Error::Compile(_)), "{err}");
}

#[test]
fn caches_survive_a_restart() {
    if common::gpu("cache files").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("moe-vk-cache-test-{}", std::process::id()));
    let file = dir.join("pipelines.bin");
    let cfg = || DeviceConfig {
        pipeline_cache_file: Some(file.clone()),
        ..DeviceConfig::for_test(common::SMALL_SHAPES_MIN_BUFFER_BYTES)
    };
    let key = KernelKey::Touch { local_size: 16 };
    {
        let mut gpu = Gpu::new(cfg()).unwrap();
        let mut kernels = Kernels::new(Some(dir.clone()));
        kernels.pipeline(&mut gpu, &key).unwrap();
        assert_eq!(kernels.compiler.stats.compiled, 1);
        assert!(gpu.save_pipeline_cache().unwrap() > 0);
    }
    {
        // Second start: SPIR-V from disk, pipeline cache loaded from the file.
        let mut gpu = Gpu::new(cfg()).unwrap();
        let mut kernels = Kernels::new(Some(dir.clone()));
        kernels.pipeline(&mut gpu, &key).unwrap();
        assert_eq!(kernels.compiler.stats.compiled, 0);
        assert_eq!(kernels.compiler.stats.disk_hits, 1);
    }
    // A damaged pipeline cache file must not prevent the start.
    std::fs::write(&file, b"garbage").unwrap();
    let mut gpu = Gpu::new(cfg()).unwrap();
    let mut kernels = Kernels::new(Some(dir.clone()));
    kernels.pipeline(&mut gpu, &key).unwrap();
    drop(gpu);
    let _ = std::fs::remove_dir_all(&dir);
}
