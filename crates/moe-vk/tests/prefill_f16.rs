//! The rounding class `DeviceF16` of the prefill path: its kernels translate
//! and validate (Vulkan 1.3), a device without cooperative matrices refuses
//! the class with an error, the names of the class round-trip.

use moe_twin::expert::ExpertShape;
use moe_vk::kernelgen::WeightFormat;
use moe_vk::prefill::f16::{self as pf16, PrefillRounding};
use moe_vk::prefill::kern::PfEpilogue;
use moe_vk::{DeviceConfig, Gpu};

fn have(cmd: &str) -> bool {
    std::process::Command::new(cmd)
        .arg("--version")
        .output()
        .is_ok()
}

#[test]
fn names_round_trip() {
    for r in [PrefillRounding::Exact, PrefillRounding::DeviceF16] {
        assert_eq!(PrefillRounding::from_name(r.name()), Some(r));
    }
    assert_eq!(PrefillRounding::default(), PrefillRounding::Exact);
    assert_eq!(PrefillRounding::from_name("fast"), None);
}

#[test]
fn kernels_of_the_class_translate_and_validate() {
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    if !have(&glslc) {
        eprintln!("SKIP: no glslc");
        return;
    }
    let shape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };
    let epis = [
        PfEpilogue::Store,
        PfEpilogue::Act {
            clamp_bits: 16f32.to_bits(),
        },
        PfEpilogue::Write {
            streams: 3,
            d: 3072,
            store_update: true,
        },
        PfEpilogue::WriteAdd {
            streams: 3,
            d: 3072,
            store_update: true,
        },
    ];
    let mut dense = Vec::new();
    for (f, c) in [
        (WeightFormat::FP8, 3072),
        (WeightFormat::BF16, 3072),
        (WeightFormat::BF16, 1536),
        (WeightFormat::FP8, 4096),
    ] {
        for e in epis {
            dense.push((f, c, e));
        }
    }
    let srcs = pf16::sources(&dense, Some(&shape)).expect("sources");
    assert!(srcs.len() >= dense.len() + 4);
    let val = have("spirv-val");
    let dir = std::env::temp_dir().join(format!("pf16-val-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    for (id, g) in &srcs {
        assert!(!g.contains("SCR."), "{id}");
        assert!(g.contains("} CTL;"), "{id}");
        let words = moe_vk::prefill::coop::translate(g).unwrap_or_else(|e| panic!("{id}: {e}"));
        if val {
            let f = dir.join("k.spv");
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&f, bytes).expect("write");
            let out = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3"])
                .arg(&f)
                .output()
                .expect("spirv-val");
            assert!(
                out.status.success(),
                "{id}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    if !val {
        eprintln!("note: spirv-val not found, translated only");
    }
    eprintln!("{} kernels of the class translated", srcs.len());
}

/// llvmpipe has the matrix instruction, but 8 lanes. It took the kernels for 32 without a word.
fn refuses_kernels_for_other_lanes(mut gpu: Gpu) {
    let own = gpu.caps().subgroup_size;
    let (lo, hi) = gpu.subgroup_size_range().unwrap_or((own, own));
    if (lo..=hi).contains(&32) || !have(&std::env::var("GLSLC").unwrap_or("glslc".into())) {
        return;
    }
    let mut kernels = moe_vk::Kernels::new(None);
    let (id, g) = pf16::determinism_glsl(&pf16::DENSE).expect("glsl");
    let e = pf16::pipeline(&mut gpu, &mut kernels, &id, &g, 32).expect_err("refused");
    assert!(e.to_string().contains("subgroups of 32 lanes"), "{e}");
    println!("refused: {e}");
}

#[test]
fn a_device_without_cooperative_matrices_refuses_the_class() {
    // This capability check creates no model buffers.
    let small = DeviceConfig::for_test(64 << 20);
    let cfg = DeviceConfig {
        cooperative: true,
        ..small.clone()
    };
    match Gpu::new(cfg) {
        Ok(gpu) => {
            // A device with the extension: the class may run there.
            eprintln!(
                "device {} offers cooperative matrices",
                gpu.caps().device_name
            );
            refuses_kernels_for_other_lanes(gpu);
        }
        Err(e) => {
            let s = e.to_string();
            if s.contains("no Vulkan") || s.contains("loader") || s.contains("no device") {
                eprintln!("SKIP: {s}");
                return;
            }
            assert!(s.contains("cooperative"), "unexpected error: {s}");
        }
    }
    // Without the extension enabled, a pipeline of the class is an error,
    // not a fallback.
    let Ok(mut gpu) = Gpu::new(small) else {
        eprintln!("SKIP: no device");
        return;
    };
    let mut kernels = moe_vk::Kernels::new(None);
    let (id, g) = pf16::determinism_glsl(&pf16::DENSE).expect("glsl");
    if !have(&std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into())) {
        eprintln!("SKIP: no glslc");
        return;
    }
    let r = pf16::pipeline(&mut gpu, &mut kernels, &id, &g, 32);
    assert!(r.is_err(), "the class ran without cooperative matrices");
}
