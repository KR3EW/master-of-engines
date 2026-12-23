//! `mul_add = fma` reaches every form of the products of the write path, at every number of
//! rows: all kernels of all forms are asked for on a device of 64 lanes that computes nothing.
//! That the bits agree is in `kernel_choice.rs` and needs a device that computes; most software
//! devices have too few lanes for the forms of the device profile, this test has them.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips otherwise.

use std::collections::BTreeSet;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::{KernelTuning, expert_catalogue};
use moe_vk::variant::dense::DenseVariant;

/// Names of the kernels that passes of one to eight rows ask for.
fn kernels(dir: &std::path::Path, tuning: KernelTuning) -> Result<BTreeSet<String>, String> {
    let mut options = VkOptions {
        max_context: 256,
        kernels: Some(tuning),
        record_sources: true,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut vk = VkBackend::open(dir, options).map_err(|e| e.to_string())?;
    vk.open(1).unwrap();
    let mut at = 0;
    for n in 1..=8u32 {
        let rows: Vec<RowRequest> = (0..n)
            .map(|i| RowRequest {
                row: Row {
                    conversation: 1,
                    position: at + u64::from(i),
                    parent: i.checked_sub(1),
                },
                token: 1000 + i,
                logits: true,
            })
            .collect();
        vk.forward(&rows, &PassOptions { mtp_context: true })
            .map_err(|e| e.to_string())?;
        vk.commit(&(0..n).collect::<Vec<_>>()).unwrap();
        at += u64::from(n);
    }
    let named = |glsl: &str| {
        glsl.lines()
            .find_map(|l| l.strip_prefix("// generated kernel: "))
            .map(str::to_owned)
    };
    let all = vk.recorded_kernels();
    Ok(all.iter().filter_map(|(s, _)| named(&s.glsl)).collect())
}

fn tunings() -> Vec<KernelTuning> {
    let mut all = vec![
        KernelTuning::standard(),
        KernelTuning::radeon_8060s_standard_order(),
    ];
    for (name, _) in expert_catalogue() {
        let t = KernelTuning::uniform(name, "std", "std");
        if t.check(None).is_ok_and(|g| g.is_standard()) {
            all.push(t);
        }
    }
    for (name, v) in DenseVariant::catalogue() {
        // The bitfield decoder needs integer weights; the profile of the release has it, and
        // the list of its kernels is made with this switch as well.
        if v.same_bits_as_standard() && !matches!(v, DenseVariant::Tile { bfe: true, .. }) {
            all.push(KernelTuning::uniform("std", name, name));
        }
    }
    all
}

#[test]
fn every_form_of_a_product_is_fused() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let dir = std::path::Path::new(&dir);
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let covered = |name: &String| moe_vk::fuse::covers(&format!("// generated kernel: {name}\n"));
    let mut families = BTreeSet::new();
    for tuning in tunings() {
        let name = tuning.name.clone();
        let mut fma = tuning.clone();
        fma.fast.insert("mul_add".into(), "fma".into());
        let plain = kernels(dir, tuning).unwrap_or_else(|e| panic!("{name}: {e}"));
        // Refused is not enough: these forms are to be measured with the switch.
        let fused = kernels(dir, fma.clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
        // The same kernels, and the covered ones all with the new rounding.
        let want: BTreeSet<String> = plain
            .iter()
            .map(|k| {
                if covered(k) {
                    format!("{k}/fma")
                } else {
                    k.clone()
                }
            })
            .collect();
        assert_eq!(fused, want, "{name}");
        let products = plain.iter().filter(|k| covered(k));
        families.extend(
            products
                .clone()
                .map(|k| k.split('/').next().unwrap().to_owned()),
        );
        println!("{name}: {} products, all fused", products.count());
        // One that is forgotten stands out.
        moe_vk::fuse::forget(Some("trunk-prod/"));
        let forgotten = kernels(dir, fma).unwrap();
        assert!(
            moe_vk::fuse::forget(None) > 0 && forgotten != want,
            "{name}"
        );
    }
    println!("{families:?}");
    for family in ["trunk-prod", "trunk-dual", "expert-up", "expert-down"] {
        assert!(families.contains(family), "{family} was never asked for");
    }
}
