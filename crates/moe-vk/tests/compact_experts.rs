//! `prefill.compact_experts` on the driver that computes nothing: what a start allocates shrinks
//! by exactly what the memory plan says, and every setting that uses the place given up is
//! refused before anything is allocated for prompts.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::Backend as _;
use moe_vk::backend::{VkBackend, VkOptions, runtime_estimate};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::prefill::f16::PrefillRounding;
use moe_vk::prefill::f16::check::AuditPlan;
use moe_vk::prefill::f16::pair::Choice;
use moe_vk::prefill::run::PrefillOptions;

type Set = fn(&mut PrefillOptions);

/// Rows of a chunk, and of the rest it may take along.
const ROWS: [u32; 2] = [512, 64];

/// `records`: the experts lie as the profile has them.
fn options(records: bool, set: Set) -> VkOptions {
    let kernels = if records {
        KernelTuning::radeon_8060s_g128()
    } else {
        KernelTuning::from_json(&serde_json::json!({"moe_kernel_tuning": 1})).unwrap()
    };
    let mut options = VkOptions {
        max_context: 4096,
        prefill_chunk: ROWS[0],
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        kernels: Some(kernels),
        record_sources: true,
        // The buffers for prompts with the start, as the profile has it.
        prefill_first: true,
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    options.device.cooperative = true;
    options.prefill.rounding = PrefillRounding::DeviceF16;
    options.prefill.pair = Some(Choice::H128v);
    options.prefill.tail_rows = ROWS[1];
    set(&mut options.prefill);
    options
}

fn open(options: &VkOptions) -> Result<VkBackend, String> {
    let dir = Checkpoint::RealExperts.dir().unwrap();
    VkBackend::open(&dir, options.clone()).map_err(|e| e.to_string())
}

/// Bytes on the device after the start, and bytes of the plan.
fn bytes(options: &VkOptions) -> (u64, u64) {
    let b = open(options).unwrap();
    let plan = runtime_estimate(b.desc(), options);
    (b.gpu().allocated_bytes(), plan.iter().map(|p| p.1).sum())
}

#[test]
fn a_start_takes_what_the_plan_says_and_nothing_uses_the_place_given_up() {
    if Checkpoint::RealExperts.dir().is_none() {
        return;
    }
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let pairs = u64::from(ROWS[0] + ROWS[1]) * 10;
    // Two values to a word: 4096 of a row, or 4480 with the spare ones.
    let sets: [(Set, Set, u64); 2] = [
        (|_| {}, |o| o.compact_experts = true, 4096 - 4096 / 2),
        (
            |o| o.expert_space = true,
            |o| (o.expert_space, o.compact_experts) = (true, true),
            4096 - 4480 / 2,
        ),
    ];
    for (usual, compact, words) in sets {
        let (usual, compact) = (options(true, usual), options(true, compact));
        let (was, is) = (bytes(&usual), bytes(&compact));
        let less = pairs * words * 4;
        println!("compact_experts: {less} bytes less, {was:?} to {is:?}");
        assert_eq!((was.0 - is.0, was.1 - is.1), (less, less));
    }
    let refused: [(bool, Set); 5] = [
        (true, |o| o.small_experts = true),
        (true, |o| o.small_experts_rows = 768),
        (true, |o| o.audit = Some(AuditPlan::default())),
        (true, |o| o.pair = Some(Choice::H128x)),
        (false, |_| {}),
    ];
    for (i, (records, set)) in refused.into_iter().enumerate() {
        // Alone it starts: the switch is what is refused.
        let mut with = options(records, set);
        open(&with).unwrap_or_else(|e| panic!("{i}: {e}"));
        with.prefill.compact_experts = true;
        let e = open(&with).map(|_| ()).unwrap_err();
        assert!(
            e.contains("compact_experts needs the pair h128v"),
            "{i}: {e}"
        );
    }
    // A running backend has its memory plan already.
    let mut b = open(&options(true, |_| {})).unwrap();
    let to = options(true, |o| o.compact_experts = true);
    let e = b.switch_to(&to).unwrap_err().to_string();
    assert!(e.contains("compact_experts needs a new start"), "{e}");
    // Adding or removing spare values changes a compact buffer's size too.
    for space in [false, true] {
        let mut from = to.clone();
        from.prefill.expert_space = space;
        let mut b = open(&from).unwrap();
        let mut changed = from.clone();
        changed.prefill.expert_space = !space;
        let e = b.switch_to(&changed).unwrap_err().to_string();
        assert!(e.contains("compact_experts needs a new start"), "{e}");
        b.switch_to(&from).unwrap();
    }
}
