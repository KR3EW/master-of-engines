//! The counters of the driver that describe how good the drafts were: scored tokens per depth
//! and per claimed confidence, and passes whose draft rows were all thrown away.

use moe_draft::toy::{NoisePicker, ToyConfig, ToyModel};
use moe_draft::{
    CLAIM_BINS, Driver, DriverConfig, LookupConfig, LookupSource, Policy, StopRules, generate,
};

fn run(policy: Policy, temperature: f32) -> (Vec<u32>, moe_draft::Stats) {
    let model = ToyModel::new(ToyConfig::default());
    let picker = NoisePicker {
        seed: 11,
        temperature,
    };
    let cfg = DriverConfig {
        policy,
        ..DriverConfig::default()
    };
    let mut driver = Driver::new(model, picker, cfg);
    driver
        .add_source(Box::new(LookupSource::new(LookupConfig::default())))
        .unwrap();
    driver
        .start(1, &[3, 1, 4, 1, 5, 9, 2, 6], StopRules::max_new_tokens(400))
        .unwrap();
    driver.run().unwrap();
    (
        driver.generated(1).unwrap().to_vec(),
        driver.stats().clone(),
    )
}

#[test]
fn scored_tokens_are_counted_per_depth_and_per_claim() {
    for policy in [Policy::Gate, Policy::FixedDepth(3), Policy::All] {
        let (_, stats) = run(policy, 0.8);
        let mut scored_any = 0;
        for source in &stats.sources {
            let by_depth: u64 = source.scored_by_depth.iter().sum();
            let by_claim: u64 = source.scored_by_claim.iter().sum();
            let hits_depth: u64 = source.scored_hits_by_depth.iter().sum();
            let hits_claim: u64 = source.scored_hits_by_claim.iter().sum();
            // Every scored token is in both tables.
            assert_eq!(by_depth, by_claim, "{policy:?} {}", source.name);
            assert_eq!(hits_depth, hits_claim, "{policy:?} {}", source.name);
            assert!(hits_claim <= by_claim);
            if by_claim > 0 {
                assert_eq!(source.scored_by_claim.len(), 3 * CLAIM_BINS);
                // Depth 1 fills the first block of bins as often as the depth table says.
                let first: u64 = source.scored_by_claim[..CLAIM_BINS].iter().sum();
                assert_eq!(first, source.scored_by_depth[0]);
                for (n, h) in source
                    .scored_by_claim
                    .iter()
                    .zip(&source.scored_hits_by_claim)
                {
                    assert!(h <= n);
                }
            }
            scored_any += by_claim;
        }
        assert!(scored_any > 0, "{policy:?}: nothing was scored");
    }
}

/// Writes 300 tokens greedily with the model's own draft head at a fixed depth.
fn with_draft_head(accuracy: f64, depth: usize) -> moe_draft::Stats {
    let model = ToyModel::new(ToyConfig {
        mtp_depth: 3,
        mtp_accuracy: accuracy,
        ..ToyConfig::default()
    });
    let picker = NoisePicker {
        seed: 11,
        temperature: 0.0,
    };
    let cfg = DriverConfig {
        policy: Policy::FixedDepth(depth),
        ..DriverConfig::default()
    };
    let (_, _, stats) = generate(
        model,
        picker,
        cfg,
        Vec::new(),
        1,
        &[3, 1, 4, 1, 5, 9, 2, 6],
        StopRules::max_new_tokens(300),
    )
    .unwrap();
    stats
}

#[test]
fn fruitless_passes_are_passes_whose_draft_rows_all_failed() {
    // Without drafts there is nothing to throw away.
    let (plain, off) = run(Policy::Off, 0.8);
    assert_eq!(off.fruitless_passes, 0);
    assert_eq!(off.passes, 400);
    for policy in [Policy::Gate, Policy::FixedDepth(2), Policy::All] {
        let (tokens, stats) = run(policy, 0.8);
        assert_eq!(tokens, plain, "{policy:?}");
        assert!(stats.fruitless_passes <= stats.passes);
        // A fruitless pass threw rows away; a pass that accepted a draft row is not fruitless.
        assert!(stats.fruitless_passes <= stats.discarded_rows);
        if stats.draft_rows > 0 && stats.accepted_draft_rows == 0 {
            assert!(stats.fruitless_passes > 0);
        }
    }
    // A draft head that is always wrong: every pass with its draft row is fruitless.
    let wrong = with_draft_head(0.0, 1);
    assert_eq!(wrong.accepted_draft_rows, 0);
    assert_eq!(wrong.tokens, wrong.passes);
    assert!(wrong.draft_rows > 250, "{wrong:?}");
    assert_eq!(wrong.fruitless_passes, wrong.draft_rows);
    // One that is always right: none is.
    let right = with_draft_head(1.0, 2);
    assert!(right.accepted_draft_rows > 150, "{right:?}");
    assert_eq!(right.discarded_rows, 0);
    assert_eq!(right.fruitless_passes, 0);
}
