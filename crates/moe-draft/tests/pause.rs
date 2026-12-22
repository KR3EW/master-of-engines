//! A conversation that is left out of passes for a while: the tokens stay those of a run
//! without a pause, for it and for the others, and it gets no rows while it is paused.

use moe_draft::toy::{NoisePicker, TestRng, ToyConfig, ToyModel};
use moe_draft::{CopyConfig, Driver, DriverConfig, Policy, StopRules, Token};

#[test]
fn a_pause_changes_no_token() {
    let toy = ToyConfig {
        mtp_depth: 2,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 5,
        temperature: 0.8,
    };
    let mut paused_passes = 0;
    for run in 0..300u64 {
        let mut rng = TestRng(run + 1);
        let cfg = DriverConfig {
            policy: [Policy::Off, Policy::OneOrTwo, Policy::Gate][rng.below(3) as usize],
            max_rows_per_pass: 4,
            copy: CopyConfig::up_to(4),
            ..DriverConfig::default()
        };
        let prompts: Vec<Vec<Token>> = (0..2)
            .map(|c| (0..20 + c * 9).map(|i| (i * 5 + c) % 11).collect())
            .collect();
        let mut want = Vec::new();
        for (c, prompt) in prompts.iter().enumerate() {
            let mut alone = Driver::new(ToyModel::new(toy), picker, cfg);
            alone
                .start(c as u64, prompt, StopRules::max_new_tokens(60))
                .unwrap();
            alone.run().unwrap();
            want.push(alone.generated(c as u64).unwrap().to_vec());
        }
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        driver
            .start(0, &prompts[0], StopRules::max_new_tokens(60))
            .unwrap();
        for _ in 0..rng.below(25) {
            driver.step().unwrap();
        }
        // The other one comes, writes alone to its end, and the first goes on.
        driver.set_paused(0, true);
        let before = driver.generated(0).unwrap().len();
        driver
            .start(1, &prompts[1], StopRules::max_new_tokens(60))
            .unwrap();
        assert_eq!(driver.active(), 1);
        while driver.active() > 0 {
            assert!(driver.step().unwrap().tokens.iter().all(|(c, _)| *c == 1));
            paused_passes += 1;
        }
        assert_eq!(driver.generated(0).unwrap().len(), before);
        assert_eq!(driver.step().unwrap().rows, 0);
        driver.set_paused(0, false);
        driver.run().unwrap();
        for (c, want) in want.iter().enumerate() {
            assert_eq!(driver.generated(c as u64).unwrap(), want, "run {run}, {c}");
        }
    }
    assert!(paused_passes > 1000);
}
