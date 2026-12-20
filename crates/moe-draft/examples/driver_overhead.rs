//! Measures what the driver itself costs per pass (proposals, merging,
//! gate, acceptance, scoring) with a model that does no work.
//!
//! Run with `cargo run --release -p moe-draft --example driver_overhead`.

use std::convert::Infallible;
use std::time::Instant;

use moe_draft::{
    ConversationId, CostTable, DraftRequest, Driver, DriverConfig, LookupConfig, LookupSource,
    ModelDraft, Row, RowModel, StopRules, Token, TokenPicker,
};

/// Returns a token that only depends on the position: text with period
/// `period`, so the lookup source is right all the time, except at every
/// `glitch`-th position.
struct NullModel {
    period: u64,
    glitch: u64,
}

impl RowModel for NullModel {
    type Error = Infallible;

    fn vocab_size(&self) -> u32 {
        262_144
    }

    fn prefill(&mut self, _c: ConversationId, _t: &[Token]) -> Result<(), Infallible> {
        Ok(())
    }

    fn run_pass(
        &mut self,
        rows: &[Row],
        _picker: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), Infallible> {
        picked.clear();
        picked.extend(rows.iter().map(|r| {
            let p = r.position + 1;
            if p.is_multiple_of(self.glitch) {
                (p % 1000) as Token + 5000
            } else {
                (p % self.period) as Token
            }
        }));
        Ok(())
    }

    fn commit(
        &mut self,
        _accepted: &[u32],
        _requests: &[DraftRequest],
        _drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), Infallible> {
        Ok(())
    }

    fn release(&mut self, _c: ConversationId) {}
}

struct NoPicker;

impl TokenPicker for NoPicker {
    fn pick(&self, _c: ConversationId, _p: u64, _l: &[f32]) -> Token {
        0
    }
}

fn run(conversations: u64, glitch: u64, tokens: u64) {
    let cfg = DriverConfig {
        max_rows_per_pass: 32,
        cost: CostTable::planning_baseline(),
        ..DriverConfig::default()
    };
    let mut driver = Driver::new(NullModel { period: 97, glitch }, NoPicker, cfg);
    driver
        .add_source(Box::new(LookupSource::new(LookupConfig::default())))
        .expect("one source");
    for c in 0..conversations {
        driver
            .start(c, &[1, 2, 3], StopRules::max_new_tokens(tokens))
            .expect("fresh conversation");
    }
    let t = Instant::now();
    driver.run().expect("null model");
    let elapsed = t.elapsed();
    let s = driver.stats();
    println!(
        "| {conversations} | {glitch} | {} | {:.1} | {:.2} | {:.2} | {:.0} |",
        s.passes,
        s.rows as f64 / s.passes as f64,
        s.tokens as f64 / s.passes as f64,
        elapsed.as_secs_f64() * 1e6 / s.passes as f64,
        elapsed.as_nanos() as f64 / s.tokens as f64,
    );
}

fn main() {
    println!(
        "| conversations | wrong draft every | passes | rows per pass | tokens per pass | driver time per pass (us) | per token (ns) |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    run(1, 1_000_000_007, 200_000);
    run(1, 13, 200_000);
    run(1, 3, 200_000);
    run(8, 13, 50_000);
    run(16, 13, 50_000);
}
