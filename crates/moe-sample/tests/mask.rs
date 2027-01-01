//! Draws with a token mask against the definition: a forbidden token has probability zero.

use moe_grammar::{MaskError, TokenMask};
use moe_sample::mask::{OutputMask, masked_logits, sample_masked};
use moe_sample::{Error, SamplerParams, sample, sample_sparse};

const VOCAB: usize = 300;
const END: u32 = 299;
const OPEN: u32 = 200;
const CLOSE: u32 = 201;

/// Allows the tokens that are `step` (mod 7) at step `step`; may end after every third token.
/// OPEN is allowed at the start, and up to CLOSE everything but multiples of ten.
#[derive(Clone, Default)]
struct Steps {
    seen: Vec<u32>,
}

impl Steps {
    fn open(&self) -> bool {
        self.seen.first() == Some(&OPEN) && !self.seen.contains(&CLOSE)
    }
    fn fits(&self, token: u32) -> bool {
        if self.open() {
            return !token.is_multiple_of(10) && token != END;
        }
        token % 7 == self.seen.len() as u32 % 7 || (self.seen.is_empty() && token == OPEN)
    }
}

impl TokenMask for Steps {
    fn fill(&mut self, allowed: &mut [u64]) {
        allowed.fill(0);
        for t in (0..VOCAB as u32).filter(|&t| t != END && self.fits(t)) {
            allowed[t as usize / 64] |= 1 << (t % 64);
        }
    }
    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        if !self.fits(token) {
            return Err(MaskError::Rejected { token });
        }
        self.seen.push(token);
        Ok(())
    }
    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        let available = self.seen.len();
        let left = available.checked_sub(tokens);
        let left = left.ok_or(MaskError::Rollback {
            asked: tokens,
            available,
        })?;
        self.seen.truncate(left);
        Ok(())
    }
    fn may_end(&self) -> bool {
        !self.open() && !self.seen.is_empty() && self.seen.len().is_multiple_of(3)
    }
    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

fn logits(seed: u64) -> Vec<f32> {
    (0..VOCAB as u64)
        .map(|t| ((t * 7919 + seed * 104_729) % 1009) as f32 / 100.0)
        .collect()
}

fn settings() -> Vec<SamplerParams> {
    let narrow = SamplerParams {
        temperature: 0.9,
        top_k: 9,
        top_p: 0.8,
        min_p: 0.05,
        logit_bias: vec![(7, 4.0), (14, f32::NEG_INFINITY)],
    };
    vec![
        SamplerParams::greedy(),
        SamplerParams::default(),
        SamplerParams::temperature(1.5),
        narrow,
    ]
}

/// The reference sampler, given the allowed tokens alone, draws the same.
#[test]
fn a_masked_draw_is_the_draw_among_the_allowed_tokens() {
    for params in settings() {
        for seed in 0..200 {
            let row = logits(seed);
            let fits = |t: &u32| (u64::from(*t) * 31 + seed) % 5 < 2;
            let tokens: Vec<u32> = (0..VOCAB as u32).filter(fits).collect();
            let mut allowed = vec![0u64; VOCAB.div_ceil(64)];
            for &t in &tokens {
                allowed[t as usize / 64] |= 1 << (t % 64);
            }
            let own: Vec<f32> = tokens.iter().map(|&t| row[t as usize]).collect();
            let want = sample_sparse(&tokens, &own, &params, seed, 5).unwrap();
            let got = sample_masked(&row, &allowed, &params, seed, 5).unwrap();
            assert_eq!(got, want, "{params:?} seed {seed}");
        }
    }
}

#[test]
fn a_full_mask_changes_no_bit() {
    let row = logits(3);
    let all = vec![u64::MAX; VOCAB.div_ceil(64)];
    let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&masked_logits(&row, &all).unwrap()), bits(&row));
    for params in settings() {
        let want = sample(&row, &params, 1, 2);
        assert_eq!(sample_masked(&row, &all, &params, 1, 2), want);
    }
}

#[test]
fn an_empty_mask_and_a_wrong_length_are_errors() {
    let row = logits(1);
    let p = SamplerParams::default();
    let none = vec![0u64; VOCAB.div_ceil(64)];
    assert_eq!(
        sample_masked(&row, &none, &p, 0, 0),
        Err(Error::NoCandidates)
    );
    assert_eq!(
        sample_masked(&row, &none[1..], &p, 0, 0),
        Err(Error::LengthMismatch {
            expected: 5,
            actual: 4
        })
    );
}

/// The end token has the largest logit all the time and is drawn only where the mask may end.
#[test]
fn the_end_is_allowed_only_where_the_mask_may_end() {
    let mut output = OutputMask::new(Box::new(Steps::default())).follow(VOCAB, &[END]);
    let mut row = logits(9);
    row[END as usize] = 1e6;
    for step in 0..10u64 {
        let token = output
            .draw(&row, &SamplerParams::greedy(), 0, step)
            .unwrap()
            .token;
        assert_eq!(token == END, step > 0 && step % 3 == 0, "step {step}");
        let next = if token == END { step as u32 % 7 } else { token };
        output.accept(next).unwrap();
        output.keep();
    }
}

#[test]
fn what_is_rolled_back_leaves_no_trace() {
    let begin = OutputMask::new(Box::new(Steps::default()));
    let mut a = begin.follow(VOCAB, &[END]);
    let mut b = begin.follow(VOCAB, &[END]);
    a.accept(7).unwrap();
    b.accept(7).unwrap();
    a.keep();
    b.keep();
    a.accept(8).unwrap();
    a.accept(9).unwrap();
    // A refused token changes nothing either.
    assert!(a.accept(9).is_err());
    assert_eq!(a.ahead(), 2);
    a.rollback(1).unwrap();
    assert!(a.allows(9) && !a.allows(8));
    a.rollback(0).unwrap();
    assert_eq!(a.allowed().to_vec(), b.allowed().to_vec());
    // Behind what is kept nobody goes back.
    a.rollback(0).unwrap();
    assert!(a.allows(8));
}

/// In a free stretch the draw is that without a mask, unless it hits a forbidden token.
#[test]
fn a_free_stretch_is_drawn_as_without_a_mask() {
    let mask = OutputMask::new(Box::new(Steps::default())).with_free(false, &[OPEN], &[CLOSE]);
    let mut output = mask.follow(VOCAB, &[END]);
    assert!(!output.is_free());
    output.accept(OPEN).unwrap();
    assert!(output.is_free());
    let params = SamplerParams::default();
    let mut forbidden = 0;
    for position in 0..400 {
        let row = logits(position);
        let plain = sample(&row, &params, 4, position).unwrap();
        let drawn = output.draw(&row, &params, 4, position).unwrap();
        if output.allows(plain.token) {
            assert_eq!(drawn, plain);
        } else {
            forbidden += 1;
            let masked = output.mask(&row).unwrap();
            assert_eq!(drawn, sample(&masked, &params, 4, position).unwrap());
        }
    }
    assert!(forbidden > 10, "{forbidden}");
    output.accept(CLOSE).unwrap();
    assert!(!output.is_free());
    output.rollback(1).unwrap();
    assert!(output.is_free());
    output.rollback(0).unwrap();
    assert!(!output.is_free());
}
