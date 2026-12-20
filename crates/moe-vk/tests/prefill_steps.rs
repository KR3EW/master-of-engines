//! Reading a prompt step by step through the backend interface
//! (`prefill_begin`, `prefill_step`, `prefill_abort`): the prompt goes
//! through the prefill path one submission per step, write passes of another
//! conversation run in between, checkpoints come out as soon as their chunk
//! is done, the logits and draws asked for come out at the end, and an
//! aborted prefill keeps the state of its last checkpoint, from where the
//! rest of the prompt can be read. Every state is compared bit for bit with
//! the same prompt read token by token through the write kernels.
//!
//! Needs a device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use std::sync::Mutex;

use backend_support::Checkpoint;
use moe_core::{
    Backend, ConversationState, PassOptions, PrefillOutput, PrefillRequest, PrefillTask, Row,
    RowRequest,
};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};

/// One device user at a time (the time budget is a statement about it).
static DEVICE: Mutex<()> = Mutex::new(());

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 262_144) as u32
        })
        .collect()
}

fn chain(conv: u64, start: usize, toks: &[u32], logits_last: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: conv,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits: logits_last && i + 1 == toks.len(),
        })
        .collect()
}

/// Same bits up to the sign of a zero; the number of differences.
fn diff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| !(x.to_bits() == y.to_bits() || (**x == 0.0 && **y == 0.0)))
        .count()
}

fn state_diff(a: &ConversationState, b: &ConversationState) -> Vec<String> {
    let mut out = Vec::new();
    assert_eq!(a.tokens, b.tokens, "tokens");
    for (i, (x, y)) in a.gdp.iter().zip(&b.gdp).enumerate() {
        let d = diff(&x.z, &y.z) + diff(&x.window, &y.window);
        if d > 0 {
            out.push(format!("gdp {i}: {d}"));
        }
    }
    for (i, (x, y)) in a.attn.iter().zip(&b.attn).enumerate() {
        let d = diff(&x.k, &y.k) + diff(&x.v, &y.v) + diff(&x.ki, &y.ki);
        if d > 0 {
            out.push(format!("attention {i}: {d}"));
        }
    }
    if diff(&a.last_hidden, &b.last_hidden) > 0 {
        out.push("last hidden".into());
    }
    match (&a.mtp, &b.mtp) {
        (Some(x), Some(y)) => {
            assert_eq!(x.len(), y.len(), "MTP rows");
            let d = diff(&x.k, &y.k) + diff(&x.v, &y.v) + diff(&x.ki, &y.ki);
            if d > 0 {
                out.push(format!("mtp rows: {d}"));
            }
        }
        (None, None) => {}
        _ => out.push("mtp rows on one side only".into()),
    }
    out
}

fn options() -> VkOptions {
    let mut o = VkOptions {
        max_context: 4096,
        max_pass_rows: 128,
        prefill_chunk: 1024,
        ..VkOptions::default()
    };
    // Short submissions, so that a prompt takes many steps.
    o.prefill.budget_s = Some(0.004);
    o.prefill.fill = 1.0;
    o
}

/// The state after `prompt`, read token by token (write path), and the
/// logits of its last row.
fn reference(
    vk: &mut VkBackend,
    conv: u64,
    prompt: &[u32],
    options: &PassOptions,
) -> (ConversationState, Vec<f32>) {
    let threshold = vk.prefill_threshold();
    vk.set_prefill_threshold(0);
    vk.open(conv).unwrap();
    let mut logits = Vec::new();
    let n = prompt.len().div_ceil(128);
    for (k, part) in prompt.chunks(128).enumerate() {
        let out = vk
            .forward(&chain(conv, k * 128, part, k + 1 == n), options)
            .unwrap();
        if k + 1 == n {
            logits = out.logits(part.len() - 1).unwrap().to_vec();
        }
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())
            .unwrap();
    }
    let state = vk.export_state(conv).unwrap();
    vk.close(conv).unwrap();
    vk.set_prefill_threshold(threshold);
    (state, logits)
}

/// One write pass of conversation `conv` at `position`.
fn write_one(vk: &mut VkBackend, conv: u64, position: usize, token: u32) {
    vk.forward(
        &[RowRequest {
            row: Row {
                conversation: conv,
                position: position as u64,
                parent: None,
            },
            token,
            logits: false,
        }],
        &PassOptions::default(),
    )
    .unwrap();
    vk.commit(&[0]).unwrap();
}

#[test]
fn steps_of_the_interface_with_passes_in_between() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "steps_of_the_interface_with_passes_in_between";
    let Some(mut vk) = backend_support::backend(Checkpoint::Tiny, test, options()) else {
        return;
    };
    let prompt = tokens(21, 700);
    let other = tokens(22, 120);
    let plain = PassOptions::default();
    let (want, want_logits) = reference(&mut vk, 11, &prompt, &plain);
    let (want_256, _) = reference(&mut vk, 12, &prompt[..256], &plain);
    let (want_b, _) = reference(&mut vk, 13, &other, &plain);
    // The greedy draw after the prompt, from the reference logits.
    let greedy = SamplerParams::greedy();
    let sampled = SamplerParams::default();
    let want_greedy = moe_core::pick_from_logits(
        &want_logits,
        &moe_core::PickSpec {
            params: &greedy,
            seed: 3,
            position: 700,
        },
    )
    .unwrap()
    .token;
    let want_sampled = moe_core::pick_from_logits(
        &want_logits,
        &moe_core::PickSpec {
            params: &sampled,
            seed: 3,
            position: 700,
        },
    )
    .unwrap()
    .token;

    vk.open(1).unwrap();
    vk.open(2).unwrap();
    vk.forward(&chain(2, 0, &other[..20], false), &plain)
        .unwrap();
    vk.commit(&(0..20).collect::<Vec<_>>()).unwrap();
    let mut request = PrefillRequest {
        conversation: 1,
        tokens: prompt.clone(),
        checkpoints_at: vec![256, 512, 700],
        outputs: vec![PrefillOutput {
            row: 699,
            logits: true,
            pick: Some((greedy.clone(), 3)),
        }],
        options: plain,
        chunk: 256,
    };
    let mut task = vk.prefill_begin(request.clone()).unwrap();
    assert!(task.is_native(), "the prompt goes through the prefill path");
    // A second prompt meanwhile takes the write path.
    vk.open(3).unwrap();
    let second = vk
        .prefill_begin(PrefillRequest {
            conversation: 3,
            tokens: prompt[..40].to_vec(),
            ..PrefillRequest::default()
        })
        .unwrap();
    assert!(!second.is_native());
    vk.prefill_abort(second).unwrap();
    vk.close(3).unwrap();

    let mut steps = 0;
    let mut written = 20;
    let mut checkpoints = Vec::new();
    let mut outputs = Vec::new();
    loop {
        let step = vk.prefill_step(&mut task).unwrap();
        steps += 1;
        assert!(step.read >= step.committed);
        checkpoints.extend(step.checkpoints);
        outputs.extend(step.outputs);
        if step.done {
            assert_eq!(step.committed, 700);
            break;
        }
        assert_eq!(step.committed, 0, "nothing is committed before the end");
        // The conversation being read is not available, the other one is.
        assert!(vk.export_state(1).is_err());
        if written < other.len() {
            write_one(&mut vk, 2, written, other[written]);
            written += 1;
        }
    }
    println!(
        "{test}: {steps} steps, {} tokens of the other conversation in between, {} checkpoints",
        written - 20,
        checkpoints.len()
    );
    assert!(steps >= 10, "{steps} steps");
    assert!(task.is_finished());
    let ds = state_diff(&vk.export_state(1).unwrap(), &want);
    assert!(ds.is_empty(), "{ds:?}");
    // The other conversation as if alone (written to its end afterwards).
    while written < other.len() {
        write_one(&mut vk, 2, written, other[written]);
        written += 1;
    }
    let ds = state_diff(&vk.export_state(2).unwrap(), &want_b);
    assert!(ds.is_empty(), "other conversation: {ds:?}");
    // Logits and draw of the last row.
    assert_eq!(outputs.len(), 1);
    assert_eq!(diff(outputs[0].logits.as_ref().unwrap(), &want_logits), 0);
    assert_eq!(
        outputs[0].pick.as_ref().unwrap().as_ref().unwrap().token,
        want_greedy
    );
    // Checkpoints at 256, 512 and 700; the first returns to the state there.
    let lens: Vec<u64> = checkpoints.iter().map(|(l, _)| *l).collect();
    assert_eq!(lens, [256, 512, 700]);
    vk.rollback(1, &checkpoints[0].1).unwrap();
    let ds = state_diff(&vk.export_state(1).unwrap(), &want_256);
    assert!(ds.is_empty(), "checkpoint at 256: {ds:?}");
    vk.close(1).unwrap();

    // The same with a sampled draw (seed and position as the engine gives).
    vk.open(1).unwrap();
    request.outputs[0].pick = Some((sampled.clone(), 3));
    request.outputs[0].logits = false;
    let mut task = vk.prefill_begin(request).unwrap();
    let mut outputs = Vec::new();
    while !task.is_finished() {
        outputs.extend(vk.prefill_step(&mut task).unwrap().outputs);
    }
    assert!(outputs[0].logits.is_none());
    assert_eq!(
        outputs[0].pick.as_ref().unwrap().as_ref().unwrap().token,
        want_sampled
    );
    vk.close(1).unwrap();
}

/// Reads until the checkpoint at `stop` was handed out and aborts.
fn read_and_abort(vk: &mut VkBackend, task: &mut PrefillTask, stop: u64) -> (u32, Vec<u64>) {
    let mut steps = 0;
    let mut seen = Vec::new();
    loop {
        let step = vk.prefill_step(task).unwrap();
        steps += 1;
        assert!(!step.done, "the prompt ended before the abort");
        seen.extend(step.checkpoints.iter().map(|(l, _)| *l));
        if seen.contains(&stop) {
            // One more step into the next chunk, so that the abort cuts a
            // chunk in the middle.
            let step = vk.prefill_step(task).unwrap();
            assert!(!step.done);
            return (steps + 1, seen);
        }
    }
}

#[test]
fn an_aborted_prefill_keeps_its_last_checkpoint_and_continues() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "an_aborted_prefill_keeps_its_last_checkpoint_and_continues";
    for mtp in [false, true] {
        let Some(mut vk) = backend_support::backend(Checkpoint::Tiny, test, options()) else {
            return;
        };
        let opts = PassOptions { mtp_context: mtp };
        let prompt = tokens(31, 900);
        let (want, _) = reference(&mut vk, 11, &prompt, &opts);
        let (want_512, _) = reference(&mut vk, 12, &prompt[..512], &opts);
        vk.open(1).unwrap();
        let mut task = vk
            .prefill_begin(PrefillRequest {
                conversation: 1,
                tokens: prompt.clone(),
                checkpoints_at: vec![256, 512, 768, 900],
                outputs: Vec::new(),
                options: opts,
                chunk: 256,
            })
            .unwrap();
        assert!(task.is_native());
        let (steps, seen) = read_and_abort(&mut vk, &mut task, 512);
        let committed = vk.prefill_abort(task).unwrap();
        println!(
            "{test} (mtp {mtp}): aborted after {steps} steps at {committed}, checkpoints {seen:?}"
        );
        assert_eq!(committed, 512);
        assert_eq!(vk.committed_len(1), Some(512));
        let ds = state_diff(&vk.export_state(1).unwrap(), &want_512);
        assert!(ds.is_empty(), "after the abort: {ds:?}");
        // The rest of the prompt.
        let mut task = vk
            .prefill_begin(PrefillRequest {
                conversation: 1,
                tokens: prompt[512..].to_vec(),
                checkpoints_at: vec![900],
                outputs: Vec::new(),
                options: opts,
                chunk: 256,
            })
            .unwrap();
        while !task.is_finished() {
            vk.prefill_step(&mut task).unwrap();
        }
        let ds = state_diff(&vk.export_state(1).unwrap(), &want);
        assert!(ds.is_empty(), "continued: {ds:?}");
        // An abort before the first checkpoint leaves the conversation as it
        // was.
        vk.open(2).unwrap();
        let mut task = vk
            .prefill_begin(PrefillRequest {
                conversation: 2,
                tokens: prompt.clone(),
                checkpoints_at: vec![900],
                outputs: Vec::new(),
                options: opts,
                chunk: 512,
            })
            .unwrap();
        vk.prefill_step(&mut task).unwrap();
        assert_eq!(vk.prefill_abort(task).unwrap(), 0);
        assert_eq!(vk.committed_len(2), Some(0));
        let mut task = vk
            .prefill_begin(PrefillRequest {
                conversation: 2,
                tokens: prompt.clone(),
                checkpoints_at: Vec::new(),
                outputs: Vec::new(),
                options: opts,
                chunk: 512,
            })
            .unwrap();
        while !task.is_finished() {
            vk.prefill_step(&mut task).unwrap();
        }
        let ds = state_diff(&vk.export_state(2).unwrap(), &want);
        assert!(ds.is_empty(), "read again: {ds:?}");
    }
}
