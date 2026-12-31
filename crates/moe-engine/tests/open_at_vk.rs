//! Conversations on the Vulkan backend keep their state while the rounds of a later proof
//! ([`VkBackend::prove_later`]) take its programs and buffers away and open conversations of
//! their own.
//!
//! Needs a Vulkan device and `MOE_TINY_MODEL_DIR`; skips otherwise.

use moe_core::Backend;
use moe_core::prefill::PrefillRequest;
use moe_engine::{Engine, EngineConfig, Finish, Policy, Request, SamplerParams};
use moe_vk::backend::memory::GrowOptions;
use moe_vk::backend::{LaterProof, VkBackend, VkOptions};

const PROVEN: u64 = 1024;

fn open() -> Option<VkBackend> {
    open_with(None)
}

/// Memory that grows in these sizes, the first of them the proven one.
fn growing() -> GrowOptions {
    GrowOptions {
        tokens: 16_384,
        host_reserve: 0,
        host_floor: 0,
        classes: vec![PROVEN as u32, 2048, 4096],
        segment_pages: 4,
        idle_release: None,
        draft_window: None,
        machine: None,
    }
}

fn open_with(grow: Option<GrowOptions>) -> Option<VkBackend> {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP open_at_vk: MOE_TINY_MODEL_DIR is not set");
        return None;
    };
    let mut options = VkOptions {
        max_context: 4096,
        max_pass_rows: 32,
        prefill_chunk: 1024,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    options.hold(4, 1);
    options.device.sparse_buffers = grow.is_some();
    options.grow = grow;
    match VkBackend::open(std::path::Path::new(&dir), options) {
        Ok(vk) => Some(vk),
        Err(e) => {
            eprintln!("SKIP open_at_vk: no usable Vulkan backend ({e})");
            None
        }
    }
}

fn tokens(seed: u32, n: u32) -> Vec<u32> {
    (0..n)
        .map(|i| 1000 + (seed.wrapping_mul(7919).wrapping_add(i * i * 31 + i * 17)) % 100_000)
        .collect()
}

/// What the rounds of a server do to the backend: programs gone, a long prompt read.
struct Rounds(u32);
impl LaterProof for Rounds {
    fn round(&mut self, vk: &mut VkBackend) -> moe_vk::Result<bool> {
        self.0 += 1;
        vk.warm_mode(self.0 < 3);
        let c = 1 << 40;
        vk.open(c)?;
        let mut task = vk.prefill_begin(PrefillRequest {
            conversation: c,
            tokens: tokens(9, 3000),
            options: moe_core::PassOptions { mtp_context: true },
            checkpoints_at: vec![3000],
            outputs: Vec::new(),
            chunk: 1024,
        })?;
        while !vk.prefill_step(&mut task)?.done {}
        vk.close(c)?;
        Ok(self.0 == 3)
    }
    fn serve(&mut self, vk: &mut VkBackend) -> moe_vk::Result<()> {
        vk.warm_mode(false);
        Ok(())
    }
}

/// The same where memory grows: a prompt for each longer size, beside the conversations.
struct Sizes(u32);
impl LaterProof for Sizes {
    fn round(&mut self, vk: &mut VkBackend) -> moe_vk::Result<bool> {
        self.0 += 1;
        vk.warm_mode(self.0 < 3);
        let c = 1 << 40;
        for class in vk.further_classes() {
            vk.warm_prefill_class(class)?;
            vk.open(c)?;
            let mut task = vk.prefill_begin(PrefillRequest {
                conversation: c,
                tokens: tokens(9, 1100),
                options: moe_core::PassOptions { mtp_context: true },
                checkpoints_at: vec![1100],
                outputs: Vec::new(),
                chunk: 1024,
            })?;
            while !vk.prefill_step(&mut task)?.done {}
            vk.close(c)?;
        }
        vk.end_warm_classes()?;
        Ok(self.0 == 3)
    }
    fn serve(&mut self, vk: &mut VkBackend) -> moe_vk::Result<()> {
        vk.warm_mode(false);
        Ok(())
    }
}

#[test]
fn an_answer_goes_on_with_the_same_tokens_after_the_rounds() {
    same_tokens(None);
}

#[test]
fn growing_memory_gives_the_same_tokens_after_its_rounds() {
    same_tokens(Some(growing()));
}

fn same_tokens(grow: Option<GrowOptions>) {
    let answers = [false, true].map(|staged| {
        let mut vk = open_with(grow.clone())?;
        if staged && grow.is_some() {
            vk.prove_later(PROVEN, 1, Box::new(Sizes(0)));
        } else if staged {
            vk.prove_later(PROVEN, 2, Box::new(Rounds(0)));
        }
        let engine = Engine::start(
            vk,
            EngineConfig {
                draft: Policy::Gate,
                max_active: 1,
                max_held: 4,
                max_rows_per_pass: 8,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        // The second one passes the proven length while it is written.
        let answers: Vec<Vec<u32>> = [(1, 300, 20), (2, 980, 80), (3, 2000, 20)]
            .into_iter()
            .map(|(seed, prompt, answer)| {
                let request = Request {
                    seed: Some(5),
                    sampler: SamplerParams::default(),
                    ..Request::new(tokens(seed, prompt), answer)
                };
                let (tokens, end) = engine.generate(request).unwrap().collect().unwrap();
                assert_eq!(end.finish, Finish::Length);
                tokens
            })
            .collect();
        assert_eq!(engine.stats().ready_up_to_tokens, None);
        Some(answers)
    });
    assert_eq!(answers[0], answers[1]);
}

/// The backend itself refuses what is not proven, whatever its caller asks for.
#[test]
fn the_backend_refuses_a_prompt_beyond_the_proof() {
    let Some(mut vk) = open() else {
        return;
    };
    vk.prove_later(PROVEN, 2, Box::new(Rounds(0)));
    vk.open(1).unwrap();
    let mut read = |n: u32| {
        vk.prefill_begin(PrefillRequest {
            conversation: 1,
            tokens: tokens(4, n),
            options: moe_core::PassOptions { mtp_context: true },
            checkpoints_at: Vec::new(),
            outputs: Vec::new(),
            chunk: 1024,
        })
        .map(|_| ())
        .map_err(|e| e.to_string())
    };
    let refused = read(PROVEN as u32 + 1).unwrap_err();
    assert!(refused.contains("proven"), "{refused}");
    read(PROVEN as u32).unwrap();
}

/// Prompts read in one chunk count together: a chunk of more rows than were proven is refused
/// even if each prompt is short, and one prompt that is too long is an error.
#[test]
fn prompts_read_together_stay_within_the_proof() {
    let Some(mut vk) = open() else {
        return;
    };
    vk.prove_later(PROVEN, 2, Box::new(Rounds(0)));
    vk.open(1).unwrap();
    vk.open(2).unwrap();
    // A round has run: the first request after it finds the backend serving again.
    vk.prove_longer().unwrap();
    let ask = |n: [u32; 2]| {
        [(1, n[0]), (2, n[1])].map(|(conversation, n)| PrefillRequest {
            conversation,
            tokens: tokens(conversation as u32, n),
            options: moe_core::PassOptions { mtp_context: true },
            checkpoints_at: Vec::new(),
            outputs: Vec::new(),
            chunk: 1024,
        })
    };
    assert!(vk.prefill_begin_joint(&ask([500, 500])).unwrap().is_none());
    assert!(!vk.prefill_options().is_some_and(|o| o.profile));
    assert!(vk.prefill_begin_joint(&ask([40, 1025])).is_err());
}
