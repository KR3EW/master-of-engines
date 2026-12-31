//! Whether the run under the Khronos validation layer notices what it is there for.
//!
//! Two programs with one mistake each, and the same two without it. They run only by name, each in
//! a process and with a log of its own: `.github/scripts/validation-canaries.sh` expects a message
//! for the first two and none for the others. No driver says anything about these mistakes, and
//! lavapipe computes the right numbers with the first one.

mod common;

use moe_vk::device::{BINDINGS, Cmd, GridSrc, PC_WORDS, PipelineId};
use moe_vk::{BufferId, DeviceConfig, Gpu, RunMode};

const WRITE: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) writeonly buffer B { float b[]; };
void main() { b[gl_GlobalInvocationID.x] = float(gl_GlobalInvocationID.x); }
"#;

const COPY: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) readonly buffer A { float a[]; };
layout(std430, set = 0, binding = 2) writeonly buffer B { float b[]; };
layout(push_constant) uniform Push { uint unused; uint from; };
void main() { b[gl_GlobalInvocationID.x] = a[from + gl_GlobalInvocationID.x]; }
"#;

struct Setup {
    gpu: Gpu,
    write: PipelineId,
    copy: PipelineId,
    from: BufferId,
    to: BufferId,
}

fn setup(test: &str) -> Setup {
    let cfg = DeviceConfig::for_test(common::SMALL_SHAPES_MIN_BUFFER_BYTES);
    let (mut gpu, mut kernels) = common::gpu_with(test, cfg).expect("a device and glslc");
    let mut kernel = |gpu: &mut Gpu, name: &str, source: &str| {
        let spirv = kernels.compiler.spirv(source).expect("compile");
        gpu.pipeline(name, &spirv).expect("pipeline")
    };
    Setup {
        write: kernel(&mut gpu, "canary-write", WRITE),
        copy: kernel(&mut gpu, "canary-copy", COPY),
        from: gpu.create_buffer(64 * 4).expect("buffer"),
        to: gpu.create_buffer(64 * 4).expect("buffer"),
        gpu,
    }
}

impl Setup {
    fn dispatch(&self, pipeline: PipelineId, first: u32) -> Cmd {
        let mut buffers = [self.to; BINDINGS];
        buffers[1] = self.from;
        let mut pc = [0; PC_WORDS];
        pc[1] = first;
        Cmd::Dispatch {
            pipeline,
            buffers,
            pc,
            grid: GridSrc::Fixed([1, 1, 1]),
        }
    }

    fn run(mut self, commands: Vec<Cmd>) -> Vec<f32> {
        let rec = self.gpu.record(&[commands]).expect("record");
        self.gpu.run(&rec, RunMode::Measured).expect("run");
        self.gpu.free_recorded(rec);
        self.gpu.read_f32(self.to, 0, 64).expect("read")
    }
}

fn counted() -> Vec<f32> {
    (0..64).map(|i| i as f32).collect()
}

/// The check of this crate would refuse the list before the layer sees it, so this one needs
/// `MOE_VK_CHECK_BARRIERS=0`.
#[test]
#[ignore = "wrong on purpose, for the run under the validation layer"]
fn canary_read_without_a_barrier() {
    let s = setup("canary_read_without_a_barrier");
    let list = vec![s.dispatch(s.write, 0), s.dispatch(s.copy, 0)];
    s.run(list);
}

#[test]
#[ignore = "the healthy twin of a canary, for the run under the validation layer"]
fn healthy_read_behind_a_barrier() {
    let s = setup("healthy_read_behind_a_barrier");
    let list = vec![s.dispatch(s.write, 0), Cmd::Barrier, s.dispatch(s.copy, 0)];
    assert_eq!(s.run(list), counted());
}

/// Reads one float behind the last one of the buffer.
#[test]
#[ignore = "wrong on purpose, for the run under the validation layer"]
fn canary_read_behind_the_end() {
    let s = setup("canary_read_behind_the_end");
    let list = vec![s.dispatch(s.write, 0), Cmd::Barrier, s.dispatch(s.copy, 1)];
    s.run(list);
}
