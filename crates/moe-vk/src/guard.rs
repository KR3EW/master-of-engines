//! The kernel of the submission guard (see [`crate::device::DeviceConfig::submission_guard`]):
//! one invocation copies a word of binding 1 to another, `w[p2] = w[p1]`.
//! The SPIR-V is compiled from [`GUARD_GLSL`] and kept here, so that the guard
//! works without a shader compiler.

/// The source of [`GUARD_SPIRV`].
pub const GUARD_GLSL: &str = r#"#version 450
layout(local_size_x = 1) in;
layout(push_constant) uniform PC { uint p[16]; } pc;
layout(std430, set = 0, binding = 1) buffer G { uint w[]; } g;
void main() {
    g.w[pc.p[2]] = g.w[pc.p[1]];
}
"#;

/// `glslc -fshader-stage=compute --target-env=vulkan1.1 -O` of [`GUARD_GLSL`].
pub const GUARD_SPIRV: [u32; 191] = [
    0x07230203, 0x00010300, 0x000d000b, 0x00000020, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
    0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000007, 0x00000006, 0x00000004, 0x00030047,
    0x00000008, 0x00000002, 0x00050048, 0x00000008, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
    0x0000000a, 0x00000021, 0x00000001, 0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047,
    0x0000000e, 0x00000006, 0x00000004, 0x00030047, 0x0000000f, 0x00000002, 0x00050048, 0x0000000f,
    0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000001f, 0x0000000b, 0x00000019, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x0003001d, 0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007, 0x00040020, 0x00000009,
    0x0000000c, 0x00000008, 0x0004003b, 0x00000009, 0x0000000a, 0x0000000c, 0x00040015, 0x0000000b,
    0x00000020, 0x00000001, 0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x0004002b, 0x00000006,
    0x0000000d, 0x00000010, 0x0004001c, 0x0000000e, 0x00000006, 0x0000000d, 0x0003001e, 0x0000000f,
    0x0000000e, 0x00040020, 0x00000010, 0x00000009, 0x0000000f, 0x0004003b, 0x00000010, 0x00000011,
    0x00000009, 0x0004002b, 0x0000000b, 0x00000012, 0x00000002, 0x00040020, 0x00000013, 0x00000009,
    0x00000006, 0x0004002b, 0x0000000b, 0x00000016, 0x00000001, 0x00040020, 0x00000019, 0x0000000c,
    0x00000006, 0x00040017, 0x0000001d, 0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x0000001e,
    0x00000001, 0x0006002c, 0x0000001d, 0x0000001f, 0x0000001e, 0x0000001e, 0x0000001e, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00060041, 0x00000013,
    0x00000014, 0x00000011, 0x0000000c, 0x00000012, 0x0004003d, 0x00000006, 0x00000015, 0x00000014,
    0x00060041, 0x00000013, 0x00000017, 0x00000011, 0x0000000c, 0x00000016, 0x0004003d, 0x00000006,
    0x00000018, 0x00000017, 0x00060041, 0x00000019, 0x0000001a, 0x0000000a, 0x0000000c, 0x00000018,
    0x0004003d, 0x00000006, 0x0000001b, 0x0000001a, 0x00060041, 0x00000019, 0x0000001c, 0x0000000a,
    0x0000000c, 0x00000015, 0x0003003e, 0x0000001c, 0x0000001b, 0x000100fd, 0x00010038,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hazard::{Access, spirv_access};

    /// The module reads and writes binding 1 and nothing else (what the
    /// source says). That it runs and copies is checked on a device by the
    /// tests of the guard. The words themselves depend on the compiler
    /// version, so they are not compared with a fresh compilation.
    #[test]
    fn spirv_uses_binding_one_only() {
        assert_eq!(GUARD_SPIRV[0], 0x0723_0203);
        let a = spirv_access(&GUARD_SPIRV);
        assert_eq!(
            a[1],
            Access {
                read: true,
                write: true
            }
        );
        for (i, x) in a.iter().enumerate() {
            assert!(i == 1 || *x == Access::default(), "binding {i}: {x:?}");
        }
    }
}
