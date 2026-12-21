//! GDP state over the rows of a chunk with many small workgroups: the time
//! loop stays sequential, the rows of the state matrices run side by side.
//!
//! # Structure of the recurrence
//!
//! Per row (token) and head the state step reads the state matrix `Z`
//! (`Dv x Dk`), decays it by `gamma`, applies `J` Householder steps and reads
//! it out with the query. Every operation on `Z` touches one state row at a
//! time: the step of row `r` needs the keys, the query and the scalars of
//! the head (shared by all rows) and the value `v[j][r]` and gate `g[r]` of
//! its own row, but never another state row. So the `H * Dv` state rows of
//! a layer are independent units; only the time (the token rows of the
//! chunk) is sequential, and inside one step the `J + 1` sweeps over a state
//! row are sequential (each needs the dot product of the sweep before).
//!
//! Everything that does not depend on the state (norms of keys and query,
//! `gamma`, `sigmoid(beta)`, `silu(gate)`, the output norm) is computed
//! before or after the loop, in parallel over the token rows.
//!
//! # Kernels
//!
//! * [`GdpSeqKey`]: one workgroup holds [`GdpSeqPlan::group_rows`] state rows;
//!   each state row is owned by [`GdpSeqPlan::lanes`] lanes (1, 2 or 4) and
//!   stays in registers over all rows of the chunk. No barrier, no shared
//!   memory; with 2 or 4 lanes the partial sums meet through quad swaps of
//!   the subgroup. Lane `l` of a row holds the columns
//!   `4c + l * (4 / lanes) + m`, so the four partial sums of the write
//!   kernel's `vec4` accumulator keep their order (see `moe_twin::gdp_seq`). The Householder updates of
//!   a step are kept between the sweeps (the write kernel recomputes them
//!   from the decayed state with the same additions).
//! * [`GdpPackKey`] (with [`GdpSeqPlan::packed`]): before the loop, per token
//!   row and head, the norms of keys and query (the write kernel's lanes and
//!   tree), the normalised keys and query in the lane-major order of the
//!   sequential kernel (each lane reads its values as consecutive `vec4`),
//!   `gamma`, `sigmoid(beta)` and `silu(gate)`, all written in place over the
//!   projections of the row (which nothing else reads).
//! * Without packing the sequential kernel reads the projections as they
//!   are, the norms of [`super::kern::PfKey::GdpPrep`], and evaluates the
//!   elementary functions in the loop.
//! * The norm of the read-out is [`super::kern::PfKey::GdpPost`].
//!
//! Push constants of the sequential kernel are those of the state kernel
//! of [`super::kern`] (p1 projection base, p2 stride, p3 parameter base, p4
//! source slot, p5 offset of the layer's matrices, p6 read-out base, p7
//! stride, p8 destination slot, p9 snapshot table, p10 first row, p11 rows,
//! p12 norm base, p13 norm stride). Bindings: 1 state pool `float`, 2 work
//! `vec4` (read), 3 work `float` (read-out), 4 parameters, 5 work `float`
//! (read).

use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use crate::mathfn;
use moe_twin::trunk::GdpShape;
use std::fmt::Write as _;

/// Plan of the sequential kernel. Changes no bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpSeqPlan {
    /// Lanes per state row: 1, 2 or 4 (2 and 4 need quad operations of
    /// the subgroup; see [`quad_support`]).
    pub lanes: u32,
    /// State rows per workgroup (the workgroup has `lanes * group_rows`
    /// lanes, 8 to 64).
    pub group_rows: u32,
    /// Prepare keys, query and scalars before the loop
    /// ([`GdpPackKey`]); otherwise the loop reads the projections.
    pub packed: bool,
    /// Generate the loop body unrolled, the lane's part of the state row as
    /// separate `vec4` variables (otherwise arrays indexed in loops, which a
    /// driver may keep in scratch memory).
    pub unroll: bool,
    /// Load the inputs of the next row while the current one is computed
    /// (registers; only with `packed` and `unroll`).
    pub ahead: bool,
    /// Required subgroup size of the sequential kernel (`0`: the driver's
    /// choice; `32` or `64` through `VK_EXT_subgroup_size_control`, where
    /// the device offers it). Changes no bit.
    pub wave: u32,
    /// The convolution already normalised and packed keys and query
    /// ([`super::gdpconv::ConvKernel::Fused`] with the same lanes); the
    /// preparation only computes the per-head scalars. Must be paired with
    /// that convolution ([`super::gdpfuse::paired`]).
    pub prepacked: bool,
}

impl GdpSeqPlan {
    /// Default of the prefill path (measured best on the Mac; the self test
    /// measures the others on a device).
    pub const DEFAULT: GdpSeqPlan = GdpSeqPlan {
        lanes: 4,
        group_rows: 8,
        packed: true,
        unroll: true,
        ahead: false,
        wave: 0,
        prepacked: false,
    };

    /// What the kernels of the plan need from the device: with two or four
    /// lanes per state row the lanes combine their sums by quad operations
    /// ([`crate::requires`]); the lane index comes from the subgroup
    /// built-ins either way.
    pub fn requires(&self) -> crate::requires::Requires {
        lanes_requires(self.lanes)
    }

    /// Lanes per workgroup.
    pub fn local_size(&self) -> u32 {
        self.lanes * self.group_rows
    }

    /// Workgroups per head.
    pub fn groups_per_head(&self, value_dim: u32) -> u32 {
        value_dim.div_ceil(self.group_rows.max(1))
    }

    /// Checks the plan against a shape.
    pub fn check(&self, shape: &GdpShape) -> Result<()> {
        let ok = matches!(self.lanes, 1 | 2 | 4)
            && self.group_rows > 0
            && (8..=64).contains(&self.local_size())
            && self.local_size().is_power_of_two()
            && shape.key_dim.is_multiple_of(4 * self.lanes)
            && (!self.ahead || (self.packed && self.unroll))
            && matches!(self.wave, 0 | 32 | 64)
            && (!self.prepacked || self.packed);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "sequential GDP kernel: plan {self:?} does not fit key width {}",
                shape.key_dim
            )))
        }
    }

    /// Short name for kernel keys and reports.
    pub fn name(&self) -> String {
        format!(
            "l{}-g{}{}{}{}{}{}",
            self.lanes,
            self.group_rows,
            if self.packed { "-pk" } else { "" },
            if self.unroll { "-u" } else { "" },
            if self.ahead { "-a" } else { "" },
            if self.wave > 0 {
                format!("-w{}", self.wave)
            } else {
                String::new()
            },
            if self.prepacked { "-pp" } else { "" }
        )
    }

    /// The plans the self test compares.
    pub fn candidates() -> Vec<GdpSeqPlan> {
        let mut v = Vec::new();
        for unroll in [false, true] {
            for packed in [false, true] {
                for (lanes, group_rows) in [(1, 8), (1, 32), (2, 16), (4, 8), (4, 16)] {
                    v.push(GdpSeqPlan {
                        lanes,
                        group_rows,
                        packed,
                        unroll,
                        ahead: false,
                        wave: 0,
                        prepacked: false,
                    });
                }
            }
        }
        // The plans that won on the device, with 32-lane waves.
        for (group_rows, ahead) in [(8, true), (16, true), (8, false)] {
            v.push(GdpSeqPlan {
                lanes: 4,
                group_rows,
                packed: true,
                unroll: true,
                ahead,
                wave: 32,
                prepacked: false,
            });
        }
        for (lanes, group_rows) in [(1, 32), (4, 8), (4, 16)] {
            v.push(GdpSeqPlan {
                lanes,
                group_rows,
                packed: true,
                unroll: true,
                ahead: true,
                wave: 0,
                prepacked: false,
            });
        }
        v
    }
}

/// Which kernel computes the GDP state of a prefill chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GdpKernel {
    /// The reference: one workgroup per head, lane `r` owns state row `r`
    /// (the state kernel of [`super::kern`], options `gdp_registers` and
    /// `gdp_split`).
    Head,
    /// Sequential over the rows with one small workgroup per group of state
    /// rows.
    Seq(GdpSeqPlan),
    /// The plan of the device's profile for the chunk size ([`PROFILES`]),
    /// otherwise [`GdpSeqPlan::DEFAULT`].
    Auto,
}

impl GdpKernel {
    /// Short name for reports.
    pub fn name(&self) -> String {
        match self {
            GdpKernel::Head => "head".into(),
            GdpKernel::Seq(p) => format!("seq-{}", p.name()),
            GdpKernel::Auto => "auto".into(),
        }
    }

    /// The kernel for a chunk of `rows` rows on the device `caps`:
    /// [`GdpKernel::Auto`] becomes the profile's plan or the default.
    /// A plan whose needs the device does not meet ([`GdpSeqPlan::requires`])
    /// becomes the per-head kernel (the same bits).
    pub fn resolve(self, caps: &crate::device::Capabilities, rows: u32) -> GdpKernel {
        let k = match self {
            GdpKernel::Auto => GdpKernel::Seq(
                profile(caps)
                    .and_then(|p| pick(p.state, rows))
                    .unwrap_or(GdpSeqPlan::DEFAULT),
            ),
            k => k,
        };
        match k {
            GdpKernel::Seq(plan) if plan.requires().unmet(&caps.limits()).is_some() => {
                GdpKernel::Head
            }
            k => k,
        }
    }
}

/// Plans measured on a device: the best bit-equal plan per chunk size.
/// Changes no bit; only the time.
#[derive(Debug, Clone, Copy)]
pub struct DeviceProfile {
    /// Found in the device name (lower case).
    pub device: &'static str,
    /// Found in the driver name or information (lower case).
    pub driver: &'static str,
    /// GDP state: `(largest chunk rows, plan)`, ascending; larger chunks
    /// take the last entry.
    pub state: &'static [(u32, GdpSeqPlan)],
    /// Convolution over the rows, the same way.
    pub conv: &'static [(u32, super::gdpconv::ConvKernel)],
    /// The state kernel of the profile's plans against the per-head
    /// kernel's rate (`PfCost::gdp_row_s`), with a margin, for the planner.
    pub state_speedup: f64,
}

/// The device profiles.
///
/// Radeon 8060S with RADV (chosen by measurement on the device, every plan
/// bit-equal): the plans with four lanes per state row, prepared inputs and
/// the next row's inputs loaded ahead; the convolution keeps the row kernel,
/// no row-parallel plan was faster there.
pub const PROFILES: &[DeviceProfile] = &[DeviceProfile {
    device: "8060s",
    driver: "radv",
    state: &[(2048, PLAN_L4_G8_AHEAD), (u32::MAX, PLAN_L4_G16_AHEAD)],
    conv: &[(u32::MAX, super::gdpconv::ConvKernel::Rows)],
    state_speedup: 12.0,
}];

/// Four lanes per state row, 8 state rows per workgroup, prepared inputs,
/// unrolled, next row loaded ahead.
pub const PLAN_L4_G8_AHEAD: GdpSeqPlan = GdpSeqPlan {
    lanes: 4,
    group_rows: 8,
    packed: true,
    unroll: true,
    ahead: true,
    wave: 0,
    prepacked: false,
};

/// As [`PLAN_L4_G8_AHEAD`] with 16 state rows per workgroup.
pub const PLAN_L4_G16_AHEAD: GdpSeqPlan = GdpSeqPlan {
    group_rows: 16,
    ..PLAN_L4_G8_AHEAD
};

/// The profile of the device `caps`, if there is one.
pub fn profile(caps: &crate::device::Capabilities) -> Option<&'static DeviceProfile> {
    let name = caps.device_name.to_ascii_lowercase();
    let driver = format!("{} {} {}", caps.driver_name, caps.driver_info, name).to_ascii_lowercase();
    PROFILES
        .iter()
        .find(|p| name.contains(p.device) && driver.contains(p.driver))
}

/// The entry of a profile table for a chunk of `rows` rows.
pub fn pick<T: Copy>(table: &[(u32, T)], rows: u32) -> Option<T> {
    table
        .iter()
        .find(|(max, _)| rows <= *max)
        .or(table.last())
        .map(|(_, t)| *t)
}

/// The sequential kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpSeqKey {
    /// Shape (the kernel ignores `taps`).
    pub shape: GdpShape,
    /// Plan.
    pub plan: GdpSeqPlan,
}

/// The in-place preparation of the projections (unit = token row, x =
/// head).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpPackKey {
    /// Shape (the kernel ignores `taps`).
    pub shape: GdpShape,
    /// Lanes per state row of the sequential kernel (fixes the order).
    pub lanes: u32,
    /// Only the per-head scalars (`gamma`, `sigmoid(beta)`, `silu(gate)`):
    /// keys and query come normalised and packed from the convolution.
    pub scalars: bool,
}

fn offsets(s: &mut String, shape: &GdpShape) {
    let (h, dk, dv, nj) = (shape.heads, shape.key_dim, shape.value_dim, shape.steps);
    let c = shape.channels();
    def(s, "NHEADS", h);
    def(s, "DK", dk);
    def(s, "DV", dv);
    def(s, "NJ", nj);
    def(s, "OFF_K", h * dk);
    def(s, "OFF_V", h * dk * (1 + nj));
    def(s, "OFF_GATE", c);
    def(s, "OFF_DECAY", c + h * dv);
    def(s, "OFF_BETA", c + h * dv + h);
}

fn hexdef(s: &mut String, name: &str, value: f32) {
    let _ = writeln!(
        s,
        "#define {name} uintBitsToFloat(0x{:08x}u)",
        value.to_bits()
    );
}

/// What the kernels with `lanes` lanes per state row need.
pub fn lanes_requires(lanes: u32) -> crate::requires::Requires {
    use crate::requires::{Requires, ops};
    Requires {
        subgroup_ops: if lanes > 1 {
            ops::BASIC | ops::QUAD
        } else {
            ops::BASIC
        },
        ..Requires::NONE
    }
}

fn lane_defs(s: &mut String, key_dim: u32, lanes: u32) {
    def(s, "LANES", lanes);
    def(s, "PER", 4 / lanes);
    def(s, "W", key_dim / lanes);
    def(s, "WG", key_dim / lanes / 4);
}

impl GdpSeqKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        let s = &self.shape;
        format!(
            "pf-gdp-seq/h{}-k{}-v{}-j{}/{}",
            s.heads,
            s.key_dim,
            s.value_dim,
            s.steps,
            self.plan.name()
        )
    }

    /// Workgroups of a dispatch (all state rows of a layer).
    pub fn units(&self) -> u32 {
        self.shape.heads * self.plan.groups_per_head(self.shape.value_dim)
    }

    /// Generates the GLSL source.
    pub fn glsl(&self) -> Result<String> {
        self.shape.check().map_err(|e| Error::Plan(e.to_string()))?;
        self.plan.check(&self.shape)?;
        let mut s = String::new();
        let head = header(self.plan.local_size(), true, &self.id());
        // Extensions must follow `#version` directly.
        let (version, rest) = head.split_once('\n').unwrap_or((&head, ""));
        s.push_str(version);
        s.push('\n');
        if self.plan.lanes > 1 {
            s.push_str("#extension GL_KHR_shader_subgroup_basic : require\n");
            s.push_str("#extension GL_KHR_shader_subgroup_quad : require\n");
        }
        s.push_str(rest);
        offsets(&mut s, &self.shape);
        lane_defs(&mut s, self.shape.key_dim, self.plan.lanes);
        def(&mut s, "GROWS", self.plan.group_rows);
        def(
            &mut s,
            "GPH",
            self.plan.groups_per_head(self.shape.value_dim),
        );
        def(&mut s, "PACKED", u32::from(self.plan.packed));
        s.push_str(&mathfn::glsl());
        if self.plan.unroll {
            s.push_str(SEQ_PRELUDE);
            s.push_str(&self.unrolled_main());
        } else {
            s.push_str(SEQ_BODY);
        }
        Ok(s)
    }

    /// The main function with the loop body written out: one `vec4`
    /// variable per group of four values of the lane's state row, one
    /// variable per scalar.
    fn unrolled_main(&self) -> String {
        let sh = &self.shape;
        let lanes = self.plan.lanes;
        let per = 4 / lanes;
        let wg = sh.key_dim / lanes / 4;
        let nj = sh.steps;
        let packed = self.plan.packed;
        // Offset of flat index i inside the lane's columns (the lane's own
        // offset `l * PER` is added once).
        let col = |i: u32| 4 * (i / per) + i % per;
        let comp = ["x", "y", "z", "w"];
        let mut m = String::new();
        let w = |m: &mut String, line: &str| {
            m.push_str(line);
            m.push('\n');
        };
        w(&mut m, "void main() {");
        w(&mut m, SEQ_MAIN_HEAD);
        w(
            &mut m,
            "    uint zb = (first == 0u ? pc.p[4] : pc.p[8]) + zo + l * PER;",
        );
        for g in 0..wg {
            let e: Vec<String> = (0..4)
                .map(|k| format!("S.s[zb + {}u]", col(4 * g + k)))
                .collect();
            w(&mut m, &format!("    vec4 z{g} = vec4({});", e.join(", ")));
        }
        let ahead = self.plan.ahead;
        // Inputs of one row into variables with the prefix `p` (packed
        // plans with `ahead`).
        let inputs = |m: &mut String, p: &str, row: &str, decl: bool, ind: &str| {
            let t = |ty: &str| {
                if decl {
                    format!("{ty} ")
                } else {
                    String::new()
                }
            };
            let (f, v4) = (t("float"), t("vec4"));
            m.push_str(&format!("{ind}uint {p}yb = pc.p[1] + ({row}) * pc.p[2];\n"));
            m.push_str(&format!("{ind}{f}{p}gamma = R.f[{p}yb + OFF_DECAY + h];\n"));
            m.push_str(&format!(
                "{ind}{f}{p}sg = R.f[{p}yb + OFF_GATE + h * DV + rr];\n"
            ));
            for j in 0..nj {
                m.push_str(&format!(
                    "{ind}{f}{p}b{j} = R.f[{p}yb + OFF_BETA + h * NJ + {j}u];\n"
                ));
                m.push_str(&format!(
                    "{ind}{f}{p}v{j} = R.f[{p}yb + OFF_V + (h * NJ + {j}u) * DV + rr];\n"
                ));
            }
            for j in 0..=nj {
                let b = if j < nj {
                    format!("{p}yb + OFF_K + h * NJ * DK + {}u", j * sh.key_dim)
                } else {
                    format!("{p}yb + h * DK")
                };
                m.push_str(&format!("{ind}uint {p}k{j} = (({b}) + l * W) >> 2u;\n"));
                for g in 0..wg {
                    m.push_str(&format!("{ind}{v4}{p}x{j}_{g} = LDK({p}k{j} + {g}u);\n"));
                }
            }
        };
        if ahead {
            inputs(&mut m, "a", "min(first, max(end, 1u) - 1u)", true, "    ");
        }
        w(&mut m, "    for (uint n = first; n < end; n++) {");
        if ahead {
            inputs(&mut m, "b", "min(n + 1u, end - 1u)", true, "        ");
        }
        w(&mut m, "        uint yb = pc.p[1] + n * pc.p[2];");
        w(&mut m, "        uint qb = yb + h * DK;");
        w(&mut m, "        uint kb = yb + OFF_K + h * NJ * DK;");
        if ahead {
            w(&mut m, "        float gamma = agamma;");
            w(&mut m, "        float sg = asg;");
            for j in 0..nj {
                w(&mut m, &format!("        float b{j} = ab{j};"));
            }
        } else if packed {
            w(&mut m, "        float gamma = R.f[yb + OFF_DECAY + h];");
            w(
                &mut m,
                "        float sg = R.f[yb + OFF_GATE + h * DV + rr];",
            );
            for j in 0..nj {
                w(
                    &mut m,
                    &format!("        float b{j} = R.f[yb + OFF_BETA + h * NJ + {j}u];"),
                );
            }
        } else {
            w(
                &mut m,
                "        precise float da = R.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);",
            );
            w(
                &mut m,
                "        precise float ga = PF(pc.p[3] + h) * det_softplus(da);",
            );
            w(&mut m, "        float gamma = det_exp(ga);");
            w(
                &mut m,
                "        float sg = det_silu(R.f[yb + OFF_GATE + h * DV + rr]);",
            );
            for j in 0..nj {
                w(
                    &mut m,
                    &format!(
                        "        float b{j} = det_sigmoid(R.f[yb + OFF_BETA + h * NJ + {j}u]);"
                    ),
                );
            }
            w(
                &mut m,
                "        uint nb = pc.p[12] + n * pc.p[13] + h * (NJ + 1u);",
            );
            for j in 0..=nj {
                w(&mut m, &format!("        float n{j} = R.f[nb + {j}u];"));
            }
        }
        for j in 0..nj {
            if ahead {
                w(&mut m, &format!("        float v{j} = av{j};"));
            } else {
                w(
                    &mut m,
                    &format!("        float v{j} = R.f[yb + OFF_V + (h * NJ + {j}u) * DV + rr];"),
                );
            }
        }
        // Bases of the key vectors (j < NJ) and of the query (j = NJ).
        for j in 0..=nj {
            let b = if j < nj {
                format!("kb + {}u", j * sh.key_dim)
            } else {
                "qb".to_string()
            };
            let e = if packed {
                format!("(({b}) + l * W) >> 2u")
            } else if lanes == 1 {
                format!("({b}) >> 2u")
            } else {
                format!("({b}) + l * PER")
            };
            w(&mut m, &format!("        uint k{j} = {e};"));
        }
        // The vector j, group g, normalised.
        let load = |j: u32, g: u32| -> String {
            if ahead {
                format!("ax{j}_{g}")
            } else if packed {
                format!("LDK(k{j} + {g}u)")
            } else if lanes == 1 {
                format!("(LDK(k{j} + {g}u) * vec4(n{j}))")
            } else {
                let e: Vec<String> = (0..4)
                    .map(|k| format!("R.f[k{j} + {}u]", col(4 * g + k)))
                    .collect();
                format!("(vec4({}) * vec4(n{j}))", e.join(", "))
            }
        };
        for g in 0..wg {
            w(
                &mut m,
                &format!("        {{ precise vec4 t = vec4(gamma) * z{g}; z{g} = t; }}"),
            );
        }
        for j in 0..nj {
            w(&mut m, &format!("        float c{j};"));
        }
        w(&mut m, "        float gated;");
        for p in 0..=nj {
            w(&mut m, "        {");
            w(
                &mut m,
                match lanes {
                    1 => "            precise vec4 acc = vec4(0.0);",
                    2 => "            precise vec2 acc = vec2(0.0);",
                    _ => "            precise float acc = 0.0;",
                },
            );
            for g in 0..wg {
                if p > 0 {
                    w(
                        &mut m,
                        &format!(
                            "            {{ precise vec4 kh = {}; precise vec4 up = vec4(c{}) * kh; precise vec4 zs = z{g} + up; z{g} = zs; }}",
                            load(p - 1, g),
                            p - 1
                        ),
                    );
                }
                let accs = match lanes {
                    1 => "acc += t;".to_string(),
                    2 => "acc += t.xy; acc += t.zw;".to_string(),
                    _ => comp
                        .iter()
                        .map(|c| format!("acc += t.{c};"))
                        .collect::<Vec<_>>()
                        .join(" "),
                };
                w(
                    &mut m,
                    &format!(
                        "            {{ precise vec4 wv = {}; precise vec4 t = z{g} * wv; {accs} }}",
                        load(p, g)
                    ),
                );
            }
            w(&mut m, SEQ_COMBINE);
            if p < nj {
                w(
                    &mut m,
                    &format!(
                        "            precise float e = v{p} - dt; precise float cf = b{p} * e; c{p} = cf;"
                    ),
                );
            } else {
                w(
                    &mut m,
                    "            precise float gt = dt * sg; gated = gt;",
                );
            }
            w(&mut m, "        }");
        }
        w(
            &mut m,
            "        if (on && l == 0u) F.f[pc.p[6] + n * pc.p[7] + h * DV + r] = gated;",
        );
        let store = |m: &mut String, base: &str, ind: &str| {
            for g in 0..wg {
                for (k, c) in comp.iter().enumerate() {
                    m.push_str(&format!(
                        "{ind}S.s[{base} + {}u] = z{g}.{c};\n",
                        col(4 * g + k as u32)
                    ));
                }
            }
        };
        w(&mut m, "        for (uint q = 0u; q < snaps; q++) {");
        w(
            &mut m,
            "            if (on && P.p[pc.p[9] + 1u + 2u * q] == n) {",
        );
        w(
            &mut m,
            "                uint sb = P.p[pc.p[9] + 2u + 2u * q] + zo + l * PER;",
        );
        store(&mut m, "sb", "                ");
        w(&mut m, "            }");
        w(&mut m, "        }");
        if ahead {
            // The next row's inputs become the current ones.
            let mut a = String::new();
            inputs(&mut a, "a", "0u", false, "        ");
            for line in a.lines() {
                if line.trim_start().starts_with("uint ") {
                    continue;
                }
                let (lhs, _) = line.split_once(" = ").unwrap_or((line, ""));
                let name = lhs.trim();
                w(&mut m, &format!("        {name} = b{};", &name[1..]));
            }
        }
        w(&mut m, "    }");
        w(&mut m, "    if (on) {");
        w(&mut m, "        uint zd = pc.p[8] + zo + l * PER;");
        store(&mut m, "zd", "        ");
        w(&mut m, "    }");
        w(&mut m, "}");
        m
    }
}

impl GdpPackKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        let s = &self.shape;
        format!(
            "pf-gdp-pack/h{}-k{}-v{}-j{}/l{}{}",
            s.heads,
            s.key_dim,
            s.value_dim,
            s.steps,
            self.lanes,
            if self.scalars { "-s" } else { "" }
        )
    }

    /// Lanes per workgroup: those of the write kernel's norms.
    pub fn local_size(&self) -> u32 {
        moe_twin::trunk::gdp_state_local_size(self.shape.value_dim)
    }

    /// Generates the GLSL source.
    pub fn glsl(&self) -> Result<String> {
        self.shape.check().map_err(|e| Error::Plan(e.to_string()))?;
        GdpSeqPlan {
            lanes: self.lanes,
            group_rows: 8,
            packed: true,
            unroll: true,
            ahead: false,
            wave: 0,
            prepacked: false,
        }
        .check(&self.shape)?;
        if self.shape.steps > self.local_size() {
            return Err(Error::Plan("GDP pack: more steps than lanes".into()));
        }
        let mut s = header(self.local_size(), true, &self.id());
        offsets(&mut s, &self.shape);
        lane_defs(&mut s, self.shape.key_dim, self.lanes);
        hexdef(&mut s, "M_KEY_EPS", moe_twin::trunk::GDP_KEY_EPS);
        hexdef(
            &mut s,
            "M_INV_SQRT_DK",
            1.0 / (self.shape.key_dim as f32).sqrt(),
        );
        def(&mut s, "SCALARS_ONLY", u32::from(self.scalars));
        s.push_str(&mathfn::glsl());
        s.push_str(PACK_BODY);
        Ok(s)
    }
}

/// The pipeline of the sequential kernel: with the plan's required
/// subgroup size where the device offers it, otherwise the driver's choice
/// (same bits either way).
pub fn seq_pipeline(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    key: &GdpSeqKey,
) -> Result<crate::device::PipelineId> {
    let wave = key.plan.wave;
    if wave > 0
        && gpu
            .subgroup_size_range()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&wave))
    {
        let spirv = kernels.compiler.spirv(&key.glsl()?)?;
        return gpu.pipeline_with_subgroup_size(&key.id(), &spirv, wave);
    }
    super::ops::pipeline(gpu, kernels, &super::kern::PfKey::GdpSeq(*key))
}

/// Whether the device offers quad operations of the subgroup in compute
/// shaders (needed by plans with 2 or 4 lanes per state row). Asked once
/// per process from the device the kernels run on (`MOE_VK_DEVICE`).
pub fn quad_support() -> bool {
    static Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Q.get_or_init(|| super::coop::subgroup_quad().unwrap_or(false))
}

/// The plan to use on this device: plans with more than one lane per state
/// row fall back to one lane without quad operations.
pub fn usable(plan: GdpSeqPlan, shape: &GdpShape) -> GdpSeqPlan {
    let mut p = plan;
    if p.lanes > 1 && !quad_support() {
        p.group_rows = (p.group_rows * p.lanes).min(64);
        p.lanes = 1;
    }
    while p.lanes > 1 && p.check(shape).is_err() {
        p.lanes /= 2;
        p.group_rows *= 2;
    }
    p
}

/// Where the sequential GDP stages of one layer read and write (word
/// offsets of the prefill work buffer and the state pool).
#[derive(Debug, Clone, Copy)]
pub struct SeqStages {
    /// State pool (binding 1).
    pub pool: crate::device::BufferId,
    /// Work buffer.
    pub work: crate::device::BufferId,
    /// Parameter buffer (snapshot table, small tensors).
    pub params: crate::device::BufferId,
    /// Projections: base and stride.
    pub proj: (u32, u32),
    /// Norms of keys and query (unpacked plans): base and stride.
    pub norms: (u32, u32),
    /// Read-out: base and stride.
    pub gated: (u32, u32),
    /// Parameter base of the layer (`-exp(A_log)`, `dt_bias`, output gain).
    pub params_base: u32,
    /// Base of the slot read before the first row.
    pub src_slot: u32,
    /// Base of the slot written.
    pub dst_slot: u32,
    /// Offset of the layer's state matrices inside a slot.
    pub z_offset: u32,
    /// Snapshot table base in the parameter buffer.
    pub snap_base: u32,
    /// Rows of the chunk.
    pub rows: u32,
    /// Largest number of rows of a chunk.
    pub max_rows: u32,
    /// Speed of the plan against the per-head kernel's rate in
    /// [`super::ops::PfCost::gdp_row_s`] (`None`: [`SEQ_SPEEDUP_ESTIMATE`]).
    pub speedup: Option<f64>,
}

/// The planner's estimate of a row of the sequential kernel: the state
/// kernel's rate divided by this factor until the device measured it.
pub const SEQ_SPEEDUP_ESTIMATE: f64 = 4.0;

/// The stages of the GDP state of one layer with a sequential plan:
/// preparation (pack or norms), the sequential kernel (cut along the rows),
/// the norm of the read-out.
#[allow(clippy::too_many_arguments)]
pub fn seq_pieces(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    label: &str,
    shape: GdpShape,
    eps: f32,
    plan: GdpSeqPlan,
    at: &SeqStages,
    cost: &super::ops::PfCost,
) -> Result<Vec<super::ops::Piece>> {
    use super::kern::PfKey;
    use super::ops::{Cut, Live, Piece, pipeline, work};
    use crate::device::PC_WORDS;
    let units_piece = |stage, live| Piece {
        cut: Cut::Units,
        ..Piece::plain(stage, live)
    };
    let mut out = Vec::new();
    let mut pc = [0u32; PC_WORDS];
    pc[1] = at.proj.0;
    pc[2] = at.proj.1;
    pc[3] = at.params_base;
    pc[12] = at.norms.0;
    pc[13] = at.norms.1;
    let prep_key = if plan.packed {
        PfKey::GdpPack(GdpPackKey {
            shape,
            lanes: plan.lanes,
            scalars: plan.prepacked,
        })
    } else {
        PfKey::GdpPrep {
            heads: shape.heads,
            key_dim: shape.key_dim,
            value_dim: shape.value_dim,
            steps: shape.steps,
        }
    };
    let prep = pipeline(gpu, kernels, &prep_key)?;
    out.push(units_piece(
        work(
            format!("{label} {}", if plan.packed { "pack" } else { "norms" }),
            prep,
            [at.work, at.work, at.work, at.params, at.params],
            pc,
            shape.heads,
            at.max_rows,
            cost.bytes(f64::from(shape.proj_rows()) * 8.0),
            true,
        ),
        Live::Rows,
    ));
    let key = GdpSeqKey { shape, plan };
    let pipe = seq_pipeline(gpu, kernels, &key)?;
    let mut pc = [0u32; PC_WORDS];
    pc[1] = at.proj.0;
    pc[2] = at.proj.1;
    pc[3] = at.params_base;
    pc[4] = at.src_slot;
    pc[5] = at.z_offset;
    pc[6] = at.gated.0;
    pc[7] = at.gated.1;
    pc[8] = at.dst_slot;
    pc[9] = at.snap_base;
    pc[10] = 0;
    pc[11] = at.rows;
    pc[12] = at.norms.0;
    pc[13] = at.norms.1;
    let units = key.units();
    out.push(Piece {
        stage: work(
            format!("{label} state"),
            pipe,
            [at.pool, at.work, at.work, at.params, at.work],
            pc,
            1,
            units,
            0.0,
            true,
        ),
        cut: Cut::Rows,
        live: Live::Fixed(units),
        row_seconds: cost.gdp_row_s / at.speedup.unwrap_or(SEQ_SPEEDUP_ESTIMATE),
        weight_bytes: 0,
        macs_per_row: 0,
    });
    let post = pipeline(
        gpu,
        kernels,
        &PfKey::GdpPost {
            heads: shape.heads,
            value_dim: shape.value_dim,
            eps_bits: eps.to_bits(),
        },
    )?;
    let mut pc = [0u32; PC_WORDS];
    pc[3] = at.params_base;
    pc[6] = at.gated.0;
    pc[7] = at.gated.1;
    out.push(units_piece(
        work(
            format!("{label} read-out norm"),
            post,
            [at.work, at.work, at.work, at.params, at.params],
            pc,
            shape.heads,
            at.max_rows,
            cost.bytes(f64::from(shape.gate_len()) * 8.0),
            true,
        ),
        Live::Rows,
    ));
    Ok(out)
}

/// The inputs of one GDP layer over a chunk, for comparisons and
/// measurements without a model.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerCase {
    /// Shape.
    pub shape: GdpShape,
    /// Rows of the chunk.
    pub rows: u32,
    /// Projections after the convolution, `rows` rows of
    /// [`LayerCase::proj_stride`] words.
    pub proj: Vec<f32>,
    /// State before the first row (`H * Dv * Dk`).
    pub z0: Vec<f32>,
    /// `-exp(A_log)` per head.
    pub neg_exp_a: Vec<f32>,
    /// `dt_bias` per head.
    pub dt_bias: Vec<f32>,
    /// Gain of the read-out norm, `H * Dv`.
    pub out_gain: Vec<f32>,
    /// Snapshots after these rows (0-based).
    pub snapshots: Vec<u32>,
}

impl LayerCase {
    /// Words per projection row.
    pub fn proj_stride(shape: &GdpShape) -> u32 {
        shape.proj_rows().next_multiple_of(4)
    }

    /// Random inputs (deterministic in `seed`).
    pub fn random(shape: GdpShape, rows: u32, seed: u64, snapshots: &[u32]) -> LayerCase {
        let h = shape.heads as usize;
        let stride = Self::proj_stride(&shape) as usize;
        let proj = crate::synth::random_vec(rows as usize * stride, 1.0, seed);
        let z0 = crate::synth::random_vec(shape.z_len() as usize, 0.5, seed + 1);
        let a = crate::synth::random_vec(h, 1.0, seed + 2);
        let b = crate::synth::random_vec(h, 1.0, seed + 3);
        let g = crate::synth::random_vec(h * shape.value_dim as usize, 0.3, seed + 4);
        LayerCase {
            shape,
            rows,
            proj,
            z0,
            neg_exp_a: a.iter().map(|x| -0.2 - 0.5 * x.abs()).collect(),
            dt_bias: b,
            out_gain: g.iter().map(|x| 1.0 + x).collect(),
            snapshots: snapshots.to_vec(),
        }
    }

    /// The small tensors in the twin's form.
    pub fn params(&self) -> moe_twin::trunk::GdpParams {
        moe_twin::trunk::GdpParams {
            read_factors: vec![],
            norm_gain: vec![],
            taps: vec![],
            neg_exp_a: self.neg_exp_a.clone(),
            dt_bias: self.dt_bias.clone(),
            out_gain: self.out_gain.clone(),
            keep: vec![],
            write: vec![],
        }
    }
}

/// `case` as the fused convolution leaves it: keys and query normalised and
/// packed for `lanes` lanes per state row, the per-head scalars raw (for
/// plans with [`GdpSeqPlan::prepacked`]).
pub fn prepack_case(case: &LayerCase, lanes: u32) -> LayerCase {
    let s = &case.shape;
    let stride = LayerCase::proj_stride(s) as usize;
    let pr = s.proj_rows() as usize;
    let c = s.channels() as usize;
    let p = case.params();
    let mut out = case.clone();
    for row in out.proj.chunks_mut(stride) {
        let mut r = row[..pr].to_vec();
        moe_twin::gdp_seq::pack_ref(s, lanes as usize, &p, &mut r);
        row[..c].copy_from_slice(&r[..c]);
    }
    out
}

/// What [`run_layer`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerRun {
    /// Inputs of the output projection, `rows` rows of `H * Dv`.
    pub out: Vec<f32>,
    /// State after the last row.
    pub z: Vec<f32>,
    /// State after every snapshot row.
    pub snaps: Vec<Vec<f32>>,
    /// Seconds per stage (median over the rounds): preparation (0 if
    /// none), state, read-out norm (0 if none).
    pub stage_s: [f64; 3],
    /// The fastest round per stage (on a shared machine the better
    /// estimate of the kernel alone).
    pub stage_min_s: [f64; 3],
    /// Longest submission of all runs (first run and rounds).
    pub longest_s: f64,
}

/// The kernel of every stage (preparation, state, read-out norm) and its
/// commands.
type StageCmds = (
    [Option<super::kern::PfKey>; 3],
    [Vec<crate::device::Cmd>; 3],
);

struct LayerRig {
    pool: crate::gdp::GdpStatePool,
    work: crate::device::BufferId,
    params: crate::device::BufferId,
    ctl: crate::device::BufferId,
    stride: u32,
    gate: (u32, u32),
    norms: (u32, u32),
    pb: u32,
    pool_size: u64,
}

/// Bytes of the buffers [`run_layer`] creates for `case`: state pool, work,
/// parameters, control.
pub fn layer_bytes(case: &LayerCase) -> [u64; 4] {
    let s = &case.shape;
    let stride = LayerCase::proj_stride(s);
    let gs = s.gate_len().next_multiple_of(4);
    let ns = (s.heads * (s.steps + 1)).next_multiple_of(4);
    let slots = 2 + case.snapshots.len() as u64;
    let pool = u64::from(s.layer_words()) * slots * 4;
    let work = u64::from(case.rows) * u64::from(stride + gs + ns) * 4;
    let table = (1 + 2 * case.snapshots.len() as u32).next_multiple_of(4);
    let params = u64::from(table + 2 * s.heads + s.gate_len()) * 4 + 64;
    [pool, work, params, 64]
}

impl LayerRig {
    fn new(
        gpu: &mut crate::device::Gpu,
        case: &LayerCase,
        ledger: &mut crate::variant::rig::Ledger,
    ) -> Result<LayerRig> {
        let s = &case.shape;
        let stride = LayerCase::proj_stride(s);
        let gs = s.gate_len().next_multiple_of(4);
        let ns = (s.heads * (s.steps + 1)).next_multiple_of(4);
        let rows = case.rows;
        let gate = (rows * stride, gs);
        let norms = (rows * (stride + gs), ns);
        let bytes = layer_bytes(case);
        // The pool is not created through the ledger; it is counted here.
        let pool_size = bytes[0].next_multiple_of(16);
        if pool_size >= ledger.per_buffer || ledger.held + pool_size > ledger.limit {
            return Err(Error::Range(format!(
                "state pool of {pool_size} bytes exceeds the memory limits"
            )));
        }
        let pool = crate::gdp::GdpStatePool::new(gpu, *s, 1, 2 + case.snapshots.len() as u32)?;
        ledger.held += pool_size;
        ledger.peak = ledger.peak.max(ledger.held);
        let mut made = Vec::new();
        let mut created = || -> Result<[crate::device::BufferId; 3]> {
            for &b in &bytes[1..] {
                made.push(ledger.create(gpu, b, false)?);
            }
            Ok([made[0], made[1], made[2]])
        };
        let [work, params, ctl] = match created() {
            Ok(x) => x,
            Err(e) => {
                for b in made {
                    ledger.destroy(gpu, b);
                }
                ledger.held = ledger.held.saturating_sub(pool_size);
                pool.free(gpu);
                return Err(e);
            }
        };
        let table = (1 + 2 * case.snapshots.len() as u32).next_multiple_of(4);
        let pb = table;
        Ok(LayerRig {
            pool,
            work,
            params,
            ctl,
            stride,
            gate,
            norms,
            pb,
            pool_size,
        })
    }

    fn upload(&self, gpu: &mut crate::device::Gpu, case: &LayerCase) -> Result<()> {
        let s = &case.shape;
        let window = vec![0f32; (s.channels() * (s.taps - 1)) as usize];
        self.pool.import(
            gpu,
            0,
            &[moe_twin::trunk::GdpLayerData {
                z: case.z0.clone(),
                window,
            }],
        )?;
        gpu.write_f32(self.work, 0, &case.proj)?;
        let mut t = vec![case.snapshots.len() as u32];
        for (i, &r) in case.snapshots.iter().enumerate() {
            t.push(r);
            t.push(self.pool.slot_base(2 + i as u32));
        }
        gpu.write_u32(self.params, 0, &t)?;
        let mut p = case.neg_exp_a.clone();
        p.extend_from_slice(&case.dt_bias);
        p.extend_from_slice(&case.out_gain);
        gpu.write_f32(self.params, u64::from(self.pb), &p)?;
        gpu.write_u32(self.ctl, 0, &[1, 1, 1, 0, 1, case.rows, 0, 0])
    }

    /// The stages of `kernel` as commands: preparation, state segments,
    /// read-out norm (each `None` if the kernel has no such stage).
    fn commands(
        &self,
        gpu: &mut crate::device::Gpu,
        kernels: &mut crate::kernels::Kernels,
        case: &LayerCase,
        kernel: GdpKernel,
        seg_rows: u32,
    ) -> Result<StageCmds> {
        use super::kern::PfKey;
        use super::ops::pipeline;
        use crate::device::{BINDINGS, Cmd, GridSrc, PC_WORDS};
        let s = case.shape;
        let rows = case.rows;
        let kernel = kernel.resolve(gpu.caps(), rows);
        let mut base = [0u32; PC_WORDS];
        base[1] = 0;
        base[2] = self.stride;
        base[3] = self.pb;
        base[4] = self.pool.slot_base(0);
        base[5] = self.pool.z_offset(0);
        base[6] = self.gate.0;
        base[7] = self.gate.1;
        base[8] = self.pool.slot_base(1);
        base[9] = 0;
        base[12] = self.norms.0;
        base[13] = self.norms.1;
        let side = |b5| {
            let mut b = [self.ctl; BINDINGS];
            b[1] = self.work;
            b[2] = self.work;
            b[3] = self.work;
            b[4] = self.params;
            b[5] = b5;
            b
        };
        let (prep, state, post, units, b5) = match kernel {
            GdpKernel::Head => {
                // The reference with norms inside (registers) and the split
                // form are both reachable through `PrefillOptions`; here the
                // reference is the default form.
                let st = PfKey::GdpState {
                    heads: s.heads,
                    key_dim: s.key_dim,
                    value_dim: s.value_dim,
                    steps: s.steps,
                    eps_bits: 1e-5f32.to_bits(),
                    zreg: true,
                    split: false,
                };
                (None, st, None, s.heads, self.params)
            }
            GdpKernel::Seq(plan) => {
                let prep = if plan.packed {
                    PfKey::GdpPack(GdpPackKey {
                        shape: s,
                        lanes: plan.lanes,
                        scalars: plan.prepacked,
                    })
                } else {
                    PfKey::GdpPrep {
                        heads: s.heads,
                        key_dim: s.key_dim,
                        value_dim: s.value_dim,
                        steps: s.steps,
                    }
                };
                let key = GdpSeqKey { shape: s, plan };
                let post = PfKey::GdpPost {
                    heads: s.heads,
                    value_dim: s.value_dim,
                    eps_bits: 1e-5f32.to_bits(),
                };
                (
                    Some(prep),
                    PfKey::GdpSeq(key),
                    Some(post),
                    key.units(),
                    self.work,
                )
            }
            GdpKernel::Auto => return Err(Error::Plan("GDP kernel not resolved".into())),
        };
        let keys = [prep, Some(state), post];
        let row_grid = GridSrc::Fixed([s.heads, rows, 1]);
        let mut out: [Vec<Cmd>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        if let Some(k) = prep {
            out[0].push(Cmd::Dispatch {
                pipeline: pipeline(gpu, kernels, &k)?,
                buffers: side(self.params),
                pc: base,
                grid: row_grid,
            });
        }
        let sp = match &state {
            PfKey::GdpSeq(k) => seq_pipeline(gpu, kernels, k)?,
            _ => pipeline(gpu, kernels, &state)?,
        };
        let mut b = side(b5);
        b[1] = self.pool.buffer;
        let seg = seg_rows.clamp(1, rows.max(1));
        let mut first = 0;
        while first < rows {
            let mut pc = base;
            pc[10] = first;
            pc[11] = seg.min(rows - first);
            if first > 0 {
                out[1].push(Cmd::Barrier);
            }
            out[1].push(Cmd::Dispatch {
                pipeline: sp,
                buffers: b,
                pc,
                grid: GridSrc::Fixed([1, units, 1]),
            });
            first += seg;
        }
        if let Some(k) = post {
            out[2].push(Cmd::Dispatch {
                pipeline: pipeline(gpu, kernels, &k)?,
                buffers: side(self.params),
                pc: base,
                grid: row_grid,
            });
        }
        Ok((keys, out))
    }

    fn free(self, gpu: &mut crate::device::Gpu, ledger: &mut crate::variant::rig::Ledger) {
        for b in [self.work, self.params, self.ctl] {
            ledger.destroy(gpu, b);
        }
        ledger.held = ledger.held.saturating_sub(self.pool_size);
        self.pool.free(gpu);
    }

    /// The word ranges a dispatch of `key` with push constants `pc` and
    /// `units` workgroups touches, from the kernels' index formulas.
    fn spans(
        &self,
        case: &LayerCase,
        key: &super::kern::PfKey,
        pc: &[u32; crate::device::PC_WORDS],
        units: u32,
    ) -> Result<Vec<crate::variant::rig::Span>> {
        use super::kern::PfKey;
        use crate::variant::rig::Span;
        let s = &case.shape;
        let w = u64::from;
        let (h, dv) = (w(s.heads), w(s.value_dim));
        let zlen = w(s.z_len());
        let proj = w(s.proj_rows());
        let norms = h * w(s.steps + 1);
        let snaps = case.snapshots.len() as u64;
        // Rows `first..end` of a region with base `b`, stride `st`, width `wd`.
        let rows = |b: u32, st: u32, first: u32, end: u32, wd: u64| -> (u64, u64) {
            if end <= first {
                (w(b), w(b))
            } else {
                (w(b) + w(first) * w(st), w(b) + w(end - 1) * w(st) + wd)
            }
        };
        let mut v = vec![Span::read(0, w(pc[0]) * 8, w(pc[0]) * 8 + 8)];
        let table = Span::read(4, w(pc[9]), w(pc[9]) + 1 + 2 * snaps);
        let all = case.rows;
        let state = |v: &mut Vec<Span>| {
            let (first, end) = (pc[10], pc[10] + pc[11]);
            let src = if first == 0 { pc[4] } else { pc[8] };
            v.push(Span::read(1, w(src) + w(pc[5]), w(src) + w(pc[5]) + zlen));
            v.push(Span::write(
                1,
                w(pc[8]) + w(pc[5]),
                w(pc[8]) + w(pc[5]) + zlen,
            ));
            for i in 0..snaps {
                let b = w(self.pool.slot_base(2 + i as u32)) + w(pc[5]);
                v.push(Span::write(1, b, b + zlen));
            }
            let (a, b) = rows(pc[1], pc[2], first, end, proj);
            v.push(Span::read(2, a, b));
            let (c, d) = rows(pc[6], pc[7], first, end, h * dv);
            v.push(Span::write(3, c, d));
            v.push(table);
            (a, b, first, end)
        };
        match key {
            PfKey::GdpPack(_) | PfKey::GdpPrep { .. } => {
                if units != s.heads {
                    return Err(Error::Range("prep: grid x must be the heads".into()));
                }
                let (a, b) = rows(pc[1], pc[2], 0, all, proj);
                v.push(Span::write(3, a, b));
                if matches!(key, PfKey::GdpPack(_)) {
                    v.push(Span::read(4, w(pc[3]), w(pc[3]) + 2 * h));
                } else {
                    let (a, b) = rows(pc[12], pc[13], 0, all, norms);
                    v.push(Span::write(3, a, b));
                }
            }
            PfKey::GdpPost { .. } => {
                let (a, b) = rows(pc[6], pc[7], 0, all, h * dv);
                v.push(Span::write(3, a, b));
                v.push(Span::read(4, w(pc[3]), w(pc[3]) + 2 * h + h * dv));
            }
            PfKey::GdpSeq(k) => {
                if units != k.units() {
                    return Err(Error::Range("state: grid must be the units".into()));
                }
                let (a, b, first, end) = state(&mut v);
                v.push(Span::read(5, a, b));
                if !k.plan.packed {
                    v.push(Span::read(4, w(pc[3]), w(pc[3]) + 2 * h));
                    let (a, b) = rows(pc[12], pc[13], first, end, norms);
                    v.push(Span::read(5, a, b));
                }
            }
            PfKey::GdpState { .. } => {
                if units != s.heads {
                    return Err(Error::Range("state: grid must be the heads".into()));
                }
                let (a, b, _, _) = state(&mut v);
                v.push(Span::read(3, a, b));
                v.push(Span::read(4, w(pc[3]), w(pc[3]) + 2 * h + h * dv));
            }
            _ => return Err(Error::Range("no span formulas for this kernel".into())),
        }
        Ok(v)
    }

    /// Checks every dispatch of `cmds` (built from `keys`) against the
    /// buffer sizes before anything runs; returns the ranges checked.
    fn check(
        &self,
        gpu: &crate::device::Gpu,
        case: &LayerCase,
        keys: &[Option<super::kern::PfKey>; 3],
        cmds: &[Vec<crate::device::Cmd>; 3],
    ) -> Result<usize> {
        use crate::device::{Cmd, GridSrc};
        let mut n = 0;
        for (stage, c) in cmds.iter().enumerate() {
            let Some(key) = &keys[stage] else { continue };
            for cmd in c {
                if let Cmd::Dispatch {
                    buffers, pc, grid, ..
                } = cmd
                {
                    let GridSrc::Fixed(g) = grid else {
                        return Err(Error::Range("indirect grid in a layer run".into()));
                    };
                    // The row stages run one workgroup per row (y) and head (x).
                    if stage != 1 && g[1] != case.rows {
                        return Err(Error::Range("row stage: grid y must be the rows".into()));
                    }
                    let units = if stage == 1 { g[1] } else { g[0] };
                    let d = crate::variant::rig::Dispatch {
                        kernel: 0,
                        buffers: *buffers,
                        pc: *pc,
                        grid: *g,
                    };
                    let spans = self.spans(case, key, pc, units)?;
                    n += crate::variant::rig::check_spans(gpu, &d, &spans, &key.id())?;
                }
            }
        }
        Ok(n)
    }
}

/// Runs the GDP state of one layer over `case` with `kernel`, the state
/// part cut into `segments` submissions (the state stays in the
/// destination slot between them), and reads back the read-out, the state
/// and the snapshots. Every stage is then run `rounds` more times for the
/// times in [`LayerRun::stage_s`] (on the data the first run left; the
/// values change, the work does not).
pub fn run_layer(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    case: &LayerCase,
    kernel: GdpKernel,
    segments: u32,
    rounds: usize,
) -> Result<LayerRun> {
    let mut ledger = crate::variant::rig::Ledger::search();
    let seg = case.rows.div_ceil(segments.max(1));
    run_layer_in(gpu, kernels, case, kernel, seg, rounds, &mut ledger)
}

/// [`run_layer`] with the state cut into submissions of `seg_rows` rows and
/// every buffer counted in `ledger` (its limits hold). Every dispatch's
/// buffer ranges are computed on the host and checked against the buffer
/// sizes before anything runs.
pub fn run_layer_in(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    case: &LayerCase,
    kernel: GdpKernel,
    seg_rows: u32,
    rounds: usize,
    ledger: &mut crate::variant::rig::Ledger,
) -> Result<LayerRun> {
    let rig = LayerRig::new(gpu, case, ledger)?;
    let r = (|| -> Result<LayerRun> {
        let (keys, cmds) = rig.commands(gpu, kernels, case, kernel, seg_rows)?;
        rig.check(gpu, case, &keys, &cmds)?;
        rig.upload(gpu, case)?;
        let mut longest = 0f64;
        for c in &cmds {
            if c.is_empty() {
                continue;
            }
            // One submission per state segment, like the planner cuts.
            let subs: Vec<Vec<crate::device::Cmd>> = c
                .split(|x| matches!(x, crate::device::Cmd::Barrier))
                .map(|x| x.to_vec())
                .collect();
            let st = gpu.run_once(&subs)?;
            longest = longest.max(st.longest_s);
        }
        let s = &case.shape;
        let gl = s.gate_len() as usize;
        let all = gpu.read_f32(
            rig.work,
            u64::from(rig.gate.0),
            (case.rows * rig.gate.1) as usize,
        )?;
        let out: Vec<f32> = all
            .chunks(rig.gate.1 as usize)
            .flat_map(|row| row[..gl].to_vec())
            .collect();
        let z = rig.pool.export(gpu, 1)?.remove(0).z;
        let mut snaps = Vec::new();
        for i in 0..case.snapshots.len() {
            snaps.push(rig.pool.export(gpu, 2 + i as u32)?.remove(0).z);
        }
        let mut stage_s = [0f64; 3];
        let mut stage_min_s = [0f64; 3];
        if rounds > 0 {
            for (i, c) in cmds.iter().enumerate() {
                if c.is_empty() {
                    continue;
                }
                // One submission per segment, the time is their sum.
                let subs: Vec<Vec<crate::device::Cmd>> = c
                    .split(|x| matches!(x, crate::device::Cmd::Barrier))
                    .map(|x| x.to_vec())
                    .collect();
                let mut t = Vec::new();
                for _ in 0..rounds {
                    let st = gpu.run_once(&subs)?;
                    longest = longest.max(st.longest_s);
                    t.push(st.seconds.iter().sum::<f64>());
                }
                t.sort_by(|a, b| a.total_cmp(b));
                stage_s[i] = t[t.len() / 2];
                stage_min_s[i] = t[0];
            }
        }
        Ok(LayerRun {
            out,
            z,
            snaps,
            stage_s,
            stage_min_s,
            longest_s: longest,
        })
    })();
    rig.free(gpu, ledger);
    r
}

/// Seconds per row and layer of the GDP state with `kernel` over a chunk
/// of `rows` random rows in `shape` (all stages, median of `rounds`), and
/// the time of the state stage alone (the sequential part). The state is
/// cut into submissions of at most `segment_rows` rows.
pub fn row_seconds(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    shape: GdpShape,
    rows: u32,
    kernel: GdpKernel,
    segment_rows: u32,
    rounds: usize,
) -> Result<LayerRun> {
    let case = LayerCase::random(shape, rows, 51, &[]);
    run_layer(
        gpu,
        kernels,
        &case,
        kernel,
        rows.div_ceil(segment_rows.max(1)),
        rounds.max(1),
    )
}

/// Bit checks of every sequential plan the device can run against the
/// per-head reference: Nano shape, 64 rows, snapshots after rows 9 and 40,
/// the state cut into 3 submissions. `(check name, equal)`.
pub fn bit_checks(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
) -> Result<Vec<(String, bool)>> {
    let shape = GdpShape::NANO;
    let case = LayerCase::random(shape, 64, 7, &[9, 40]);
    let want = run_layer(gpu, kernels, &case, GdpKernel::Head, 1, 0)?;
    let same = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| mathfn::same_bits(*x, *y))
    };
    let mut out = Vec::new();
    for plan in device_plans(&shape) {
        let got = run_layer(gpu, kernels, &case, GdpKernel::Seq(plan), 3, 0)?;
        let ok = same(&got.out, &want.out)
            && same(&got.z, &want.z)
            && got.snaps.iter().zip(&want.snaps).all(|(a, b)| same(a, b));
        out.push((format!("prefill/gdp-seq/{}", plan.name()), ok));
    }
    Ok(out)
}

/// The candidate plans as this device runs them (each once).
pub fn device_plans(shape: &GdpShape) -> Vec<GdpSeqPlan> {
    let mut v: Vec<GdpSeqPlan> = Vec::new();
    for p in GdpSeqPlan::candidates()
        .into_iter()
        .chain([GdpSeqPlan::DEFAULT])
    {
        let u = usable(p, shape);
        if u.check(shape).is_ok() && !v.contains(&u) {
            v.push(u);
        }
    }
    v
}

/// The section `gdp_sequential` of the self test: every kernel of the GDP
/// state (the per-head reference and every sequential plan) per chunk
/// size, microseconds per row and layer (all stages and the state alone,
/// median of `rounds`), the bit check of every plan, and the best plan
/// (bit-equal, fastest at the largest chunk). The reference runs at chunks
/// up to 2048 rows only; every submission holds at most 1024 rows of the
/// state.
pub fn selftest_section(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    chunks: &[u32],
    rounds: usize,
) -> serde_json::Value {
    use serde_json::json;
    let shape = GdpShape::NANO;
    let mut out = json!({
        "shape": "nano",
        "quad_operations": quad_support(),
        "default": GdpSeqPlan::DEFAULT.name(),
        "default_on_this_device": usable(GdpSeqPlan::DEFAULT, &shape).name(),
    });
    let mut ok_plans = Vec::new();
    match bit_checks(gpu, kernels) {
        Ok(v) => {
            out["bits"] = v
                .iter()
                .map(|(n, ok)| json!({ "check": n, "ok": ok }))
                .collect();
            for (n, ok) in v {
                if ok {
                    ok_plans.push(n.trim_start_matches("prefill/gdp-seq/").to_string());
                }
            }
        }
        Err(e) => out["bits_error"] = json!(e.to_string()),
    }
    let mut kernels_list = vec![GdpKernel::Head];
    kernels_list.extend(device_plans(&shape).into_iter().map(GdpKernel::Seq));
    let mut rows_out = Vec::new();
    let largest = chunks.iter().copied().max().unwrap_or(512);
    let mut best: Option<(f64, String)> = None;
    let mut head_us: Option<f64> = None;
    for &rows in chunks {
        for &k in &kernels_list {
            if k == GdpKernel::Head && rows > 2048 {
                continue;
            }
            match row_seconds(gpu, kernels, shape, rows, k, 1024, rounds) {
                Ok(r) => {
                    let all: f64 = r.stage_s.iter().sum::<f64>() / f64::from(rows) * 1e6;
                    let state = r.stage_s[1] / f64::from(rows) * 1e6;
                    rows_out.push(json!({
                        "kernel": k.name(),
                        "chunk": rows,
                        "us_per_row_and_layer": all,
                        "state_us_per_row": state,
                        "prep_ms": r.stage_s[0] * 1e3,
                        "state_ms": r.stage_s[1] * 1e3,
                        "post_ms": r.stage_s[2] * 1e3,
                        "longest_submission_s": r.longest_s,
                        "nano_chunk_s_32_layers": all * 1e-6 * f64::from(rows) * 32.0,
                    }));
                    if k == GdpKernel::Head {
                        head_us = Some(all);
                    }
                    if let GdpKernel::Seq(p) = k
                        && rows == largest
                        && ok_plans.contains(&p.name())
                        && best.as_ref().is_none_or(|(t, _)| all < *t)
                    {
                        best = Some((all, p.name()));
                    }
                }
                Err(e) => rows_out.push(json!({
                    "kernel": k.name(),
                    "chunk": rows,
                    "error": e.to_string(),
                })),
            }
        }
    }
    out["variants"] = json!(rows_out);
    if let Some((t, name)) = best {
        out["best"] = json!({
            "plan": name,
            "chunk": largest,
            "us_per_row_and_layer": t,
            "speedup_over_head_at_its_largest_chunk": head_us.map(|h| h / t),
        });
    }
    out["convolution"] = super::gdpconv::selftest_section(gpu, kernels, chunks, rounds);
    out
}

/// Cross-check of the state stage alone, with the kernel source changed by
/// `edit` (not bit-equal in general; for finding where the time goes):
/// fastest of `rounds` runs of the state dispatch over `case`.
pub fn probe_state_seconds(
    gpu: &mut crate::device::Gpu,
    kernels: &mut crate::kernels::Kernels,
    case: &LayerCase,
    kernel: GdpKernel,
    tag: &str,
    edit: &dyn Fn(String) -> String,
    rounds: usize,
) -> Result<f64> {
    use super::kern::PfKey;
    use crate::device::Cmd;
    let mut ledger = crate::variant::rig::Ledger::search();
    let rig = LayerRig::new(gpu, case, &mut ledger)?;
    let r = (|| -> Result<f64> {
        let (keys, cmds) = rig.commands(gpu, kernels, case, kernel, case.rows)?;
        rig.check(gpu, case, &keys, &cmds)?;
        rig.upload(gpu, case)?;
        if !cmds[0].is_empty() {
            gpu.run_once(std::slice::from_ref(&cmds[0]))?;
        }
        let s = case.shape;
        let key = match kernel {
            GdpKernel::Head => PfKey::GdpState {
                heads: s.heads,
                key_dim: s.key_dim,
                value_dim: s.value_dim,
                steps: s.steps,
                eps_bits: 1e-5f32.to_bits(),
                zreg: true,
                split: false,
            },
            GdpKernel::Seq(plan) => PfKey::GdpSeq(GdpSeqKey { shape: s, plan }),
            GdpKernel::Auto => return Err(Error::Plan("GDP kernel not resolved".into())),
        };
        let id = format!("{}/probe-{tag}", key.id());
        let glsl = edit(key.glsl()?).replace(&key.id(), &id);
        let spirv = kernels.compiler.spirv(&glsl)?;
        let pipe = gpu.pipeline(&id, &spirv)?;
        let Some(Cmd::Dispatch {
            buffers, pc, grid, ..
        }) = cmds[1].first().cloned()
        else {
            return Err(Error::Plan("probe: no state dispatch".into()));
        };
        let cmd = Cmd::Dispatch {
            pipeline: pipe,
            buffers,
            pc,
            grid,
        };
        let mut t = Vec::new();
        for _ in 0..rounds.max(1) {
            let st = gpu.run_once(&[vec![cmd.clone()]])?;
            t.push(st.seconds.iter().sum::<f64>());
        }
        t.sort_by(|a, b| a.total_cmp(b));
        Ok(t[0])
    })();
    rig.free(gpu, &mut ledger);
    r
}

/// Bindings of the sequential kernel.
const SEQ_PRELUDE: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) readonly buffer B5 { float f[]; } R;
#define PF(i) uintBitsToFloat(P.p[i])
#define LDK(i) XV.x[i]
"#;

/// Start of the unrolled main function: the lane's state row.
const SEQ_MAIN_HEAD: &str = r#"
#if LANES == 1
    uint lid = gl_LocalInvocationID.x;
    uint l = 0u;
#else
    uint lid = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uint l = gl_SubgroupInvocationID & (LANES - 1u);
#endif
    uint unit = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint h = unit / GPH;
    uint r = (unit % GPH) * GROWS + lid / LANES;
    bool on = r < DV;
    uint rr = min(r, DV - 1u);
    uint first = pc.p[10];
    uint end = first + pc.p[11];
    uint zo = pc.p[5] + (h * DV + rr) * DK;
    uint snaps = P.p[pc.p[9]];"#;

/// The dot product of a sweep from the lanes' partial sums, in the order
/// of the write kernel: `(x + y) + (z + w)`.
const SEQ_COMBINE: &str = r#"#if LANES == 1
            precise float s01 = acc.x + acc.y;
            precise float s23 = acc.z + acc.w;
            precise float dt = s01 + s23;
#elif LANES == 2
            precise float s = acc.x + acc.y;
            float o = subgroupQuadSwapHorizontal(s);
            float lo = l == 0u ? s : o;
            float hi = l == 0u ? o : s;
            precise float dt = lo + hi;
#else
            float o1 = subgroupQuadSwapHorizontal(acc);
            float x0 = (l & 1u) == 0u ? acc : o1;
            float x1 = (l & 1u) == 0u ? o1 : acc;
            precise float s = x0 + x1;
            float o2 = subgroupQuadSwapVertical(s);
            float lo = (l & 2u) == 0u ? s : o2;
            float hi = (l & 2u) == 0u ? o2 : s;
            precise float dt = lo + hi;
#endif"#;

/// The sequential state kernel with loops (see the module documentation).
const SEQ_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
layout(std430, set = 0, binding = 5) readonly buffer B5 { float f[]; } R;
#define PF(i) uintBitsToFloat(P.p[i])

// Column of the state row at flat index i of lane l.
uint lanecol(uint l, uint i) { return 4u * (i / PER) + l * PER + (i % PER); }

#if PACKED == 1
// Group g of lane l of a packed key or query vector starting at word b.
vec4 vin(uint b, uint l, uint g) { return XV.x[((b + l * W) >> 2u) + g]; }
#elif LANES == 1
vec4 vin(uint b, uint l, uint g) { return XV.x[(b >> 2u) + g]; }
#else
vec4 vin(uint b, uint l, uint g) {
    vec4 t;
    for (uint m = 0u; m < 4u; m++) t[m] = R.f[b + lanecol(l, 4u * g + m)];
    return t;
}
#endif

void main() {
#if LANES == 1
    uint lid = gl_LocalInvocationID.x;
    uint l = 0u;
#else
    uint lid = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uint l = gl_SubgroupInvocationID & (LANES - 1u);
#endif
    uint unit = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint h = unit / GPH;
    uint r = (unit % GPH) * GROWS + lid / LANES;
    bool on = r < DV;
    uint rr = min(r, DV - 1u);
    uint first = pc.p[10];
    uint end = first + pc.p[11];
    uint zo = pc.p[5] + (h * DV + rr) * DK;
    uint snaps = P.p[pc.p[9]];
    vec4 zr[WG];
    {
        uint z0 = (first == 0u ? pc.p[4] : pc.p[8]) + zo;
        for (uint g = 0u; g < WG; g++) {
            vec4 t;
            for (uint m = 0u; m < 4u; m++) t[m] = S.s[z0 + lanecol(l, 4u * g + m)];
            zr[g] = t;
        }
    }
    for (uint n = first; n < end; n++) {
        uint yb = pc.p[1] + n * pc.p[2];
        uint qb = yb + h * DK;
        uint kb = yb + OFF_K + h * NJ * DK;
        float beta[NJ];
        float vv[NJ];
#if PACKED == 1
        float gamma = R.f[yb + OFF_DECAY + h];
        float sg = R.f[yb + OFF_GATE + h * DV + rr];
        for (uint j = 0u; j < NJ; j++) beta[j] = R.f[yb + OFF_BETA + h * NJ + j];
#else
        precise float da = R.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);
        precise float ga = PF(pc.p[3] + h) * det_softplus(da);
        float gamma = det_exp(ga);
        float sg = det_silu(R.f[yb + OFF_GATE + h * DV + rr]);
        for (uint j = 0u; j < NJ; j++) beta[j] = det_sigmoid(R.f[yb + OFF_BETA + h * NJ + j]);
        float nk[NJ + 1u];
        uint nb = pc.p[12] + n * pc.p[13] + h * (NJ + 1u);
        for (uint j = 0u; j <= NJ; j++) nk[j] = R.f[nb + j];
#endif
        for (uint j = 0u; j < NJ; j++) vv[j] = R.f[yb + OFF_V + (h * NJ + j) * DV + rr];
        for (uint g = 0u; g < WG; g++) {
            precise vec4 t = vec4(gamma) * zr[g];
            zr[g] = t;
        }
        float coef = 0.0;
        float gated = 0.0;
        for (uint p = 0u; p <= NJ; p++) {
#if LANES == 1
            precise vec4 acc = vec4(0.0);
#elif LANES == 2
            precise vec2 acc = vec2(0.0);
#else
            precise float acc = 0.0;
#endif
            uint bu = kb + (p - 1u) * DK;
            uint bd = p < NJ ? kb + p * DK : qb;
            for (uint g = 0u; g < WG; g++) {
                if (p > 0u) {
#if PACKED == 1
                    vec4 kh = vin(bu, l, g);
#else
                    precise vec4 kh = vin(bu, l, g) * vec4(nk[p - 1u]);
#endif
                    precise vec4 up = vec4(coef) * kh;
                    precise vec4 zs = zr[g] + up;
                    zr[g] = zs;
                }
#if PACKED == 1
                vec4 w = vin(bd, l, g);
#else
                precise vec4 w = vin(bd, l, g) * vec4(nk[p]);
#endif
                precise vec4 t = zr[g] * w;
#if LANES == 1
                acc += t;
#elif LANES == 2
                acc += t.xy;
                acc += t.zw;
#else
                acc += t.x;
                acc += t.y;
                acc += t.z;
                acc += t.w;
#endif
            }
#if LANES == 1
            precise float s01 = acc.x + acc.y;
            precise float s23 = acc.z + acc.w;
            precise float dt = s01 + s23;
#elif LANES == 2
            precise float s = acc.x + acc.y;
            float o = subgroupQuadSwapHorizontal(s);
            float lo = l == 0u ? s : o;
            float hi = l == 0u ? o : s;
            precise float dt = lo + hi;
#else
            float o1 = subgroupQuadSwapHorizontal(acc);
            float x0 = (l & 1u) == 0u ? acc : o1;
            float x1 = (l & 1u) == 0u ? o1 : acc;
            precise float s = x0 + x1;
            float o2 = subgroupQuadSwapVertical(s);
            float lo = (l & 2u) == 0u ? s : o2;
            float hi = (l & 2u) == 0u ? o2 : s;
            precise float dt = lo + hi;
#endif
            if (p < NJ) {
                precise float e = vv[p] - dt;
                precise float cf = beta[p] * e;
                coef = cf;
            } else {
                precise float gt = dt * sg;
                gated = gt;
            }
        }
        if (on && l == 0u) F.f[pc.p[6] + n * pc.p[7] + h * DV + r] = gated;
        for (uint q = 0u; q < snaps; q++) {
            if (on && P.p[pc.p[9] + 1u + 2u * q] == n) {
                uint sb = P.p[pc.p[9] + 2u + 2u * q] + zo;
                for (uint g = 0u; g < WG; g++) {
                    for (uint m = 0u; m < 4u; m++) S.s[sb + lanecol(l, 4u * g + m)] = zr[g][m];
                }
            }
        }
    }
    if (on) {
        uint zd = pc.p[8] + zo;
        for (uint g = 0u; g < WG; g++) {
            for (uint m = 0u; m < 4u; m++) S.s[zd + lanecol(l, 4u * g + m)] = zr[g][m];
        }
    }
}
"#;

/// The in-place preparation of one token row and head (unit = row, x =
/// head): p1 projection base, p2 stride, p3 parameter base.
const PACK_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
#define PL ((DK + LS - 1u) / LS)
shared float sa[LS * (NJ + 1)];

// Lane-major position of column col (see the sequential kernel).
uint packpos(uint col) {
    uint c = col >> 2u;
    uint rem = col & 3u;
    return (rem / PER) * W + c * PER + (rem % PER);
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint n = FIRST + gl_WorkGroupID.y + pc.p[15];
    if (n >= LIVE) return;
    uint h = gl_WorkGroupID.x;
    uint yb = pc.p[1] + n * pc.p[2];
#if SCALARS_ONLY == 0
    uint qb = yb + h * DK;
    uint kb = yb + OFF_K + h * NJ * DK;
    float keep[(NJ + 1u) * PL];
    for (uint j = 0u; j <= NJ; j++) {
        uint b = j < NJ ? kb + j * DK : qb;
        precise float a = 0.0;
        for (uint t = 0u; t < PL; t++) {
            uint i = lane + t * LS;
            float v = 0.0;
            if (i < DK) {
                v = F.f[b + i];
                precise float sq = v * v;
                a += sq;
            }
            keep[j * PL + t] = v;
        }
        sa[j * LS + lane] = a;
    }
    barrier();
    for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (uint j = 0u; j <= NJ; j++) sa[j * LS + lane] += sa[j * LS + lane + s];
        }
        barrier();
    }
    float nk[NJ + 1u];
    for (uint j = 0u; j < NJ; j++) {
        precise float t = sa[j * LS] + M_KEY_EPS;
        nk[j] = det_rsqrt(t);
    }
    precise float tq = sa[NJ * LS] + M_KEY_EPS;
    precise float nq = det_rsqrt(tq) * M_INV_SQRT_DK;
    nk[NJ] = nq;
    // Every lane has read its values (before the first barrier); the
    // normalised values go to their lane-major places.
    for (uint j = 0u; j <= NJ; j++) {
        uint b = j < NJ ? kb + j * DK : qb;
        for (uint t = 0u; t < PL; t++) {
            uint i = lane + t * LS;
            if (i < DK) {
                precise float v = keep[j * PL + t] * nk[j];
                F.f[b + packpos(i)] = v;
            }
        }
    }
#endif
    if (lane == 0u) {
        precise float da = F.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);
        precise float ga = PF(pc.p[3] + h) * det_softplus(da);
        F.f[yb + OFF_DECAY + h] = det_exp(ga);
    }
    if (lane < NJ) {
        uint o = yb + OFF_BETA + h * NJ + lane;
        F.f[o] = det_sigmoid(F.f[o]);
    }
    for (uint r = lane; r < DV; r += LS) {
        uint o = yb + OFF_GATE + h * DV + r;
        F.f[o] = det_silu(F.f[o]);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn keys() -> (Vec<GdpSeqKey>, Vec<GdpPackKey>) {
        let mut s = Vec::new();
        let mut p = Vec::new();
        for shape in [
            GdpShape::NANO,
            GdpShape {
                heads: 2,
                key_dim: 16,
                value_dim: 24,
                steps: 2,
                taps: 3,
            },
        ] {
            for plan in GdpSeqPlan::candidates() {
                if plan.check(&shape).is_ok() {
                    s.push(GdpSeqKey { shape, plan });
                }
            }
            for lanes in [1, 2, 4] {
                if shape.key_dim.is_multiple_of(4 * lanes) {
                    for scalars in [false, true] {
                        p.push(GdpPackKey {
                            shape,
                            lanes,
                            scalars,
                        });
                    }
                }
            }
        }
        (s, p)
    }

    #[test]
    fn every_plan_declares_what_its_sources_need() {
        let (seq, pack) = keys();
        for k in &seq {
            let found = crate::requires::scan_glsl(&k.glsl().unwrap());
            assert!(found.within(k.plan.requires()), "{}: {found:?}", k.id());
        }
        for k in &pack {
            let found = crate::requires::scan_glsl(&k.glsl().unwrap());
            assert!(
                found.within(lanes_requires(k.lanes)),
                "{}: {found:?}",
                k.id()
            );
        }
    }

    #[test]
    fn profiles_pick_checked_plans() {
        let n = GdpShape::NANO;
        for p in PROFILES {
            for (_, plan) in p.state {
                assert!(plan.check(&n).is_ok(), "{plan:?}");
            }
            assert!(p.state_speedup > 1.0);
        }
        let t = [(2048u32, 1u32), (u32::MAX, 2)];
        assert_eq!(pick(&t, 512), Some(1));
        assert_eq!(pick(&t, 2048), Some(1));
        assert_eq!(pick(&t, 4096), Some(2));
        assert_eq!(pick::<u32>(&[], 4096), None);
    }

    #[test]
    fn plans_and_keys() {
        let n = GdpShape::NANO;
        assert!(GdpSeqPlan::DEFAULT.check(&n).is_ok());
        assert_eq!(
            GdpSeqKey {
                shape: n,
                plan: GdpSeqPlan::DEFAULT
            }
            .units(),
            24 * 8
        );
        let bad = GdpSeqPlan {
            lanes: 3,
            group_rows: 8,
            packed: false,
            unroll: false,
            ahead: false,
            wave: 0,
            prepacked: false,
        };
        assert!(bad.check(&n).is_err());
        let (s, p) = keys();
        let mut ids = std::collections::HashSet::new();
        for k in &s {
            assert!(ids.insert(k.id()));
            let src = k.glsl().unwrap();
            assert!(src.starts_with("#version 450\n"));
            assert!(!src.contains("barrier()"), "{}", k.id());
        }
        for k in &p {
            assert!(ids.insert(k.id()));
            k.glsl().unwrap();
        }
    }

    #[test]
    fn sources_translate_when_a_compiler_is_present() {
        let mut c = crate::compile::Compiler::new(None);
        if !c.glslc_available() {
            eprintln!("SKIP sources_translate_when_a_compiler_is_present: no `glslc`");
            return;
        }
        let (s, p) = keys();
        for k in &s {
            if let Err(e) = c.spirv(&k.glsl().unwrap()) {
                panic!("{}: {e}", k.id());
            }
        }
        for k in &p {
            if let Err(e) = c.spirv(&k.glsl().unwrap()) {
                panic!("{}: {e}", k.id());
            }
        }
    }
}
