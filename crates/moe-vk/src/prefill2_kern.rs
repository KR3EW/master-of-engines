//! Kernels of the prefill path chosen by the kernel search: the grouped
//! expert products of the first family (F32, the order of operations of the
//! write kernels, so the same bits as the standard prefill kernels).
//!
//! Chosen by a search on the target device, per chunk of 2,048 and 4,096
//! rows, with a routing tile height of 32 rows: the down-projection
//! `u-down-256x32-2x4-skip` and the up-projection `u-up-128x32-4x4-skip`,
//! both faster than the standard kernels there. Both keep every
//! per-output value in a named scalar register and let threads whose rows
//! lie beyond a partial tile skip the arithmetic.
//!
//! [`fit`] adapts the tile to a model (a smaller output tile where the
//! expert width is smaller than the tile); the tiling changes no bit.

use crate::device::{Gpu, PipelineId};
use crate::error::Result;
use crate::kernels::Kernels;
use crate::pvariant::f32::{self as pf32, Class, DownVariant, Inner, ProdKind, ProdVariant};
use moe_twin::expert::ExpertShape;

/// Which kernels compute the grouped expert products of a chunk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ExpertKernels {
    /// The kernels of [`super::super::kern`] with the tiling of the options.
    Standard,
    /// The bit-equal winners of the kernel search ([`fit`]); the standard
    /// kernels where they do not fit the model.
    #[default]
    Searched,
}

/// The up-projection winner.
pub const UP: ProdVariant = ProdVariant {
    name: "u-up-128x32-4x4-skip",
    tm: 128,
    tn: 32,
    tmt: 4,
    tnt: 4,
    kb: 1,
    group: 1,
    inner: Inner::Vec4,
    contiguous: true,
    prefetch: true,
    class: Class::BitEqual,
};

/// The down-projection winner.
pub const DOWN: DownVariant = DownVariant {
    name: "u-down-256x32-2x4-skip",
    tm: 256,
    tn: 32,
    tqt: 2,
    tnt: 4,
    cs: 32,
    contiguous: true,
    class: Class::BitEqual,
};

/// The winners adapted to an expert shape and to the workgroup memory of the
/// device (`max_shared` bytes), or `None` where they do not fit (then the
/// standard kernels run). `clamp` is the model's activation clamp: the
/// variants are generated for [`moe_twin::expert::EXPERT_CLAMP`].
pub fn fit(shape: &ExpertShape, clamp: f32, max_shared: u32) -> Option<(ProdVariant, DownVariant)> {
    if clamp.to_bits() != moe_twin::expert::EXPERT_CLAMP.to_bits() {
        return None;
    }
    let mut up = UP;
    // Matrix rows per workgroup: not above the expert's inner width.
    while up.tm > 32 && up.tm / 2 >= shape.hidden && up.tm.is_multiple_of(2 * up.tmt) {
        up.tm /= 2;
    }
    let mut down = DOWN;
    while !shape.latent.is_multiple_of(down.tm) || down.tm > shape.latent {
        if down.tm <= 8 {
            return None;
        }
        down.tm /= 2;
    }
    // Smaller output tiles where the workgroup memory is small.
    while down.shared_bytes() > max_shared && down.tm > 8 {
        down.tm /= 2;
    }
    // Keep at least 32 threads: fewer output quads per thread first.
    while down.threads() < 32 && down.tqt > 1 {
        down.tqt /= 2;
    }
    let shared = |b: u32| b <= max_shared;
    let ok = up.check().is_ok()
        && up.threads() <= 256
        && up.tm * 2 <= up.threads()
        && shared(up.shared_bytes())
        && down.check(shape).is_ok()
        && down.threads() <= 256
        && shared(down.shared_bytes())
        && up.tn == down.tn;
    ok.then_some((up, down))
}

/// Pipeline of the grouped up-projection variant.
pub fn up_pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &ProdVariant,
    shape: &ExpertShape,
) -> Result<PipelineId> {
    let kind = ProdKind::ExpertUp { shape: *shape };
    let glsl = pf32::prod_glsl(v, &kind)?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    gpu.pipeline(&pf32::prod_id(v, &kind), &spirv)
}

/// Pipeline of the grouped down-projection variant.
pub fn down_pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &DownVariant,
    shape: &ExpertShape,
) -> Result<PipelineId> {
    let glsl = pf32::down_glsl(v, shape)?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    gpu.pipeline(&pf32::down_id(v, shape), &spirv)
}

/// What the expert kernels of the prefill path read and in which order:
/// the record layout of the model and the slices of the down-projection of
/// the write kernels' generation (`None`: one slice, the standard order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGeneration {
    /// Record layout.
    pub layout: moe_twin::variant2::Layout,
    /// Columns per slice of the down-projection.
    pub slice: Option<u32>,
}

impl ExpertGeneration {
    /// The standard layout and order.
    pub const STANDARD: ExpertGeneration = ExpertGeneration {
        layout: moe_twin::variant2::Layout::STD,
        slice: None,
    };

    /// Whether the standard kernels of the prefill path can serve it.
    pub fn is_standard(&self) -> bool {
        *self == Self::STANDARD
    }

    /// Checks that the searched kernels can read and sum it.
    pub fn check(&self) -> Result<()> {
        use moe_twin::variant2::UpLayout;
        if !matches!(self.layout.up, UpLayout::Std | UpLayout::T64) {
            return Err(crate::error::Error::Plan(format!(
                "the prefill path reads the expert layouts ustd and t64, not {}",
                self.layout.name()
            )));
        }
        Ok(())
    }

    fn dg(&self) -> Option<u32> {
        match self.layout.down {
            moe_twin::variant2::DownLayout::Std => None,
            moe_twin::variant2::DownLayout::Grouped(g) => Some(g),
        }
    }
}

/// Pipeline of the grouped up-projection variant for a generation.
pub fn up_pipeline_gen(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &ProdVariant,
    shape: &ExpertShape,
    g: &ExpertGeneration,
) -> Result<PipelineId> {
    g.check()?;
    if g.layout.up == moe_twin::variant2::UpLayout::Std {
        return up_pipeline(gpu, kernels, v, shape);
    }
    let kind = ProdKind::ExpertUp { shape: *shape };
    let glsl = pf32::prod_glsl_t64(v, &kind)?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    gpu.pipeline(&pf32::prod_id_t64(v, &kind), &spirv)
}

/// Pipeline of the grouped down-projection variant for a generation.
pub fn down_pipeline_gen(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &DownVariant,
    shape: &ExpertShape,
    g: &ExpertGeneration,
) -> Result<PipelineId> {
    g.check()?;
    if g.is_standard() {
        return down_pipeline(gpu, kernels, v, shape);
    }
    let glsl = pf32::down_glsl_ext(v, shape, g.dg(), g.slice)?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    gpu.pipeline(&pf32::down_id_ext(v, shape, g.dg(), g.slice), &spirv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winners_fit_the_real_and_the_tiny_shapes() {
        let clamp = moe_twin::expert::EXPERT_CLAMP;
        // Mistral 5 Nano: latent width 768, inner width 4096.
        let nano = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let (u, d) = fit(&nano, clamp, 65536).expect("nano");
        assert_eq!((u, d), (UP, DOWN));
        // 32 KiB of workgroup memory: a smaller down tile, same order.
        let (_, d) = fit(&nano, clamp, 32768).expect("nano, 32 KiB");
        assert_eq!(d.tm, 128);
        let tiny = ExpertShape {
            latent: 32,
            hidden: 64,
            top_k: 10,
        };
        let (u, d) = fit(&tiny, clamp, 32768).expect("tiny");
        assert_eq!((u.tm, u.tn, d.tm, d.tn), (64, 32, 32, 32));
        assert!(d.threads() >= 32);
        assert!(fit(&tiny, 1.0, 32768).is_none());
    }

    /// The searched kernels are sized to the workgroup memory of the device
    /// ([`fit`]) and use no subgroup operation. Held against their text
    /// ([`crate::requires`]), for the standard order and for the slice
    /// generations on both record layouts.
    #[test]
    fn the_fitted_kernels_take_the_workgroup_memory_they_state() {
        use crate::requires::{Requires, scan_glsl, scan_shared_bytes};
        let clamp = moe_twin::expert::EXPERT_CLAMP;
        let shapes = [
            ExpertShape {
                latent: 768,
                hidden: 4096,
                top_k: 10,
            },
            ExpertShape {
                latent: 32,
                hidden: 64,
                top_k: 10,
            },
        ];
        let mut read = 0;
        for shape in shapes {
            for max_shared in [16 << 10, 32 << 10, 64 << 10] {
                let Some((u, d)) = fit(&shape, clamp, max_shared) else {
                    // The standard kernels run on such a device.
                    continue;
                };
                let kind = ProdKind::ExpertUp { shape };
                let mut sources = vec![
                    ("up", pf32::prod_glsl(&u, &kind).unwrap(), u.shared_bytes()),
                    (
                        "down",
                        pf32::down_glsl(&d, &shape).unwrap(),
                        d.shared_bytes(),
                    ),
                ];
                if let Ok(glsl) = pf32::prod_glsl_t64(&u, &kind) {
                    sources.push(("up on t64", glsl, u.shared_bytes()));
                }
                for (dg, slice) in [(None, Some(128)), (Some(2), Some(128)), (Some(8), None)] {
                    if let Ok(glsl) = pf32::down_glsl_ext(&d, &shape, dg, slice) {
                        sources.push(("down of a generation", glsl, d.shared_bytes()));
                    }
                }
                for (what, glsl, stated) in sources {
                    let what = format!("{what}, {}, {max_shared} bytes", shape.name());
                    assert_eq!(scan_glsl(&glsl), Requires::NONE, "{what}");
                    let taken = scan_shared_bytes(&glsl)
                        .unwrap_or_else(|| panic!("{what}: workgroup memory not readable"));
                    assert!(
                        taken <= stated && stated <= max_shared,
                        "{what}: takes {taken}, states {stated}"
                    );
                    read += 1;
                }
            }
        }
        assert!(read >= 12, "{read} kernels read back");
    }
}
