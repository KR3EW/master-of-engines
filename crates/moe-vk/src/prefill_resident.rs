//! Process-local copies owned by the backend, shared over all replay cases.
use super::*;
use crate::model::{DeviceFfn, DeviceMixer, DeviceModel};
use crate::trunk::MatrixRef;
use std::collections::BTreeMap;

/// The exact extra payload for the 244 supported trunk matrices.
pub const BYTES: u64 = 6_769_803_264;
/// Adapt the weight addressing of a staged product, without changing its
/// tile, tail, accumulation order or prefetching.
pub fn strip_source(code: (String, String)) -> Result<(String, String)> {
    let (id, src) = code;
    if id.contains("/strip64") {
        return Ok((id, src));
    }
    let src = replace_once(
        &src,
        "(r0 + r) * COLS + (s) * KD + q * 8u",
        "(s) * mrows * KD + (r0 + r) * KD + q * 8u",
        "resident weight strip",
    )?;
    Ok((format!("{id}/strip64"), src))
}

/// A contiguous run of packed rows in one arena buffer.
pub struct Segment {
    /// Packed source and FP16 destination.
    pub buffers: [BufferId; 2],
    /// First source word.
    pub word: u32,
    /// First destination row, number of rows and full height.
    pub rows: [u32; 3],
    /// Width of each row.
    pub cols: u32,
}
impl Segment {
    /// One fenced conversion, with the same addressing as the per-chunk stage.
    pub fn convert(&self, gpu: &mut Gpu, pipe: PipelineId) -> Result<f64> {
        use crate::device::{Cmd, GridSrc};
        let [src, dst] = self.buffers;
        let [start, count, rows] = self.rows;
        let mut pc = [0; PC_WORDS];
        pc[1] = count;
        pc[2] = self.word;
        pc[6] = start * self.cols;
        pc[7] = rows;
        let stats = gpu.run_once(&[vec![
            Cmd::Barrier,
            Cmd::Dispatch {
                pipeline: pipe,
                buffers: [src, src, dst, dst, src, src],
                pc,
                grid: GridSrc::Fixed([(count * (self.cols / 32)).div_ceil(256), 1, 1]),
            },
            Cmd::Barrier,
        ]])?;
        if stats.submissions != 1 || gpu.guard_faults() != 0 || stats.longest_s * 2.0 >= 0.099 {
            return Err(Error::Plan(format!(
                "resident safety stop: {}",
                stats.longest_s
            )));
        }
        Ok(stats.longest_s)
    }
}

/// The matrices of the trunk that have a copy, and the placements of those whose copy lies in
/// blocks ([`wide::in_blocks`]) if `blocks` is set. The others lie in strips.
pub(crate) fn matrices(
    model: &[crate::model::DeviceBlock],
    blocks: bool,
) -> (Vec<MatrixRef>, std::collections::BTreeSet<usize>) {
    let mut tiled = std::collections::BTreeSet::new();
    let mut name = |name: &str, m: MatrixRef| {
        if blocks && wide::in_blocks(name, m.rows, m.cols) {
            tiled.insert(m.placement);
        }
    };
    let mut matrices = Vec::new();
    let mat = |m: crate::attn::MatRef| MatrixRef {
        placement: m.placement,
        rows: m.rows,
        cols: m.cols,
        format: m.format,
        plan: crate::RowPlan::WIDE,
    };
    for block in model {
        match &block.mixer {
            DeviceMixer::Gdp { proj, wo, .. } => {
                name("projections", *proj);
                name("output-gdp", *wo);
                matrices.extend([*proj, *wo]);
            }
            DeviceMixer::Attention { at, .. } => {
                name("qkv", mat(at.qkv));
                matrices.extend([mat(at.qkv), mat(at.wo), mat(at.idx_kw), mat(at.idx_q)])
            }
        }
        match &block.ffn {
            Some((_, DeviceFfn::Dense { w1, w2, .. })) => {
                name("w2", *w2);
                matrices.extend([*w1, *w2]);
            }
            Some((_, DeviceFfn::Moe { mats, .. })) => {
                name("shared w2", mats.shared_w2);
                matrices.extend([mats.gate, mats.up, mats.shared_w1, mats.shared_w2]);
                matrices.extend(mats.down);
            }
            None => {}
        }
    }
    (matrices, tiled)
}

#[derive(Default, Debug, Clone)]
pub(crate) struct Cache(BTreeMap<usize, BufferId>);
impl Cache {
    pub(crate) fn get(&self, placement: usize) -> Option<BufferId> {
        self.0.get(&placement).copied()
    }
    pub(crate) fn free(self, gpu: &mut Gpu) {
        for b in self.0.into_values() {
            gpu.destroy_buffer(b);
        }
    }
    /// Bytes on the device.
    pub(crate) fn bytes(&self, gpu: &Gpu) -> u64 {
        let sizes = self.0.values().map(|b| gpu.buffer_bytes(*b).unwrap_or(0));
        sizes.sum()
    }
    /// Copies made while the model was loaded ([`crate::prompt_weights`]).
    pub(crate) fn of(copies: BTreeMap<usize, BufferId>) -> Self {
        Cache(copies)
    }

    /// `blocks`: the weights of [`wide::in_blocks`] in blocks instead of strips. Same bytes.
    pub(crate) fn build(
        gpu: &mut Gpu,
        model: &DeviceModel,
        kernels: &mut Kernels,
        blocks: bool,
    ) -> Result<Self> {
        let (matrices, tiled) = matrices(&model.blocks, blocks);
        let mut cache = Self::default();
        let mut total = 0u64;
        let mut unique = std::collections::BTreeSet::new();
        for m in &matrices {
            let count = u64::from(m.rows) * u64::from(m.cols);
            let p = model.arena.plan().placement(m.placement)?;
            if !unique.insert(m.placement)
                || count == 0
                || count > DENSE_SCRATCH_BYTES / 2
                || !m.cols.is_multiple_of(64)
                || !(m.format == WeightFormat::FP8
                    || [4, 5, 6, 8]
                        .into_iter()
                        .any(|bits| m.format == WeightFormat::int_e4m4(bits)))
                || p.unit_bytes != 4 * u64::from(m.format.row_words(m.cols))
                || p.units != u64::from(m.rows)
            {
                return Err(Error::Plan("unsupported resident matrix".into()));
            }
            total += count * 2;
        }
        if matrices.len() != 244 || total != BYTES {
            return Err(Error::Plan(format!(
                "resident plan: {} matrices, {total} bytes",
                matrices.len()
            )));
        }
        let start = std::time::Instant::now();
        let mut pipes = BTreeMap::new();
        let result = (|| -> Result<()> {
            for m in matrices {
                let p = model.arena.plan().placement(m.placement)?;
                let block = tiled.contains(&m.placement);
                let key = (m.format.name(), m.cols, block);
                let pipe = if let Some(&v) = pipes.get(&key) {
                    v
                } else {
                    let (id, glsl) = if block {
                        pdense::weight_blocks(m.format, m.cols)?
                    } else {
                        pdense::weight(m.format, m.cols)?
                    };
                    let v = pipeline(gpu, kernels, &id, &glsl, 0)?;
                    pipes.insert(key, v);
                    v
                };
                let buf = gpu.create_buffer_uninit(u64::from(m.rows) * u64::from(m.cols) * 2)?;
                cache.0.insert(m.placement, buf);
                for seg in &p.segments {
                    Segment {
                        buffers: [model.arena.buffer(seg.chunk), buf],
                        word: (seg.offset / 4) as u32,
                        rows: [seg.first_unit as u32, seg.units as u32, m.rows],
                        cols: m.cols,
                    }
                    .convert(gpu, pipe)?;
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            for b in cache.0.values() {
                gpu.destroy_buffer(*b);
            }
            return Err(e);
        }
        eprintln!(
            "resident prefill: {} matrices, {total} bytes, {:.3} s",
            cache.0.len(),
            start.elapsed().as_secs_f64()
        );
        Ok(cache)
    }
}
