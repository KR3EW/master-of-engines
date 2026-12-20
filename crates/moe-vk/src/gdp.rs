//! GDP mixer (Gated DeltaProduct) on the device: the sublayer as four
//! dispatches, the recurrent state of every row in private slots, and the
//! bookkeeping that turns "commit" into a pointer swap.
//!
//! ```text
//! 1. read      RMSNorm of the stream mix                       (1 workgroup per row)
//! 2. project   [wq | wk | wv | wo_gate | w_decay | w_beta] . a  (one matrix, read once)
//!              epilogue per channel: causal convolution with the row's
//!              window, SiLU, new window into the row's private slot
//! 3. state     per head: key/query norms, decay, Householder steps on the
//!              state matrix, read-out, output gate, per-head norm
//! 4. output    wo . y, epilogue: write into the residual streams
//! ```
//!
//! Why not fewer: the read needs a sum over the whole vector before any
//! product row can start; the state step needs all channels of a head, which
//! the projection finishes in unrelated workgroups; the output projection
//! needs the normed read-out of all heads. Each boundary is a reduction
//! across workgroups, and the device has no ordered way to do that inside
//! one dispatch.
//!
//! # State of the rows
//!
//! The state of a conversation in one GDP layer is the matrix `Z`
//! (`H x Dv x Dk`) and the convolution window (`K - 1` raw projections per
//! channel). The pool holds *slots*; a slot is the state of all GDP layers
//! at one position of one conversation. Every conversation owns one
//! committed slot. Every row of a pass gets a private slot: it reads the
//! slot of its parent row (or the committed slot of its conversation) and
//! writes its own, never in place. Inside one dispatch the rows run in
//! order, so a chain of rows is computed in a single pass: the lane that
//! owns a channel or a state row writes the slot of row `k - 1` and then
//! reads it back for row `k`.
//!
//! * commit: the conversation's committed slot index is replaced by the
//!   private slot of the last accepted row; nothing is copied, nothing is
//!   dispatched;
//! * discard: the private slots go back to the free list;
//! * snapshot and rollback: one buffer copy of a slot;
//! * export and import: the slot as plain `f32` arrays.

use crate::device::{BINDINGS, BufferId, Cmd, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::mathfn;
use crate::norm::{ReadSpec, push_read_params, read_param_bytes, read_stage};
use crate::seq::{Stage, Work};
use crate::trunk::{
    CountSources, MatrixRef, ParamsBuilder, ProdSpec, ROW_TABLE_BASE, SublayerBytes, TrunkCtx,
    WorkLayout, pipeline, prod_stages,
};
use crate::trunkgen::{Epilogue, GdpStateKey, RT_NONE, RT_WORDS, TrunkKey};
use std::collections::HashMap;

/// Sizes of the GDP mixers of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpShape {
    /// Heads `H`.
    pub heads: u32,
    /// Key and query width per head `Dk`.
    pub key_dim: u32,
    /// Value width per head `Dv`.
    pub value_dim: u32,
    /// Householder steps per token `J`.
    pub steps: u32,
    /// Convolution kernel size `K`.
    pub taps: u32,
}

impl GdpShape {
    /// Mistral 5 Nano.
    pub const NANO: GdpShape = GdpShape {
        heads: 24,
        key_dim: 128,
        value_dim: 64,
        steps: 3,
        taps: 4,
    };

    /// Length of the query projection, `H * Dk`.
    pub fn q_len(&self) -> u32 {
        self.heads * self.key_dim
    }
    /// Length of the key projection, `H * J * Dk`.
    pub fn k_len(&self) -> u32 {
        self.heads * self.steps * self.key_dim
    }
    /// Length of the value projection, `H * J * Dv`.
    pub fn v_len(&self) -> u32 {
        self.heads * self.steps * self.value_dim
    }
    /// Convolution channels `C`.
    pub fn channels(&self) -> u32 {
        self.q_len() + self.k_len() + self.v_len()
    }
    /// Length of the read-out, `H * Dv`.
    pub fn gate_len(&self) -> u32 {
        self.heads * self.value_dim
    }
    /// Rows of the stacked input projection
    /// `[wq | wk | wv | wo_gate | w_decay | w_beta]`.
    pub fn proj_rows(&self) -> u32 {
        self.channels() + self.gate_len() + self.heads + self.heads * self.steps
    }
    /// Values of the state matrices of one layer.
    pub fn z_len(&self) -> u32 {
        self.heads * self.value_dim * self.key_dim
    }
    /// Values of the convolution window of one layer.
    pub fn window_len(&self) -> u32 {
        self.channels() * (self.taps - 1)
    }
    /// Words one layer occupies in a slot (both parts padded to 4 words).
    pub fn layer_words(&self) -> u32 {
        self.z_len().next_multiple_of(4) + self.window_len().next_multiple_of(4)
    }

    /// Checks the sizes the kernels support.
    pub fn check(&self) -> Result<()> {
        let ok = self.heads > 0
            && self.key_dim > 0
            && self.key_dim.is_multiple_of(4)
            && self.value_dim > 0
            && self.value_dim.is_multiple_of(4)
            && self.value_dim <= 256
            && (1..=8).contains(&self.steps)
            && (2..=8).contains(&self.taps);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!("unsupported GDP shape {self:?}")))
        }
    }
}

/// The small tensors of one GDP mixer as the kernels read them.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpParams {
    /// `sigmoid(read_logit)` per stream.
    pub read_factors: Vec<f32>,
    /// Gain of the input norm, `d`.
    pub norm_gain: Vec<f32>,
    /// Convolution taps `[C, K]`, rows in channel order `q | k | v`, oldest
    /// tap first (the stored order).
    pub taps: Vec<f32>,
    /// `-exp(A_log)` per head.
    pub neg_exp_a: Vec<f32>,
    /// `dt_bias` per head.
    pub dt_bias: Vec<f32>,
    /// `o_norm` gain, `H * Dv`.
    pub out_gain: Vec<f32>,
    /// `1 - max_forget * sigmoid(-retention_logit)` per stream.
    pub keep: Vec<f32>,
    /// `2 * sigmoid(write_logit)` per stream.
    pub write: Vec<f32>,
}

/// The stream factors of a connection from its logits, computed with the
/// deterministic functions: `(read, write, keep)`.
pub fn stream_factors(
    read_logit: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        read_logit.iter().map(|r| mathfn::sigmoid(*r)).collect(),
        write_logit
            .iter()
            .map(|w| 2.0 * mathfn::sigmoid(*w))
            .collect(),
        retention_logit
            .iter()
            .map(|k| 1.0 - max_forget * mathfn::sigmoid(-*k))
            .collect(),
    )
}

/// `-exp(A_log)` per head, computed with the deterministic `exp`.
pub fn neg_exp(a_log: &[f32]) -> Vec<f32> {
    a_log.iter().map(|a| -mathfn::exp(*a)).collect()
}

/// State of one GDP layer in the layout of the model specification: `z` is
/// `[H, Dv, Dk]`, `window` is `[K - 1, C]` with the oldest row first.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpLayerData {
    /// The state matrices.
    pub z: Vec<f32>,
    /// The convolution window.
    pub window: Vec<f32>,
}

impl GdpLayerData {
    /// The state before the first token: all zeros.
    pub fn zero(shape: &GdpShape) -> GdpLayerData {
        GdpLayerData {
            z: vec![0.0; shape.z_len() as usize],
            window: vec![0.0; shape.window_len() as usize],
        }
    }
}

/// The slots holding GDP state on the device.
///
/// Layout of a slot: per GDP layer the state matrices `[H, Dv, Dk]` followed
/// by the window stored per channel (`K - 1` values, oldest first), so a
/// lane finds the history of its channel in adjacent words.
#[derive(Debug)]
pub struct GdpStatePool {
    /// The buffer (binding 5, or binding 1 of the state kernel).
    pub buffer: BufferId,
    shape: GdpShape,
    layers: u32,
    slots: u32,
    free: Vec<u32>,
}

impl GdpStatePool {
    /// Creates a pool of `slots` slots for `layers` GDP layers. The content
    /// of a slot is undefined until it is zeroed, imported or written by a pass.
    pub fn new(gpu: &mut Gpu, shape: GdpShape, layers: u32, slots: u32) -> Result<GdpStatePool> {
        shape.check()?;
        let words = u64::from(shape.layer_words()) * u64::from(layers.max(1)) * u64::from(slots);
        if slots == 0 || words > u64::from(u32::MAX / 4) {
            return Err(Error::Range(format!(
                "state pool: {slots} slots of {layers} layers do not fit one buffer"
            )));
        }
        let buffer = gpu.create_buffer_uninit(words * 4)?;
        Ok(GdpStatePool {
            buffer,
            shape,
            layers,
            slots,
            free: (0..slots).rev().collect(),
        })
    }

    /// The shape the pool was created for.
    pub fn shape(&self) -> &GdpShape {
        &self.shape
    }
    /// Number of GDP layers per slot.
    pub fn layers(&self) -> u32 {
        self.layers
    }
    /// Number of slots.
    pub fn slots(&self) -> u32 {
        self.slots
    }
    /// Slots not in use.
    pub fn free_slots(&self) -> u32 {
        self.free.len() as u32
    }
    /// Words of one slot.
    pub fn slot_words(&self) -> u32 {
        self.shape.layer_words() * self.layers.max(1)
    }
    /// Bytes of one slot.
    pub fn slot_bytes(&self) -> u64 {
        u64::from(self.slot_words()) * 4
    }
    /// Word offset of a slot in the buffer.
    pub fn slot_base(&self, slot: u32) -> u32 {
        slot * self.slot_words()
    }
    /// Word offset of the state matrices of `layer` inside a slot.
    pub fn z_offset(&self, layer: u32) -> u32 {
        layer * self.shape.layer_words()
    }
    /// Word offset of the window of `layer` inside a slot.
    pub fn window_offset(&self, layer: u32) -> u32 {
        self.z_offset(layer) + self.shape.z_len().next_multiple_of(4)
    }

    /// Takes a free slot.
    pub fn alloc(&mut self) -> Result<u32> {
        self.free
            .pop()
            .ok_or_else(|| Error::Range(format!("state pool: all {} slots are in use", self.slots)))
    }

    /// Returns a slot to the free list.
    pub fn release(&mut self, slot: u32) {
        debug_assert!(slot < self.slots && !self.free.contains(&slot));
        self.free.push(slot);
    }

    fn check_slot(&self, slot: u32) -> Result<()> {
        if slot < self.slots {
            Ok(())
        } else {
            Err(Error::Range(format!("state pool: no slot {slot}")))
        }
    }

    /// Sets a slot to the state before the first token (a fill command, no dispatch).
    pub fn zero(&self, gpu: &mut Gpu, slot: u32) -> Result<()> {
        self.check_slot(slot)?;
        gpu.run_once(&[vec![Cmd::Fill {
            buffer: self.buffer,
            offset: u64::from(self.slot_base(slot)) * 4,
            bytes: self.slot_bytes(),
            value: 0,
        }]])?;
        Ok(())
    }

    /// Copies slot `src` to slot `dst` on the device (a copy command, no dispatch).
    pub fn copy(&self, gpu: &mut Gpu, src: u32, dst: u32) -> Result<()> {
        self.check_slot(src)?;
        self.check_slot(dst)?;
        if src == dst {
            return Ok(());
        }
        gpu.run_once(&[vec![Cmd::Copy {
            src: self.buffer,
            src_offset: u64::from(self.slot_base(src)) * 4,
            dst: self.buffer,
            dst_offset: u64::from(self.slot_base(dst)) * 4,
            bytes: self.slot_bytes(),
        }]])?;
        Ok(())
    }

    /// Reads a slot as one entry per layer.
    pub fn export(&self, gpu: &Gpu, slot: u32) -> Result<Vec<GdpLayerData>> {
        self.check_slot(slot)?;
        let s = &self.shape;
        let (c, hist) = (s.channels() as usize, (s.taps - 1) as usize);
        let mut out = Vec::with_capacity(self.layers as usize);
        for layer in 0..self.layers {
            let base = u64::from(self.slot_base(slot));
            let z = gpu.read_f32(
                self.buffer,
                base + u64::from(self.z_offset(layer)),
                s.z_len() as usize,
            )?;
            let w = gpu.read_f32(
                self.buffer,
                base + u64::from(self.window_offset(layer)),
                s.window_len() as usize,
            )?;
            let mut window = vec![0f32; w.len()];
            for ch in 0..c {
                for j in 0..hist {
                    window[j * c + ch] = w[ch * hist + j];
                }
            }
            out.push(GdpLayerData { z, window });
        }
        Ok(out)
    }

    /// Writes a slot from one entry per layer.
    pub fn import(&self, gpu: &mut Gpu, slot: u32, layers: &[GdpLayerData]) -> Result<()> {
        self.check_slot(slot)?;
        let s = &self.shape;
        let (c, hist) = (s.channels() as usize, (s.taps - 1) as usize);
        if layers.len() != self.layers as usize
            || layers
                .iter()
                .any(|l| l.z.len() != s.z_len() as usize || l.window.len() != c * hist)
        {
            return Err(Error::Range(
                "state import: layer count or sizes do not match the pool".into(),
            ));
        }
        for (layer, data) in layers.iter().enumerate() {
            let layer = layer as u32;
            let base = u64::from(self.slot_base(slot));
            gpu.write_f32(self.buffer, base + u64::from(self.z_offset(layer)), &data.z)?;
            let mut w = vec![0f32; c * hist];
            for ch in 0..c {
                for j in 0..hist {
                    w[ch * hist + j] = data.window[j * c + ch];
                }
            }
            gpu.write_f32(self.buffer, base + u64::from(self.window_offset(layer)), &w)?;
        }
        Ok(())
    }

    /// Releases the buffer.
    pub fn free(self, gpu: &mut Gpu) {
        gpu.destroy_buffer(self.buffer);
    }
}

/// One row of a pass as the state bookkeeping sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassRow {
    /// Conversation the row belongs to.
    pub conversation: u64,
    /// Index of the row it continues in the same pass, or `None` if it
    /// continues the committed state.
    pub parent: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
struct Pending {
    conversation: u64,
    slot: u32,
    parent: Option<u32>,
}

/// Conversations, their committed slots, and the private slots of the rows
/// of the current pass.
#[derive(Debug)]
pub struct GdpRows {
    /// The slots.
    pub pool: GdpStatePool,
    committed: HashMap<u64, u32>,
    pending: Vec<Pending>,
}

impl GdpRows {
    /// Wraps a pool without conversations.
    pub fn new(pool: GdpStatePool) -> GdpRows {
        GdpRows {
            pool,
            committed: HashMap::new(),
            pending: Vec::new(),
        }
    }

    /// Opens a conversation with the state before the first token.
    pub fn open(&mut self, gpu: &mut Gpu, conversation: u64) -> Result<()> {
        if self.committed.contains_key(&conversation) {
            return Err(Error::Range(format!(
                "conversation {conversation} is already open"
            )));
        }
        let slot = self.pool.alloc()?;
        if let Err(e) = self.pool.zero(gpu, slot) {
            self.pool.release(slot);
            return Err(e);
        }
        self.committed.insert(conversation, slot);
        Ok(())
    }

    /// Closes a conversation; the rows of the current pass are discarded.
    pub fn close(&mut self, conversation: u64) -> Result<()> {
        self.discard();
        let slot = self
            .committed
            .remove(&conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        self.pool.release(slot);
        Ok(())
    }

    /// The committed slot of a conversation.
    pub fn committed_slot(&self, conversation: u64) -> Option<u32> {
        self.committed.get(&conversation).copied()
    }

    /// The private slot of a row of the current pass.
    pub fn pending_slot(&self, row: u32) -> Option<u32> {
        self.pending.get(row as usize).map(|p| p.slot)
    }

    /// Number of rows of the current pass.
    pub fn pending_rows(&self) -> u32 {
        self.pending.len() as u32
    }

    /// Starts a pass: discards the rows of the previous one, gives every row
    /// a private slot and returns the row table (see
    /// [`crate::trunkgen::RT_WORDS`]) for the parameter buffer.
    ///
    /// Rules: a parent index is smaller than the row's own index, and parent
    /// and child belong to the same conversation.
    pub fn begin_pass(&mut self, rows: &[PassRow]) -> Result<Vec<u32>> {
        self.discard();
        if rows.is_empty() || rows.len() > crate::trunk::MAX_STAGE as usize {
            return Err(Error::Range(format!(
                "a pass has 1 to {} rows, not {}",
                crate::trunk::MAX_STAGE,
                rows.len()
            )));
        }
        let mut table = Vec::with_capacity(rows.len() * RT_WORDS as usize);
        for (i, row) in rows.iter().enumerate() {
            let source = match row.parent {
                None => self
                    .committed
                    .get(&row.conversation)
                    .copied()
                    .ok_or_else(|| {
                        Error::Range(format!(
                            "row {i}: conversation {} is not open",
                            row.conversation
                        ))
                    }),
                Some(p) => match self.pending.get(p as usize) {
                    Some(parent) if parent.conversation == row.conversation => Ok(parent.slot),
                    Some(_) => Err(Error::Range(format!(
                        "row {i}: parent {p} belongs to another conversation"
                    ))),
                    None => Err(Error::Range(format!(
                        "row {i}: parent {p} is not an earlier row"
                    ))),
                },
            };
            let slot = source.and_then(|s| self.pool.alloc().map(|d| (s, d)));
            let (source, slot) = match slot {
                Ok(v) => v,
                Err(e) => {
                    self.discard();
                    return Err(e);
                }
            };
            self.pending.push(Pending {
                conversation: row.conversation,
                slot,
                parent: row.parent,
            });
            table.extend_from_slice(&[
                row.parent.unwrap_or(RT_NONE),
                self.pool.slot_base(source),
                self.pool.slot_base(slot),
                0,
            ]);
        }
        Ok(table)
    }

    /// Commits rows of the current pass. Per conversation the selected rows
    /// must form one chain that starts at a row without parent; the private
    /// slot of the chain's last row becomes the committed slot (a pointer
    /// swap). Everything else of the pass is discarded.
    pub fn commit(&mut self, selected: &[u32]) -> Result<()> {
        let mut last: HashMap<u64, u32> = HashMap::new();
        for &r in selected {
            let p = self
                .pending
                .get(r as usize)
                .ok_or_else(|| Error::Range(format!("commit: no row {r} in the pass")))?;
            let expected = last.get(&p.conversation).copied();
            if p.parent != expected {
                return Err(Error::Range(format!(
                    "commit: row {r} does not continue the committed rows of conversation {}",
                    p.conversation
                )));
            }
            last.insert(p.conversation, r);
        }
        for (conversation, row) in last {
            let new = self.pending[row as usize].slot;
            if let Some(old) = self.committed.insert(conversation, new) {
                self.pool.release(old);
            }
            // Mark the slot as taken over so that the discard below keeps it.
            self.pending[row as usize].slot = u32::MAX;
        }
        self.discard();
        Ok(())
    }

    /// Drops the rows of the current pass: their slots return to the free
    /// list. Nothing runs on the device.
    pub fn discard(&mut self) {
        for p in self.pending.drain(..) {
            if p.slot != u32::MAX {
                self.pool.release(p.slot);
            }
        }
    }

    /// The committed state of a conversation.
    pub fn export(&self, gpu: &Gpu, conversation: u64) -> Result<Vec<GdpLayerData>> {
        let slot = self
            .committed_slot(conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        self.pool.export(gpu, slot)
    }

    /// The state a row of the current pass left (not yet committed).
    pub fn export_row(&self, gpu: &Gpu, row: u32) -> Result<Vec<GdpLayerData>> {
        let slot = self
            .pending_slot(row)
            .ok_or_else(|| Error::Range(format!("no row {row} in the pass")))?;
        self.pool.export(gpu, slot)
    }

    /// Replaces the committed state of a conversation (opens it if needed).
    pub fn import(
        &mut self,
        gpu: &mut Gpu,
        conversation: u64,
        layers: &[GdpLayerData],
    ) -> Result<()> {
        self.discard();
        let slot = match self.committed_slot(conversation) {
            Some(s) => s,
            None => {
                let s = self.pool.alloc()?;
                self.committed.insert(conversation, s);
                s
            }
        };
        self.pool.import(gpu, slot, layers)
    }

    /// Copies the committed state of a conversation into a fresh slot and
    /// returns that slot (a checkpoint the conversation can return to).
    pub fn snapshot(&mut self, gpu: &mut Gpu, conversation: u64) -> Result<u32> {
        let from = self
            .committed_slot(conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        let to = self.pool.alloc()?;
        if let Err(e) = self.pool.copy(gpu, from, to) {
            self.pool.release(to);
            return Err(e);
        }
        Ok(to)
    }

    /// Sets a conversation back to a snapshot; the snapshot stays valid.
    pub fn rollback(&mut self, gpu: &mut Gpu, conversation: u64, snapshot: u32) -> Result<()> {
        self.discard();
        let to = self
            .committed_slot(conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        self.pool.copy(gpu, snapshot, to)
    }

    /// Gives a snapshot slot back.
    pub fn release_snapshot(&mut self, snapshot: u32) {
        self.pool.release(snapshot);
    }

    /// Releases the pool.
    pub fn free(self, gpu: &mut Gpu) {
        self.pool.free(gpu);
    }
}

/// One GDP mixer sublayer, ready to be turned into stages.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpMixer {
    /// Name for reports (for example `layers.0`).
    pub name: String,
    /// Sizes.
    pub shape: GdpShape,
    /// Model width.
    pub d: u32,
    /// Streams.
    pub streams: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Index of this mixer among the GDP mixers of the model (its place in a slot).
    pub layer: u32,
    /// The stacked input projection `[wq | wk | wv | wo_gate | w_decay | w_beta]`, `proj_rows x d`.
    pub proj: MatrixRef,
    /// The output projection `wo`, `d x (H * Dv)`.
    pub wo: MatrixRef,
    /// Keep a copy of the sublayer output in the work buffer.
    pub store_update: bool,
    read_base: u32,
    taps_base: u32,
    state_base: u32,
    write_base: u32,
}

impl GdpMixer {
    /// Checks the sizes and appends the small tensors to the parameter buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: &mut ParamsBuilder,
        name: &str,
        shape: GdpShape,
        d: u32,
        streams: u32,
        eps: f32,
        layer: u32,
        proj: MatrixRef,
        wo: MatrixRef,
        p: &GdpParams,
        store_update: bool,
    ) -> Result<GdpMixer> {
        shape.check()?;
        let s = streams as usize;
        let sizes_ok = p.read_factors.len() == s
            && p.keep.len() == s
            && p.write.len() == s
            && p.norm_gain.len() == d as usize
            && p.taps.len() == (shape.channels() * shape.taps) as usize
            && p.neg_exp_a.len() == shape.heads as usize
            && p.dt_bias.len() == shape.heads as usize
            && p.out_gain.len() == shape.gate_len() as usize;
        let shapes_ok = proj.rows == shape.proj_rows()
            && proj.cols == d
            && wo.rows == d
            && wo.cols == shape.gate_len();
        if !sizes_ok || !shapes_ok {
            return Err(Error::Range(format!(
                "{name}: tensor sizes do not match the GDP shape {shape:?} at width {d}"
            )));
        }
        let read_base = push_read_params(params, &p.read_factors, &p.norm_gain);
        let taps_base = params.push(&p.taps);
        let state_base = params.push(&p.neg_exp_a);
        params.push(&p.dt_bias);
        params.push(&p.out_gain);
        let write_base = params.push(&p.keep);
        params.push(&p.write);
        Ok(GdpMixer {
            name: name.to_string(),
            shape,
            d,
            streams,
            eps,
            layer,
            proj,
            wo,
            store_update,
            read_base,
            taps_base,
            state_base,
            write_base,
        })
    }

    /// Bytes one pass reads for this sublayer.
    pub fn bytes(&self) -> SublayerBytes {
        let s = &self.shape;
        SublayerBytes {
            matrices: self.proj.bytes() + self.wo.bytes(),
            params: read_param_bytes(self.d, self.streams)
                + u64::from(s.channels() * s.taps + 2 * s.heads + s.gate_len() + 2 * self.streams)
                    * 4,
        }
    }

    /// The kernel of the state step.
    pub fn state_key(&self, stage: u32) -> TrunkKey {
        TrunkKey::GdpState(GdpStateKey {
            heads: self.shape.heads,
            key_dim: self.shape.key_dim,
            value_dim: self.shape.value_dim,
            steps: self.shape.steps,
            eps_bits: self.eps.to_bits(),
            rows: stage,
        })
    }

    /// Builds the stages of the sublayer: read, projection with
    /// convolution, state step, output projection with stream write.
    pub fn stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        ctx: &TrunkCtx<'_>,
        layout: &WorkLayout,
        pool: &GdpStatePool,
        counts: &mut CountSources,
    ) -> Result<Vec<Stage>> {
        let s = &self.shape;
        if pool.shape() != s
            || self.layer >= pool.layers()
            || layout.d != self.d
            || layout.streams != self.streams
            || layout.stage < ctx.stage
            || layout.proj_stride < s.proj_rows()
            || layout.gated_stride < s.gate_len()
        {
            return Err(Error::Range(format!(
                "{}: work layout or state pool do not match the mixer",
                self.name
            )));
        }
        let mut stages = vec![read_stage(
            gpu,
            kernels,
            ctx,
            &ReadSpec {
                d: self.d,
                streams: self.streams,
                eps: self.eps,
                streams_base: layout.streams_base,
                streams_stride: layout.streams_stride,
                out_base: layout.read_base,
                out_stride: layout.read_stride,
                params_base: self.read_base,
            },
            counts,
            &format!("{} read", self.name),
        )?];
        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} projections", self.name),
                matrix: self.proj,
                x_base: layout.read_base,
                x_stride: layout.read_stride,
                y_base: layout.proj_base,
                y_stride: layout.proj_stride,
                epilogue: Epilogue::GdpConv {
                    channels: s.channels(),
                    taps: s.taps,
                },
                epi_pc: [
                    self.taps_base,
                    ROW_TABLE_BASE,
                    pool.window_offset(self.layer),
                ],
            },
            counts,
        )?);

        let pipe = pipeline(gpu, kernels, &self.state_key(ctx.stage))?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = layout.proj_base;
        pc[2] = layout.proj_stride;
        pc[3] = self.state_base;
        pc[4] = ROW_TABLE_BASE;
        pc[5] = pool.z_offset(self.layer);
        pc[6] = layout.gated_base;
        pc[7] = layout.gated_stride;
        let buffers: [BufferId; BINDINGS - 1] =
            [ctx.state, ctx.work, ctx.work, ctx.params, ctx.params];
        // Per head and row: the state matrix is read once per sweep and
        // written once.
        let head_bytes =
            u64::from(s.value_dim * s.key_dim) * 4 * u64::from(s.steps + 2) * u64::from(ctx.stage);
        stages.push(Stage::Work(Work {
            label: format!("{} state", self.name),
            pipeline: pipe,
            buffers,
            pc,
            x_groups: 1,
            max_units: s.heads,
            seconds_per_unit: ctx.cost.seconds(head_bytes),
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: counts.fixed(s.heads),
        }));

        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} output", self.name),
                matrix: self.wo,
                x_base: layout.gated_base,
                x_stride: layout.gated_stride,
                y_base: layout.update_base,
                y_stride: layout.update_stride,
                epilogue: Epilogue::Write {
                    streams: self.streams,
                    d: self.d,
                    store_update: self.store_update,
                },
                epi_pc: [self.write_base, layout.streams_base, layout.streams_stride],
            },
            counts,
        )?);
        Ok(stages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_sizes() {
        let s = GdpShape::NANO;
        assert_eq!(s.channels(), 16896);
        assert_eq!(s.proj_rows(), 18528);
        assert_eq!(s.z_len(), 196_608);
        assert_eq!(s.window_len(), 3 * 16896);
        assert_eq!(s.layer_words(), 247_296);
        assert!(s.check().is_ok());
        let bad = GdpShape { taps: 1, ..s };
        assert!(bad.check().is_err());
    }

    #[test]
    fn factors_follow_the_specification() {
        let (read, write, keep) = stream_factors(&[0.0], &[0.0], &[0.0], 0.1);
        assert_eq!(read, [0.5]);
        assert_eq!(write, [1.0]);
        assert_eq!(keep, [0.95]);
        assert_eq!(neg_exp(&[0.0]), [-1.0]);
    }
}
