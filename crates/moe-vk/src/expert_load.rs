//! The records of the routed experts on their way from the files to the device.
//!
//! The experts are most of the weights, and every word of them moves: the shipped rows and
//! columns become records in the layout the kernels read. Each record is written once into the
//! memory that is uploaded, and the next batch is written while the last one is copied.

use std::borrow::Cow;
use std::sync::mpsc;
use std::time::Instant;

use moe_core::weights::MoeWeights;
use moe_format::WeightView;
use moe_format::readahead::Gate;

use super::{EXPERT_BATCH, LoadReport, expert_spans, layout_map};
use crate::error::{Error, Result};
use crate::kernelgen::ExpertShape;

/// The words of a buffer as the bytes the device reads.
pub(super) fn as_bytes(words: &[u32]) -> Cow<'_, [u8]> {
    if cfg!(target_endian = "little") {
        // SAFETY: every byte of a `u32` is initialised, and `u8` asks for no alignment.
        Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words))
        })
    } else {
        Cow::Owned(words.iter().flat_map(|w| w.to_le_bytes()).collect())
    }
}

/// How the records of a load are written.
pub(super) struct ExpertPacker {
    shape: ExpertShape,
    /// Where each word of a standard record goes in the layout; the same for all records.
    map: Vec<u32>,
    threads: usize,
}

impl ExpertPacker {
    pub(super) fn new(
        shape: ExpertShape,
        layout: moe_twin::variant2::Layout,
        threads: usize,
    ) -> Self {
        ExpertPacker {
            shape,
            map: layout_map(shape, layout),
            threads: threads.max(1),
        }
    }

    /// Writes one record from the codes and scales of both matrices. `standard` is scratch of
    /// the size of a record that was zero before its first use here. Every word of `out` is
    /// written, whatever it held.
    fn record(&self, tensors: [&[u8]; 4], standard: &mut [u32], out: &mut [u32]) -> Result<()> {
        let [w1, s1, w2, s2] = tensors;
        moe_twin::expert::record_from_shipped(self.shape, w1, s1, w2, s2, standard)?;
        for (word, to) in standard.iter().zip(&self.map) {
            out[*to as usize] = *word;
        }
        Ok(())
    }

    /// Writes the records of experts `first..first + n` of a block on all threads.
    fn records(
        &self,
        moe: &MoeWeights<'_>,
        first: usize,
        n: usize,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let words = self.shape.record_words() as usize;
        out.resize(n * words, 0);
        let per = n.div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            let mut threads = Vec::new();
            for (i, chunk) in out.chunks_mut(per * words).enumerate() {
                let start = first + i * per;
                threads.push(scope.spawn(move || self.some(moe, start, chunk)));
            }
            threads.into_iter().try_for_each(joined)
        })
    }

    fn some(&self, moe: &MoeWeights<'_>, first: usize, out: &mut [u32]) -> Result<()> {
        let words = self.shape.record_words() as usize;
        let mut standard = vec![0u32; words];
        let scales = |w: &WeightView<'_>| Error::Range(format!("`{}`: no scales", w.name()));
        for (e, record) in (first..).zip(out.chunks_mut(words)) {
            let (w1, w2) = (&moe.expert_w1[e], &moe.expert_w2[e]);
            let s1 = w1.scales().ok_or_else(|| scales(w1))?;
            let s2 = w2.scales().ok_or_else(|| scales(w2))?;
            let tensors = [w1.raw(), s1.raw(), w2.raw(), s2.raw()];
            self.record(tensors, &mut standard, record)?;
        }
        Ok(())
    }

    /// Hands the records of all experts of a block to `take`, batch by batch and in order: the
    /// first expert of the batch and its words. Meanwhile the next batch is written.
    pub(super) fn batches(
        &self,
        moe: &MoeWeights<'_>,
        gate: &Gate<'_>,
        report: &mut LoadReport,
        mut take: impl FnMut(usize, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let n = moe.expert_w1.len();
        let (full, ready) = mpsc::sync_channel::<(usize, Vec<u32>)>(1);
        let (empty, free) = mpsc::channel::<Vec<u32>>();
        for _ in 0..2 {
            // Cannot fail: the other end is right here.
            let _ = empty.send(Vec::new());
        }
        std::thread::scope(|scope| {
            let ahead = scope.spawn(move || -> Result<(f64, f64)> {
                let (mut read, mut written) = (0.0, 0.0);
                for first in (0..n).step_by(EXPERT_BATCH) {
                    // A closed channel: the upload stopped with an error of its own.
                    let Ok(mut words) = free.recv() else { break };
                    let k = EXPERT_BATCH.min(n - first);
                    let start = Instant::now();
                    gate.wait(expert_spans(moe, first..first + k));
                    read += start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    self.records(moe, first, k, &mut words)?;
                    written += start.elapsed().as_secs_f64();
                    if full.send((first, words)).is_err() {
                        break;
                    }
                }
                Ok((read, written))
            });
            let mut result = Ok(());
            loop {
                let start = Instant::now();
                let Ok((first, words)) = ready.recv() else {
                    break;
                };
                report.expert_wait_seconds += start.elapsed().as_secs_f64();
                result = take(first, &words);
                if result.is_err() {
                    break;
                }
                // Not needed any more after the last batch.
                let _ = empty.send(words);
            }
            // Lets the thread end if the upload stopped early.
            drop((ready, empty));
            let (read, written) = joined(ahead)?;
            report.read_wait_seconds += read;
            report.expert_reorder_seconds += written;
            result
        })
    }
}

fn joined<T>(thread: std::thread::ScopedJoinHandle<'_, Result<T>>) -> Result<T> {
    thread
        .join()
        .map_err(|_| Error::Check("expert reordering thread panicked".into()))?
}

#[cfg(test)]
mod tests {
    use moe_twin::variant2::{DownLayout, Layout, UpLayout};

    use super::*;

    /// Numbers that differ everywhere, below the largest scale code.
    fn shipped(bytes: usize, seed: u32) -> Vec<u8> {
        let mut x = seed;
        (0..bytes)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8 & 0x7f
            })
            .collect()
    }

    /// All experts of a block, in order and once, also when the upload stops early.
    #[test]
    fn batches_cover_a_block_in_order() {
        let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
            println!("SKIP: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let checkpoint = moe_format::MistralCheckpoint::open(dir).unwrap();
        let desc = moe_core::desc::ModelDesc::from_params(checkpoint.params()).unwrap();
        let weights = moe_core::weights::ModelWeights::bind(&checkpoint, &desc).unwrap();
        let moe = weights.blocks.iter().find_map(|b| match &b.ffn {
            Some((_, _, moe_core::weights::FfnWeights::Moe(moe))) => Some(moe),
            _ => None,
        });
        let moe = moe.unwrap();
        let [hidden, latent] = [0, 1].map(|i| moe.expert_w1[0].shape()[i] as u32);
        let shape = ExpertShape {
            latent,
            hidden,
            top_k: 1,
        };
        let packer = ExpertPacker::new(shape, Layout::STD, 2);
        let words = shape.record_words() as usize;
        let n = moe.expert_w1.len();
        let mut want = Vec::new();
        packer.records(moe, 0, n, &mut want).unwrap();
        let files = checkpoint.catalog().files();
        let mut report = LoadReport::default();
        moe_format::readahead::read_ahead(files, &[], 0, |gate| {
            let mut got = Vec::new();
            packer
                .batches(moe, gate, &mut report, |first, part| {
                    assert_eq!(first * words, got.len());
                    got.extend_from_slice(part);
                    Ok(())
                })
                .unwrap();
            assert!(got == want);
            let stop = packer.batches(moe, gate, &mut report, |_, _| {
                Err(Error::Check("stop".into()))
            });
            assert!(stop.is_err());
        });
    }

    /// The record as it was made before: the standard record, permuted, word by word to bytes.
    #[test]
    fn records_have_the_bytes_of_the_plain_way() {
        let layouts = [
            Layout::STD,
            Layout {
                up: UpLayout::T64,
                down: DownLayout::Grouped(2),
            },
            Layout {
                up: UpLayout::C32,
                down: DownLayout::Grouped(1),
            },
        ];
        for (latent, hidden) in [(768, 4096), (256, 512)] {
            let shape = ExpertShape {
                latent,
                hidden,
                top_k: 10,
            };
            let all = (latent * hidden) as usize;
            for layout in layouts {
                let packer = ExpertPacker::new(shape, layout, 3);
                let words = shape.record_words() as usize;
                let mut standard = vec![0; words];
                // What an earlier batch left behind must not show.
                let mut out = vec![0xdead_beef; words];
                for seed in [1, 2] {
                    let t = [all / 2, all / 32, all / 2, all / 32]
                        .map(|n| shipped(n, seed * 7 + n as u32));
                    let tensors = [&t[0][..], &t[1], &t[2], &t[3]];
                    packer.record(tensors, &mut standard, &mut out).unwrap();
                    let mut want = vec![0; words];
                    let [w1, s1, w2, s2] = tensors;
                    moe_twin::expert::record_from_shipped(shape, w1, s1, w2, s2, &mut want)
                        .unwrap();
                    super::super::to_layout(shape, layout, &mut want);
                    assert!(out == want, "{latent}x{hidden} {}", layout.name());
                    let bytes: Vec<u8> = want.iter().flat_map(|w| w.to_le_bytes()).collect();
                    assert!(as_bytes(&out)[..] == bytes[..]);
                }
            }
        }
    }
}
