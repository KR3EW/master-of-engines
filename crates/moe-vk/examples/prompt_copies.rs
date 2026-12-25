//! The FP16 copies for prompts from the original weights, without a device.
//!
//! `prompt_copies MODEL check` compares every value of every copy with the rounded value of the
//! checkpoint, in both orders. `prompt_copies MODEL time THREADS [ROUNDS]` measures the conversion.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use moe_format::WeightView;
use moe_pack::{PackFormat, Recipe, ScaleSearch, effective_weights};
use moe_vk::model::{DeviceModel, LoadOptions};
use moe_vk::prompt_weights::Order;

/// The value of an FP16 number, from its definition.
fn value(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 31), f64::from(h & 1023));
    let v = match e {
        0 => m * 2f64.powi(-24),
        31 => {
            return if m == 0.0 {
                f32::INFINITY.copysign(if h >> 15 == 0 { 1.0 } else { -1.0 })
            } else {
                f32::NAN
            };
        }
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    };
    (if h >> 15 == 0 { v } else { -v }) as f32
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, what) = (
        args.first().ok_or("MODEL")?,
        args.get(1).ok_or("check or time")?,
    );
    let number = |i: usize, d: usize| args.get(i).map_or(Ok(d), |v| v.parse());
    let options = |blocks, threads| LoadOptions {
        recipe: Recipe::builtin("fast-v0"),
        router_apart: true,
        prompt_copies: Some(blocks),
        threads,
        ..LoadOptions::default()
    };
    if what == "time" {
        let threads = number(2, 1)?;
        for _ in 0..number(3, 1)? {
            let (mut n, mut s, mut scaled) = (0usize, 0.0, (0usize, 0.0));
            DeviceModel::each_prompt_copy(
                dir.as_ref(),
                &options(true, threads),
                false,
                &mut |_, v, _, c, t| {
                    n += c.len();
                    s += t;
                    if v[0].scales().is_some() {
                        scaled.0 += c.len();
                        scaled.1 += t;
                    }
                    Ok(())
                },
            )?;
            println!(
                "{threads} threads: {n} values in {s:.2} s, {:.0} million per second; with block scales {} in {:.2} s",
                n as f64 / s / 1e6,
                scaled.0,
                scaled.1
            );
        }
        return Ok(());
    }
    for blocks in [false, true] {
        let (mut copies, mut tensors, mut values, mut wrong, mut changed) =
            (0, 0, 0usize, 0usize, 0usize);
        let mut fault = None;
        DeviceModel::each_prompt_copy(
            dir.as_ref(),
            &options(blocks, 4),
            false,
            &mut |(_, name), views, order, copy, _| {
                let cols = views[0].shape()[1];
                let rows = copy.len() / cols;
                let mut first = 0;
                for v in views {
                    let v: &WeightView<'_> = v;
                    let want = match effective_weights(v, PackFormat::Keep, ScaleSearch::Max) {
                        Ok(w) => w,
                        Err(e) => return Err(moe_vk::Error::Check(e.to_string())),
                    };
                    for (i, w) in want.iter().enumerate() {
                        let at = order.place(rows, cols, first + i / cols, i % cols);
                        let rounded = moe_twin::pvariant::fp16(*w);
                        changed += usize::from(rounded.to_bits() != w.to_bits());
                        wrong += usize::from(value(copy[at]).to_bits() != rounded.to_bits());
                    }
                    first += v.shape()[0];
                    values += want.len();
                    tensors += 1;
                }
                copies += 1;
                if first != rows || (order == Order::Blocks && !blocks) {
                    fault = Some(format!("{name}: {first} of {rows} rows"));
                }
                Ok(())
            },
        )?;
        if let Some(e) = fault {
            return Err(e.into());
        }
        println!(
            "blocks {blocks}: {copies} copies of {tensors} tensors, {values} values, {wrong} differ; FP16 rounds {changed}"
        );
        if wrong > 0 {
            return Err("a copy differs from the rounded weights".into());
        }
    }
    // Changing `prefill.dense_blocks` writes some copies again; with the others as they were these
    // have to be the copies of a start with it.
    let sums = |blocks, reordered| -> Result<BTreeMap<usize, u64>, moe_vk::Error> {
        let mut out = BTreeMap::new();
        DeviceModel::each_prompt_copy(
            dir.as_ref(),
            &options(blocks, 4),
            reordered,
            &mut |(at, _), _, _, copy, _| {
                let mut h = DefaultHasher::new();
                copy.hash(&mut h);
                out.insert(at, h.finish());
                Ok(())
            },
        )?;
        Ok(out)
    };
    let (strips, blocks) = (sums(false, false)?, sums(true, false)?);
    for (from, to, blocks) in [(&strips, &blocks, true), (&blocks, &strips, false)] {
        let again = sums(blocks, true)?;
        let mut now = from.clone();
        now.extend(&again);
        let other = from.iter().filter(|(k, v)| to[k] != **v).count();
        println!(
            "to blocks {blocks}: {} written again, {other} differ before, equal to a start: {}",
            again.len(),
            now == *to
        );
        if now != *to || other == 0 {
            return Err("a change of the order leaves other copies than a start".into());
        }
    }
    Ok(())
}
