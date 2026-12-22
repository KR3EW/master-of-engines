//! The attention kernels a tuning can choose by name on a real device: the
//! sublayer of the model's shape, built through the production module with
//! each choice, gives the output and the selection of the standard kernels
//! word for word, for 1 to 4 rows, below and above the selection size, with
//! records in F32 and in FP8. Skipped without a device.

mod common;

use moe_vk::attn::AttnShape;
use moe_vk::kvstore::StorePrecision;
use moe_vk::variant7::attn::fast_attn;
use moe_vk::variant8::FastChoice;
use moe_vk::variant8::attn::AttnFast;

fn choices() -> Vec<FastChoice> {
    let std = FastChoice::default();
    let mut out = vec![
        std,
        FastChoice {
            attn_kloop: true,
            ..std
        },
    ];
    for g in moe_vk::variant8::GATHER_GROUPS {
        out.push(FastChoice {
            attn_gather: g,
            ..std
        });
    }
    out.push(FastChoice {
        attn_kloop: true,
        attn_gather: 8,
        ..std
    });
    out
}

#[test]
fn attention_kernels_by_name_keep_output_and_selection() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant8 attention") else {
        return;
    };
    let choices = choices();
    for precision in [StorePrecision::F32, StorePrecision::Fp8] {
        for context in [700u32, 1500, 3000] {
            let mut rig = AttnFast::new(
                &mut gpu,
                &mut kernels,
                AttnShape::NANO,
                fast_attn(),
                precision,
                context,
                &choices,
            )
            .unwrap();
            // The rig leaves the choice of the kernel cache as it was.
            assert_eq!(kernels.fast, FastChoice::default());
            for rows in 1..=4u32 {
                let want = rig.run(&mut gpu, rows, 0).unwrap();
                assert!(want.y.iter().all(|w| *w != 0x7FC0_0000));
                for (i, c) in choices.iter().enumerate().skip(1) {
                    let got = rig.run(&mut gpu, rows, i).unwrap();
                    assert_eq!(
                        want.selection, got.selection,
                        "{precision:?} c{context} r{rows} {c:?}"
                    );
                    assert_eq!(want.y, got.y, "{precision:?} c{context} r{rows} {c:?}");
                }
            }
            rig.free(&mut gpu);
        }
    }
}
