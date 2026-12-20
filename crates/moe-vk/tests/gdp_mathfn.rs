//! The deterministic functions on a real device against their Rust twins:
//! the same sequence of operations must give the same bits. The device's own
//! division, square root, `exp` and `tanh` are probed as well and reported;
//! no kernel of the trunk uses them.

mod common;

use moe_vk::mathfn::{PROBE_DETERMINISTIC, PROBE_FUNCTIONS, probe_reference, same_bits};
use moe_vk::trunk_selftest::{probe_all, probe_inputs, probe_mathfn};

#[test]
fn deterministic_functions_are_bit_equal_on_the_device() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("deterministic_functions_are_bit_equal_on_the_device")
    else {
        return;
    };
    let results = probe_all(&mut gpu, &mut kernels, 20_000).unwrap();
    println!("device: {}", gpu.caps().device_name);
    for (i, r) in results.iter().enumerate() {
        println!(
            "{:<12} {:>6} values, {:>6} bit-equal, worst {} ulp{}",
            r.name,
            r.values,
            r.bit_equal,
            r.max_ulp,
            if i < PROBE_DETERMINISTIC {
                ""
            } else {
                "  (driver operation, not used by the kernels)"
            }
        );
    }
    for r in &results[..PROBE_DETERMINISTIC] {
        assert_eq!(
            r.bit_equal, r.values,
            "{}: the device does not compute + - * as IEEE-754 without contraction (worst {} ulp)",
            r.name, r.max_ulp
        );
    }
}

#[test]
fn edge_values_agree() {
    let Some((mut gpu, mut kernels)) = common::gpu("edge_values_agree") else {
        return;
    };
    // Around the cut-offs of exp, the series switch of expm1, signed zeros.
    let edges = [
        -200.0f32, -87.5, -87.0, -86.999, -1.0, -0.343_75, -0.343_7, -1e-30, -0.0, 0.0, 1e-30,
        0.343_7, 0.343_75, 1.0, 20.0, 87.999, 88.0, 88.001, 200.0,
    ];
    for (index, name) in PROBE_FUNCTIONS.iter().enumerate().take(PROBE_DETERMINISTIC) {
        let x: Vec<f32> = match *name {
            "recip" => vec![1.0, 1.5, 2.0, 3.0, 1e-20, 1e20, 0.999_999_94],
            "rsqrt" => vec![1.0, 2.0, 4.0, 0.25, 1e-30, 1e30, 3.999_999_8, 1e-5, 1e-6],
            "ln1p01" => vec![0.0, 1e-30, 1e-7, 0.5, 1.0],
            _ => edges.to_vec(),
        };
        let got = probe_mathfn(&mut gpu, &mut kernels, index, &x).unwrap();
        for (xi, g) in x.iter().zip(&got) {
            let want = probe_reference(index, *xi);
            assert!(
                same_bits(*g, want),
                "{name}({xi:e}): device {g:e}, twin {want:e}"
            );
        }
    }
    // The sweep covers both ends of every domain.
    assert_eq!(probe_inputs(0, 16).len(), 16);
}
