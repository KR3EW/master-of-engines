//! The F32 prefill kernel variants against their twins on a real device:
//! every bit-equal variant gives the bits of the write kernels' order, every
//! FMA variant the bits of the FMA twin. Small row counts in the real column
//! widths, partial tiles, the real expert shape with a few experts.

mod common;

use moe_vk::pvariant::f32::{Class, dense_variants, down_variants, up_variants};
use moe_vk::pvariant::rig::{
    DenseForm, DenseRig, ExpertRig, dense_forms, dense_kernel, down_kernel, routes, up_kernel,
};
use moe_vk::variant::rig::{Ledger, Pipelines, check_spans, submit};
use moe_vk::{Gpu, Kernels};

fn small(form: &DenseForm, rows: u32) -> DenseForm {
    DenseForm { rows, ..*form }
}

fn run_dense(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    pipes: &mut Pipelines,
    rig: &DenseRig,
    v: Option<&moe_vk::pvariant::f32::ProdVariant>,
    live: u32,
) -> (usize, usize, f64) {
    let k = dense_kernel(&rig.form, v).unwrap();
    let p = pipes.get(gpu, kernels, &k).unwrap();
    rig.clear(gpu).unwrap();
    rig.set_live(gpu, live).unwrap();
    let units = rig.units(v);
    let (steps, spans) = rig.steps(v, live, 0, units);
    if let moe_vk::variant::rig::Step::Dispatch(d) = &steps[0] {
        check_spans(gpu, d, &spans, &k.id).unwrap();
    }
    submit(gpu, &[p], 1, &mut |_| steps.clone()).unwrap();
    let class = v.map_or(Class::BitEqual, |v| v.class);
    let tokens: Vec<u32> = (0..live).collect();
    rig.check(gpu, class, &tokens).unwrap()
}

#[test]
fn dense_variants_give_the_bits_of_their_twin() {
    let Some((mut gpu, mut kernels)) = common::gpu("dense_variants_give_the_bits_of_their_twin")
    else {
        return;
    };
    let lds = gpu.caps().max_shared_memory_size;
    let mut ledger = Ledger::search();
    let mut pipes = Pipelines::default();
    let forms = dense_forms();
    for (fi, form) in forms.iter().enumerate() {
        let f = small(form, if fi == 2 { 200 } else { 136 });
        let rig = DenseRig::new(&mut gpu, &mut ledger, f, 77, 5 + fi as u64).unwrap();
        let (s, t, w) = run_dense(&mut gpu, &mut kernels, &mut pipes, &rig, None, 77);
        assert_eq!(s, t, "{} std: {w}", f.name);
        for v in dense_variants() {
            if v.shared_bytes() > lds {
                eprintln!(
                    "skip {} on this device ({} bytes of workgroup memory)",
                    v.name,
                    v.shared_bytes()
                );
                continue;
            }
            for live in [77u32, 64] {
                let (s, t, w) = run_dense(&mut gpu, &mut kernels, &mut pipes, &rig, Some(&v), live);
                assert_eq!(
                    s, t,
                    "{} {} live {live}: {} of {t} bit-equal, max {w:e}",
                    f.name, v.name, s
                );
            }
            eprintln!("ok {} {}", f.name, v.name);
        }
        rig.free(&mut gpu, &mut ledger);
    }
}

#[test]
fn expert_variants_give_the_bits_of_their_twin() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert_variants_give_the_bits_of_their_twin")
    else {
        return;
    };
    let lds = gpu.caps().max_shared_memory_size;
    let mut ledger = Ledger::search();
    let mut pipes = Pipelines::default();
    let shape = moe_vk::expert_ref::ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };
    let experts = 12;
    let tokens = 48;
    let rig = ExpertRig::new(&mut gpu, &mut ledger, shape, experts, tokens).unwrap();
    // Up-projections.
    let mut ups: Vec<Option<moe_vk::pvariant::f32::ProdVariant>> = vec![None];
    ups.extend(up_variants().into_iter().map(|mut v| {
        while v.shared_bytes() > lds && v.kb > 1 {
            v.kb /= 2;
        }
        Some(v)
    }));
    for v in &ups {
        if v.is_some_and(|v| v.shared_bytes() > lds) {
            continue;
        }
        let (tm, tn) = v.map_or((64, 16), |v| (v.tm, v.tn));
        let r = routes(tokens, experts, 10, tn, 0.5, 9);
        rig.set_routes(&mut gpu, &r).unwrap();
        let k = up_kernel(&shape, v.as_ref()).unwrap();
        let p = pipes.get(&mut gpu, &mut kernels, &k).unwrap();
        rig.clear(&mut gpu, true).unwrap();
        let (steps, spans) = rig.up_steps(&r, tm, 0, r.tile_count());
        if let moe_vk::variant::rig::Step::Dispatch(d) = &steps[0] {
            check_spans(&gpu, d, &spans, &k.id).unwrap();
        }
        submit(&mut gpu, &[p], 1, &mut |_| steps.clone()).unwrap();
        let class = v.map_or(Class::BitEqual, |v| v.class);
        let (s, t, w) = rig.check_up(&gpu, &r, class, 24).unwrap();
        assert_eq!(s, t, "{}: {s} of {t}, max {w:e}", k.id);
        eprintln!("ok {}", k.id);
    }
    // Down-projections (on the stored inner values).
    rig.restore_h(&mut gpu).unwrap();
    let mut downs: Vec<Option<moe_vk::pvariant::f32::DownVariant>> = vec![None];
    // A device with less workgroup memory checks the same code with fewer
    // columns per stage (the order of summation does not depend on it).
    downs.extend(down_variants().into_iter().map(|mut v| {
        while v.shared_bytes() > lds && v.cs > 16 {
            v.cs /= 2;
        }
        Some(v)
    }));
    for v in &downs {
        if v.is_some_and(|v| v.shared_bytes() > lds) {
            continue;
        }
        let (tm, tn) = v.map_or((128, 16), |v| (v.tm, v.tn));
        let r = routes(tokens, experts, 10, tn, 0.5, 9);
        rig.set_routes(&mut gpu, &r).unwrap();
        let k = down_kernel(&shape, v.as_ref()).unwrap();
        let p = pipes.get(&mut gpu, &mut kernels, &k).unwrap();
        rig.clear(&mut gpu, false).unwrap();
        let (steps, spans) = rig.down_steps(&r, tm, 0, r.tile_count());
        if let moe_vk::variant::rig::Step::Dispatch(d) = &steps[0] {
            check_spans(&gpu, d, &spans, &k.id).unwrap();
        }
        submit(&mut gpu, &[p], 1, &mut |_| steps.clone()).unwrap();
        let class = v.map_or(Class::BitEqual, |v| v.class);
        let (s, t, w) = rig.check_down(&gpu, &r, class, 24).unwrap();
        assert_eq!(s, t, "{}: {s} of {t}, max {w:e}", k.id);
        eprintln!("ok {}", k.id);
    }
    rig.free(&mut gpu, &mut ledger);
}
