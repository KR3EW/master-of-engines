//! Exact shortlist draw for a single draft row. Only the integer counts and
//! lexicographic maxima use the wider tree. Confidence keeps its 64 lanes.
use super::*;

const LANES: u32 = 256;

fn resolve() -> Result<String> {
    // Share the sampler's filtering, tie breaks and software arithmetic. Fail
    // closed if the source template changes rather than silently mixing trees.
    let bad = || Error::Plan("draft draw: incompatible resolver template".into());
    let (main, sum) = RESOLVE_BODY.split_once("// Confidence:").ok_or_else(bad)?;
    let mut body = String::from("shared float upper[CAP];\n");
    body.push_str(main);
    // A bit per iteration replaces three dynamically indexed private arrays.
    // Each lane reads only its own upper bounds. Recompute the same software
    // product for surviving candidates rather than spilling all 4096 products.
    for (old, new) in [
        ("bool keep[CAPL];", "uint kept = 0u;"),
        ("float hi[CAPL];", ""),
        ("uvec2 zz[CAPL];", ""),
        ("keep[q] = false;", ""),
        ("keep[q] = true;", "kept |= 1u << q;"),
        ("zz[q] = z;", ""),
        ("hi[q] = h1;", "upper[j] = h1;"),
        (
            "if (!keep[q] || !(hi[q] >= L)) continue;",
            "if ((kept & (1u << q)) == 0u) continue; if (!(upper[q * LS + lane] >= L)) continue;",
        ),
        (
            "sf_add(zz[q],",
            "sf_add(sf_mul(sf_from_f32(cand_e(r, j)), inv_t),",
        ),
    ] {
        if body.matches(old).count() != 1 {
            return Err(bad());
        }
        body = body.replace(old, new);
    }
    let (weights, tree) = sum.split_once("shf[lane] = wsum;").ok_or_else(bad)?;
    if HEAD_LS != 64 || !tree.contains("st = LS >> 1u") || !weights.contains("j += LS") {
        return Err(bad());
    }
    body.push_str("    // Confidence:");
    let (comment, weights) = weights.split_once('\n').ok_or_else(bad)?;
    body.push_str(comment);
    body.push_str("\n    if (lane < 64u) {\n");
    body.push_str(&weights.replace("LS", "64u"));
    body.push_str("shf[lane] = wsum;");
    let (stores, reduce) = tree.split_once("barrier();").ok_or_else(bad)?;
    body.push_str(stores);
    body.push_str("}\n    barrier();");
    body.push_str(&reduce.replace("LS", "64u"));
    Ok(body)
}

impl Head {
    pub(crate) fn chain_resolver(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        draw: &mut [Stage],
    ) -> Result<()> {
        let l = self.layout;
        let caps = gpu.caps();
        if l.cap > 4096
            || caps.max_work_group_size[0] < LANES
            || caps.max_work_group_invocations < LANES
            || caps.max_shared_memory_size < 4 * (10 * LANES + l.cap)
        {
            return Ok(());
        }
        let Some(Stage::Work(last)) = draw.last_mut() else {
            return Err(Error::Plan("missing chain resolver".into()));
        };
        if last.label != "head-resolve" || last.pc[1..4] != [1, 1, 0] {
            return Err(Error::Plan("unexpected chain resolver".into()));
        }
        let strict = self.spec.strict;
        let id = format!("draft-draw-{LANES}/{}", HeadKernel::Resolve.id(&l, strict));
        let mut src = header(LANES, strict, &id);
        src.push_str(&l.defines());
        src.push_str(&mathfn::glsl());
        src.push_str(&glsl_noise());
        src.push_str(&resolve()?);
        last.pipeline = build(gpu, kernels, &id, &src)?;
        last.label = id;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chain_sampler_preserves_confidence_tree() {
        let body = resolve().unwrap();
        assert!(!body.contains("[CAPL]"));
        let sum = body.split_once("// Confidence:").unwrap().1;
        assert!(sum.contains("j += 64u"));
        assert!(sum.contains("st = 64u >> 1u"));
        assert!(sum.contains("if (lane < 64u)"));
    }
}
