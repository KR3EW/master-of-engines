//! Packed weights from a `moe-pack` cache file instead of packing while loading: the row
//! records of every packed tensor are the same bits, the first load with a cache directory
//! writes the file and the next one finds it, a backend loaded from the cache computes the
//! same logits as one that packed in memory, and the cache of another checkpoint is never used.
//!
//! The record comparison needs only `MOE_TINY_MODEL_DIR`; the logits also a device and `glslc`
//! (or a filled `MOE_VK_CACHE_DIR`). Each part skips itself otherwise.

mod backend_support;

use std::path::PathBuf;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_format::MistralCheckpoint;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::model::{
    LoadOptions, Precision, Storage, open_pack_cache, pack_view, pack_view_from_cache,
};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("moe-vk-pack-cache-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn records_from_the_cache_equal_records_packed_in_memory() {
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    for name in ["fast-v0", "dense8-v0"] {
        let recipe = moe_pack::Recipe::builtin(name).unwrap();
        let cdir = scratch(name);
        assert!(
            open_pack_cache(&checkpoint, &recipe, &cdir, false)
                .unwrap()
                .is_none()
        );
        let (cache, written) = open_pack_cache(&checkpoint, &recipe, &cdir, true)
            .unwrap()
            .unwrap();
        assert!(written);
        let (_, again) = open_pack_cache(&checkpoint, &recipe, &cdir, true)
            .unwrap()
            .unwrap();
        assert!(!again, "the second open finds the file");
        let mut compared = 0;
        let names: Vec<String> = cache.tensors().map(|t| t.name().to_owned()).collect();
        for tensor in names {
            let view = checkpoint.weight_by_name(&tensor).unwrap();
            if view.shape().len() != 2 {
                continue;
            }
            let storage = Storage::Packed(
                moe_pack::recipe_format(&checkpoint, &recipe, &view),
                recipe.scale_search,
            );
            let Some(from_cache) = pack_view_from_cache(&view, storage, &cache).unwrap() else {
                continue;
            };
            let in_memory = pack_view(&view, storage).unwrap();
            assert_eq!(from_cache, in_memory, "{name}: `{}`", view.name());
            compared += 1;
        }
        println!("{name}: {compared} packed tensors equal, bit for bit");
        assert!(compared > 0);
        let _ = std::fs::remove_dir_all(&cdir);
    }
}

/// A cache file is a source of weights only for the checkpoint it was built from. For another
/// checkpoint (the rescaled variant: same names and shapes, other weights) the file is not found,
/// because the key is part of its name, and a file under the right name that was built from
/// something else is an error, also when the load may write a cache.
#[test]
fn a_cache_of_another_checkpoint_is_rejected() {
    let (Some(dir), Some(other_dir)) = (Checkpoint::Tiny.dir(), Checkpoint::TinyX32.dir()) else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let other = MistralCheckpoint::open(&other_dir).unwrap();
    let recipe = moe_pack::Recipe::builtin("fast-v0").unwrap();
    let cdir = scratch("other");
    let (cache, written) = open_pack_cache(&checkpoint, &recipe, &cdir, true)
        .unwrap()
        .unwrap();
    assert!(written);
    assert!(
        open_pack_cache(&other, &recipe, &cdir, false)
            .unwrap()
            .is_none(),
        "the cache of another checkpoint is not found"
    );

    // The same file under the name the other checkpoint's key gives.
    let other_key =
        moe_pack::CacheKey::for_checkpoint(&other, &recipe, moe_pack::FingerprintMode::Quick)
            .unwrap();
    let mut renamed = 0;
    for (part, path) in cache.paths().enumerate() {
        let name = moe_pack::key::cache_file_name(&recipe.name, &other_key.id(), part);
        std::fs::copy(path, cdir.join(name)).unwrap();
        renamed += 1;
    }
    assert!(renamed > 0);
    drop(cache);
    for write in [false, true] {
        let error = match open_pack_cache(&other, &recipe, &cdir, write) {
            Ok(found) => panic!(
                "a cache built from another checkpoint was accepted (write {write}, found {})",
                found.is_some()
            ),
            Err(error) => error.to_string(),
        };
        println!("write {write}: rejected: {error}");
        assert!(
            error.contains("cache was built for a different"),
            "write {write}: {error}"
        );
    }
    let _ = std::fs::remove_dir_all(&cdir);
}

/// Damaged data is noticed. A load that may write packs the cache anew, with the same bytes; one
/// that may not says so. Where nothing can be written the load goes on without a cache.
#[test]
fn a_damaged_cache_is_packed_anew_and_none_is_needed() {
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let recipe = moe_pack::Recipe::builtin("fast-v0").unwrap();
    let cdir = scratch("damaged");
    let open = |write| open_pack_cache(&checkpoint, &recipe, &cdir, write);
    let path = open(true)
        .unwrap()
        .unwrap()
        .0
        .paths()
        .next()
        .unwrap()
        .to_owned();
    let good = std::fs::read(&path).unwrap();
    let mut flipped = good.clone();
    // The last byte that is not padding belongs to the data of a tensor.
    let at = good.iter().rposition(|b| *b != 0).unwrap();
    flipped[at] ^= 1;
    for bad in [flipped, good[..good.len() - 1].to_vec()] {
        // As a new file: a mapping of the old one may still be open.
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, bad).unwrap();
        assert!(open(false).is_err());
        let (_, written) = open(true).unwrap().unwrap();
        assert!(written);
        assert!(std::fs::read(&path).unwrap() == good);
    }
    let (_, written) = open(true).unwrap().unwrap();
    assert!(!written);

    // A file where the directory should be.
    let blocked = cdir.join("file");
    std::fs::write(&blocked, b"x").unwrap();
    let none = open_pack_cache(&checkpoint, &recipe, &blocked.join("cache"), true).unwrap();
    assert!(none.is_none());
    let _ = std::fs::remove_dir_all(&cdir);
}

/// The same for a load that packs by itself: a copy of the model keeps the cache, one whose record
/// is gone does not, because nobody can tell.
#[test]
fn a_copy_keeps_the_cache_if_it_can_be_told() {
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let recipe = moe_pack::Recipe::builtin("fast-v0").unwrap();
    let cdir = scratch("copy");
    let model = cdir.join("model");
    std::fs::create_dir(&model).unwrap();
    let copy = || {
        for name in ["params.json", "consolidated.safetensors"] {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            let _ = std::fs::remove_file(model.join(name));
            std::fs::write(model.join(name), bytes).unwrap();
        }
        MistralCheckpoint::open(&model).unwrap()
    };
    let open = |c: &MistralCheckpoint, write| open_pack_cache(c, &recipe, &cdir, write);
    let (_, written) = open(&copy(), true).unwrap().unwrap();
    assert!(written);
    let (cache, written) = open(&copy(), true).unwrap().unwrap();
    assert!(!written && cache.has_record());
    moe_pack::sources::forget(cache.paths().next().unwrap());
    let other = copy();
    assert!(open(&other, false).is_err());
    let (_, written) = open(&other, true).unwrap().unwrap();
    assert!(written);
    let _ = std::fs::remove_dir_all(&cdir);
}

/// Old caches give way, the one used longest ago first; everything else in the directory stays.
#[test]
fn old_caches_give_way() {
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let recipe = moe_pack::Recipe::builtin("fast-v0").unwrap();
    let cdir = scratch("tidy");
    let (cache, _) = open_pack_cache(&checkpoint, &recipe, &cdir, true)
        .unwrap()
        .unwrap();
    let put = |name: &str, hours: u64| {
        let path = cdir.join(name);
        std::fs::write(&path, [0; 1000]).unwrap();
        let time = std::time::SystemTime::now() - std::time::Duration::from_secs(hours * 3600);
        let file = std::fs::File::options().append(true).open(&path).unwrap();
        file.set_modified(time).unwrap();
        path
    };
    let oldest = [
        put("fast-v0-00000000000000aa.p00.moepack", 50),
        put("fast-v0-00000000000000aa.p01.moepack", 50),
    ];
    let newer = put("dense8-v0-00000000000000bb.p00.moepack", 9);
    let left = put(".fast-v0-00000000000000cc.p00.moepack.tmp-7-0", 2);
    let kept = [
        put("model.safetensors", 90),
        put("notes.moepack", 90),
        // Somebody may be writing this one.
        put(".fast-v0-00000000000000dd.p00.moepack.tmp-8-0", 0),
    ];
    cache.tidy_others(cache.file_bytes() + 1500);
    assert!(oldest.iter().all(|f| !f.exists()) && !left.exists());
    assert!(newer.exists() && kept.iter().all(|f| f.exists()));
    // Never itself, however little is allowed.
    cache.tidy_others(0);
    assert!(!newer.exists() && kept.iter().all(|f| f.exists()));
    assert!(cache.paths().all(|f| f.exists()));
    let _ = std::fs::remove_dir_all(&cdir);
}

fn logits(vk: &mut VkBackend, prompt: &[u32]) -> Vec<f32> {
    vk.open(1).unwrap();
    let rows: Vec<RowRequest> = prompt
        .iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: 1,
                position: i as u64,
                parent: i.checked_sub(1).map(|p| p as u32),
            },
            token: *t,
            logits: i + 1 == prompt.len(),
        })
        .collect();
    let out = vk.forward(&rows, &PassOptions::default()).unwrap();
    let l = out.logits(prompt.len() - 1).unwrap().to_vec();
    vk.close(1).unwrap();
    l
}

#[test]
fn a_backend_loaded_from_the_cache_computes_the_same_logits() {
    let test = "a_backend_loaded_from_the_cache_computes_the_same_logits";
    let recipe = moe_pack::Recipe::builtin("fast-v0").unwrap();
    let load = LoadOptions {
        precision: Precision {
            name: "fast-v0".into(),
            classes: Vec::new(),
        },
        recipe: Some(recipe),
        ..LoadOptions::default()
    };
    let opts = |load: LoadOptions| VkOptions {
        load,
        max_context: 1024,
        max_pass_rows: 64,
        ..VkOptions::default()
    };
    let Some(mut packed) = backend_support::backend(Checkpoint::Tiny, test, opts(load.clone()))
    else {
        return;
    };
    assert!(packed.model().report.pack_cache.is_none());
    let cdir = scratch("load");
    let cached_load = LoadOptions {
        pack_cache: Some(cdir.clone()),
        write_pack_cache: true,
        ..load
    };
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7919 + 13) % 100_000).collect();
    let want = logits(&mut packed, &prompt);
    drop(packed);
    for round in 0..2 {
        let mut vk = backend_support::backend(Checkpoint::Tiny, test, opts(cached_load.clone()))
            .expect("the device was there a moment ago");
        let r = &vk.model().report;
        println!(
            "{test}: load {round}: cache {:?}, written {}, {} tensors from it, {:.3} s for the cache",
            r.pack_cache, r.pack_cache_written, r.pack_cache_tensors, r.pack_cache_seconds
        );
        assert!(r.pack_cache.is_some());
        assert_eq!(r.pack_cache_written, round == 0);
        assert!(r.pack_cache_tensors > 0);
        let got = logits(&mut vk, &prompt);
        let differ = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differ, 0, "logits differ");
    }
    let _ = std::fs::remove_dir_all(&cdir);
}
