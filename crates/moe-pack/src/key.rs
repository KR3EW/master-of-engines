//! The cache key: what a pack cache was built from.

use moe_format::MistralCheckpoint;
use moe_format::mistral::PARAMS_FILE;
use serde::{Deserialize, Serialize};

use crate::codec::CODEC_REVISION;
use crate::digest::{Digest, FingerprintMode, SourceFingerprint};
use crate::error::Result;
use crate::recipe::Recipe;

/// Version of the cache file format described in `docs/formats/pack-cache.md`.
pub const FORMAT_VERSION: u32 = 1;

/// Everything a cache depends on. Two caches with equal keys hold the same bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheKey {
    /// Version of the file format.
    pub format_version: u32,
    /// Revision of the encoders.
    pub codec_revision: u32,
    /// Hash of the recipe, see [`Recipe::hash`].
    pub recipe_hash: Digest,
    /// How the weight files were fingerprinted.
    pub fingerprint_mode: FingerprintMode,
    /// `params.json` (always hashed completely) followed by the weight files in catalog order.
    pub sources: Vec<SourceFingerprint>,
}

impl CacheKey {
    /// A key from its parts, for the current format version and codec revision.
    pub fn new(recipe: &Recipe, mode: FingerprintMode, sources: Vec<SourceFingerprint>) -> Self {
        CacheKey {
            format_version: FORMAT_VERSION,
            codec_revision: CODEC_REVISION,
            recipe_hash: recipe.hash(),
            fingerprint_mode: mode,
            sources,
        }
    }

    /// The key of a recipe applied to an opened checkpoint. Reads `params.json` and, depending
    /// on the mode, samples or all of the weight files.
    pub fn for_checkpoint(
        checkpoint: &MistralCheckpoint,
        recipe: &Recipe,
        mode: FingerprintMode,
    ) -> Result<Self> {
        let mut sources = vec![SourceFingerprint::full(
            &checkpoint.dir().join(PARAMS_FILE),
        )?];
        for file in checkpoint.catalog().files() {
            sources.push(match mode {
                FingerprintMode::Quick => SourceFingerprint::quick(
                    file.path(),
                    file.file_len().saturating_sub(file.data_len()),
                )?,
                FingerprintMode::Full => SourceFingerprint::full(file.path())?,
            });
        }
        Ok(CacheKey::new(recipe, mode, sources))
    }

    /// The canonical text the identifier is computed over.
    pub fn canonical_text(&self) -> String {
        let mut text = String::from("moe-pack key v1\n");
        text.push_str(&format!("format {}\n", self.format_version));
        text.push_str(&format!("codec {}\n", self.codec_revision));
        text.push_str(&format!("recipe {}\n", self.recipe_hash));
        text.push_str(&format!("fingerprint {}\n", self.fingerprint_mode.label()));
        for source in &self.sources {
            text.push_str(&format!(
                "source {} {} {}\n",
                source.size, source.digest, source.file
            ));
        }
        text
    }

    /// Identifier of the key: SHA-256 of [`CacheKey::canonical_text`]. Its first 16 hex digits
    /// are part of the cache file name.
    pub fn id(&self) -> Digest {
        Digest::of(self.canonical_text().as_bytes())
    }

    /// The first field in which `found` differs from `self`, with both values as text.
    pub fn first_difference(&self, found: &CacheKey) -> Option<(&'static str, String, String)> {
        if self.format_version != found.format_version {
            return Some((
                "format version",
                self.format_version.to_string(),
                found.format_version.to_string(),
            ));
        }
        if self.codec_revision != found.codec_revision {
            return Some((
                "codec revision",
                self.codec_revision.to_string(),
                found.codec_revision.to_string(),
            ));
        }
        if self.recipe_hash != found.recipe_hash {
            return Some((
                "recipe",
                self.recipe_hash.to_string(),
                found.recipe_hash.to_string(),
            ));
        }
        if self.fingerprint_mode != found.fingerprint_mode {
            return Some((
                "fingerprint mode",
                self.fingerprint_mode.label().to_string(),
                found.fingerprint_mode.label().to_string(),
            ));
        }
        if self.sources.len() != found.sources.len() {
            return Some((
                "number of source files",
                self.sources.len().to_string(),
                found.sources.len().to_string(),
            ));
        }
        for (expected, found) in self.sources.iter().zip(&found.sources) {
            if expected != found {
                let show =
                    |s: &SourceFingerprint| format!("{} ({} bytes, {})", s.file, s.size, s.digest);
                return Some(("source file", show(expected), show(found)));
            }
        }
        None
    }
}

/// File name of a cache part: `<recipe name>-<first 16 hex digits of the key>.pNN.moepack`.
pub fn cache_file_name(recipe_name: &str, key_id: &Digest, part: usize) -> String {
    format!("{recipe_name}-{}.p{part:02}.moepack", key_id.short())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(file: &str, size: u64, seed: u8) -> SourceFingerprint {
        SourceFingerprint {
            file: file.to_string(),
            size,
            digest: Digest([seed; 32]),
        }
    }

    #[test]
    fn every_field_changes_the_id() {
        let recipe = Recipe::exact();
        let sources = vec![
            source("params.json", 10, 1),
            source("consolidated.safetensors", 99, 2),
        ];
        let key = CacheKey::new(&recipe, FingerprintMode::Quick, sources.clone());
        assert_eq!(key.first_difference(&key), None);
        assert_eq!(key.id(), key.clone().id());

        let mut variants = Vec::new();
        let mut k = key.clone();
        k.format_version += 1;
        variants.push(("format version", k));
        let mut k = key.clone();
        k.codec_revision += 1;
        variants.push(("codec revision", k));
        variants.push((
            "recipe",
            CacheKey::new(&Recipe::fast_v0(), FingerprintMode::Quick, sources.clone()),
        ));
        variants.push((
            "fingerprint mode",
            CacheKey::new(&recipe, FingerprintMode::Full, sources.clone()),
        ));
        let mut k = key.clone();
        k.sources.pop();
        variants.push(("number of source files", k));
        let mut k = key.clone();
        k.sources[1].size += 1;
        variants.push(("source file", k));
        let mut k = key.clone();
        k.sources[1].digest = Digest([3; 32]);
        variants.push(("source file", k));
        let mut k = key.clone();
        k.sources[0].file = "other.json".to_string();
        variants.push(("source file", k));

        let mut ids = vec![key.id()];
        for (field, variant) in variants {
            let difference = key.first_difference(&variant).unwrap();
            assert_eq!(difference.0, field);
            assert_ne!(difference.1, difference.2);
            ids.push(variant.id());
        }
        let count = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), count);
    }

    #[test]
    fn file_names() {
        let id = Digest::of(b"");
        assert_eq!(
            cache_file_name("exact", &id, 0),
            "exact-e3b0c44298fc1c14.p00.moepack"
        );
        assert_eq!(
            cache_file_name("fast-v0", &id, 12),
            "fast-v0-e3b0c44298fc1c14.p12.moepack"
        );
    }
}
