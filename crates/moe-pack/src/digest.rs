//! SHA-256 digests as values, and the fingerprints of source files.

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest as _, Sha256};

use crate::error::{Error, Result};

/// A SHA-256 digest. Serialised as 64 lower-case hex digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Digest(pub [u8; 32]);

impl Digest {
    /// Digest of a byte string.
    pub fn of(bytes: &[u8]) -> Self {
        Digest(Sha256::digest(bytes).into())
    }

    /// Parses 64 hex digits.
    pub fn from_hex(text: &str) -> Option<Self> {
        let text = text.as_bytes();
        if text.len() != 64 {
            return None;
        }
        let nibble = |b: u8| match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            _ => None,
        };
        let mut out = [0u8; 32];
        for (byte, pair) in out.iter_mut().zip(text.as_chunks::<2>().0) {
            *byte = nibble(pair[0])? << 4 | nibble(pair[1])?;
        }
        Some(Digest(out))
    }

    /// The first 16 hex digits, used in file names.
    pub fn short(&self) -> String {
        self.to_string()[..16].to_string()
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({self})")
    }
}

impl Serialize for Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Digest::from_hex(&text)
            .ok_or_else(|| serde::de::Error::custom("expected 64 lower-case hex digits"))
    }
}

/// How the weight files of the source checkpoint are fingerprinted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FingerprintMode {
    /// File size, the complete safetensors header and 16 samples of 4 KiB spread evenly over
    /// the data. Takes milliseconds; detects another model, another revision, a truncated or
    /// re-exported file, but not a deliberate edit of a few bytes between the samples.
    #[default]
    Quick,
    /// SHA-256 of the whole file. Takes about a second per 2 GB.
    Full,
}

impl FingerprintMode {
    /// Stable label.
    pub fn label(self) -> &'static str {
        match self {
            FingerprintMode::Quick => "quick",
            FingerprintMode::Full => "full",
        }
    }
}

/// Fingerprint of one source file.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceFingerprint {
    /// File name without directory.
    pub file: String,
    /// File size in bytes.
    pub size: u64,
    /// Digest according to the [`FingerprintMode`] of the key.
    pub digest: Digest,
}

/// Size of one sample of the quick fingerprint.
const SAMPLE_BYTES: u64 = 4096;
/// Number of samples of the quick fingerprint.
const SAMPLES: u64 = 16;

impl SourceFingerprint {
    /// SHA-256 of a whole file (used for `params.json` and in [`FingerprintMode::Full`]).
    pub fn full(path: &Path) -> Result<Self> {
        let io = |e| Error::io(path, e);
        let mut file = File::open(path).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let read = file.read(&mut buffer).map_err(io)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
        Ok(SourceFingerprint {
            file: file_name(path),
            size,
            digest: Digest(hasher.finalize().into()),
        })
    }

    /// Quick fingerprint of a safetensors file whose header region (length prefix and JSON)
    /// is `header_bytes` long. See [`FingerprintMode::Quick`].
    ///
    /// The digest is SHA-256 over: the text `moe-pack quick fingerprint v1`, the file size as
    /// little-endian `u64`, the header region, and 16 samples of 4096 bytes whose offsets are
    /// `header_bytes + i * (data_len - 4096) / 15` for `i = 0..16`. A data region shorter than
    /// 65536 bytes is hashed completely instead.
    pub fn quick(path: &Path, header_bytes: u64) -> Result<Self> {
        let io = |e| Error::io(path, e);
        let mut file = File::open(path).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        let header_bytes = header_bytes.min(size);
        let data_len = size - header_bytes;
        let mut hasher = Sha256::new();
        hasher.update(b"moe-pack quick fingerprint v1");
        hasher.update(size.to_le_bytes());
        let mut read_range = |offset: u64, len: u64| -> Result<()> {
            let mut buffer = vec![0u8; len as usize];
            file.seek(SeekFrom::Start(offset)).map_err(io)?;
            file.read_exact(&mut buffer).map_err(io)?;
            hasher.update(&buffer);
            Ok(())
        };
        // Headers are at most 100 MiB (limit of the reader); read in pieces of 1 MiB.
        let mut offset = 0;
        while offset < header_bytes {
            let len = (header_bytes - offset).min(1 << 20);
            read_range(offset, len)?;
            offset += len;
        }
        if data_len < SAMPLE_BYTES * SAMPLES {
            if data_len > 0 {
                read_range(header_bytes, data_len)?;
            }
        } else {
            for index in 0..SAMPLES {
                let offset = header_bytes
                    + ((data_len - SAMPLE_BYTES) as u128 * index as u128 / (SAMPLES - 1) as u128)
                        as u64;
                read_range(offset, SAMPLE_BYTES)?;
            }
        }
        Ok(SourceFingerprint {
            file: file_name(path),
            size,
            digest: Digest(hasher.finalize().into()),
        })
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trip() {
        // SHA-256 of the empty string, a published test vector.
        let empty = Digest::of(b"");
        assert_eq!(
            empty.to_string(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(Digest::from_hex(&empty.to_string()), Some(empty));
        assert_eq!(empty.short(), "e3b0c44298fc1c14");
        assert_eq!(Digest::from_hex("abc"), None);
        assert_eq!(Digest::from_hex(&"g".repeat(64)), None);
        assert_eq!(Digest::from_hex(&"A".repeat(64)), None);
        let json = serde_json::to_string(&empty).unwrap();
        assert_eq!(serde_json::from_str::<Digest>(&json).unwrap(), empty);
        assert!(serde_json::from_str::<Digest>("\"00\"").is_err());
    }
}
