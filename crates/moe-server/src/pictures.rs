//! Pictures of a request: from the data URL to numbered places in the prompt.
//!
//! The server never fetches an address a request names: it stands inside the network of its
//! operator, and the request may come from elsewhere. A picture comes with the request, as a
//! data URL, or not at all.

use std::sync::{Arc, Mutex};

use moe_image::{Geometry, Limits};
use moe_tokenizer::{ChatRequest, ContentPart, ImageTokens, Message};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::api::ApiError;
use crate::engine::{Engine, Picture, PictureShape};

/// Bytes of preprocessed pixels one request may bring: about 50 pictures of 1024 x 768.
const MAX_REQUEST_BYTES: usize = 512 << 20;

/// Bytes of preprocessed pixels kept for the next requests. A chat sends all its pictures with
/// every turn.
const MAX_KEPT_BYTES: usize = 256 << 20;

/// The file of a picture as it came, and the field it came in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PictureFile {
    /// The field, for errors.
    pub param: String,
    /// PNG, JPEG or WebP.
    pub bytes: Vec<u8>,
}

/// What a client gets that sends a picture to a server without an image encoder.
const OFF: &str = "Image input is switched off. Start the server with --vision to read pictures.";

/// Reads a content part of type `image_url` (`{"url": ...}` or the URL itself) or
/// `input_image`.
pub(crate) fn from_part(
    param: &str,
    part: &Map<String, Value>,
    on: bool,
    ignored: &mut Vec<String>,
) -> Result<PictureFile, ApiError> {
    let refuse = |param: &str, message: &str| {
        ApiError::unsupported(param, message).with_code("unsupported_content")
    };
    if !on {
        return Err(refuse(param, OFF));
    }
    let mut url = None;
    for (key, value) in part {
        let at = format!("{param}.{key}");
        match (key.as_str(), value) {
            ("type", _) | (_, Value::Null) => {}
            ("image_url", Value::String(text)) => url = Some((at, text)),
            ("image_url", Value::Object(inner)) => {
                for (key, value) in inner {
                    let at = format!("{at}.{key}");
                    match (key.as_str(), value) {
                        ("url", Value::String(text)) => url = Some((at, text)),
                        ("detail", _) => ignored.push("messages[].content[].detail".to_owned()),
                        _ => return Err(ApiError::unsupported(at, "")),
                    }
                }
            }
            ("detail", _) => ignored.push("messages[].content[].detail".to_owned()),
            _ => return Err(ApiError::unsupported(at, "")),
        }
    }
    let Some((at, url)) = url else {
        return Err(ApiError::invalid(
            format!("{param}.image_url"),
            "expected {\"url\": \"data:image/...;base64,...\"}",
        ));
    };
    let is = |prefix: &str| {
        let head = url.get(..prefix.len());
        head.is_some_and(|head| head.eq_ignore_ascii_case(prefix))
    };
    if !is("data:") {
        return Err(refuse(
            &at,
            "This server does not fetch addresses; send the picture itself as a data URL \
             (data:image/png;base64,...).",
        ));
    }
    // The type a client writes is not looked at: the first bytes of the file decide.
    let data = url
        .split_once(',')
        .filter(|(head, _)| head.to_ascii_lowercase().ends_with(";base64"))
        .map(|(_, data)| data)
        .ok_or_else(|| ApiError::invalid(&at, "expected a data URL with base64 data"))?;
    if data.len() / 4 * 3 > Limits::default().max_file_bytes + 3 {
        let limit = Limits::default().max_file_bytes;
        return Err(ApiError::invalid(
            &at,
            format!("the image file is larger than {limit} bytes"),
        ));
    }
    let bytes = base64(data).ok_or_else(|| ApiError::invalid(&at, "the base64 data is damaged"))?;
    Ok(PictureFile { param: at, bytes })
}

/// Decodes standard base64, with or without padding. `None` for anything else.
pub(crate) fn base64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches('=').as_bytes();
    if text.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    for group in text.chunks(4) {
        let mut bits = 0u32;
        for &c in group {
            let value = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            bits = bits << 6 | u32::from(value);
        }
        bits <<= 6 * (4 - group.len());
        out.extend_from_slice(&bits.to_be_bytes()[1..group.len()]);
    }
    Some(out)
}

/// A picture as the encoder will see it.
#[derive(Debug)]
struct Prepared {
    file: [u8; 32],
    digest: [u8; 32],
    cols: u32,
    rows: u32,
    width: usize,
    height: usize,
    pixels: Arc<Vec<f32>>,
}

impl Prepared {
    fn bytes(&self) -> usize {
        self.pixels.len() * 4
    }
}

/// The pictures prepared last, the latest at the end.
#[derive(Debug, Default)]
pub(crate) struct Shelf(Mutex<Vec<Arc<Prepared>>>);

impl Shelf {
    /// Decodes and scales the files of a request and gives their places in `chat` the numbers
    /// of `engine`. One request at a time, so that decoding takes one core and the memory of
    /// one picture. Must not run on a thread that serves connections.
    pub(crate) fn number(
        &self,
        chat: &mut ChatRequest,
        files: &[PictureFile],
        shape: PictureShape,
        engine: &dyn Engine,
    ) -> Result<Vec<Picture>, ApiError> {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut pictures = Vec::with_capacity(files.len());
        let mut tokens = Vec::with_capacity(files.len());
        let mut total = 0;
        for file in files {
            let key: [u8; 32] = Sha256::digest(&file.bytes).into();
            let picture = match kept.iter().position(|p| p.file == key) {
                Some(at) => kept.remove(at),
                None => Arc::new(prepare(file, key, shape)?),
            };
            total += picture.bytes();
            if total > MAX_REQUEST_BYTES {
                return Err(ApiError::invalid(
                    &file.param,
                    "too many pictures in one request; leave out older ones",
                ));
            }
            kept.push(Arc::clone(&picture));
            let mut held: usize = kept.iter().map(|p| p.bytes()).sum();
            while held > MAX_KEPT_BYTES && kept.len() > 1 {
                held -= kept.remove(0).bytes();
            }
            let places = picture.cols * picture.rows;
            let first = engine
                .picture_numbers(picture.digest, places)
                .ok_or_else(|| {
                    ApiError::new(
                        503,
                        "server_error",
                        "no_picture_numbers",
                        "The server has no numbers left for new pictures; restart it.",
                    )
                })?;
            tokens.push(ImageTokens {
                first: Some(first),
                cols: picture.cols,
                rows: picture.rows,
            });
            pictures.push(Picture {
                first,
                places,
                width: picture.width,
                height: picture.height,
                pixels: Arc::clone(&picture.pixels),
            });
        }
        drop(kept);
        let parts = chat.messages.iter_mut().flat_map(|message| match message {
            Message::User { content } | Message::Tool { content, .. } => content.as_mut_slice(),
            _ => &mut [],
        });
        let places = parts.filter_map(|part| match part {
            ContentPart::Image(image) => Some(image),
            _ => None,
        });
        for (place, image) in places.zip(tokens) {
            *place = image;
        }
        Ok(pictures)
    }
}

fn prepare(file: &PictureFile, key: [u8; 32], shape: PictureShape) -> Result<Prepared, ApiError> {
    let bad = |e: moe_image::Error| {
        ApiError::invalid(&file.param, e.to_string()).with_code("invalid_image")
    };
    let image = moe_image::decode(&file.bytes, &Limits::default()).map_err(bad)?;
    let geometry = Geometry {
        patch: shape.patch,
        merge: shape.merge,
        max_side: shape.max_side,
    };
    let pixels = moe_image::preprocess(&image, geometry).map_err(bad)?;
    Ok(Prepared {
        file: key,
        digest: pixels.digest(),
        cols: pixels.grid.cols,
        rows: pixels.grid.rows,
        width: pixels.width as usize,
        height: pixels.height as usize,
        pixels: Arc::new(pixels.data),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_is_strict() {
        for (text, bytes) in [
            ("", &b""[..]),
            ("Zg==", b"f"),
            ("Zg", b"f"),
            ("Zm8=", b"fo"),
            ("Zm9v", b"foo"),
            ("Zm9vYmFy", b"foobar"),
            ("/+8=", &[0xff, 0xef]),
        ] {
            assert_eq!(base64(text).as_deref(), Some(bytes), "{text}");
        }
        for text in ["Z", "Zm9vY", "Zm 9v", "Zm9-", "Zg==Zg=="] {
            assert_eq!(base64(text), None, "{text}");
        }
    }
}
