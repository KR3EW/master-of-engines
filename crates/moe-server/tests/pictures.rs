//! Pictures over HTTP: from the data URL to numbered places in the prompt.

mod common;

use std::sync::Arc;

use common::{MODEL, capabilities, start, start_with, test_config};
use moe_server::{Capabilities, PictureShape, ToyCodec, ToyScript};
use serde_json::{Value, json};

/// A PNG file of one colour as a data URL.
fn url(width: u32, height: u32, colour: [u8; 3]) -> String {
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_image_data(&colour.repeat((width * height) as usize))
        .unwrap();
    writer.finish().unwrap();
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::from("data:image/png;base64,");
    for group in file.chunks(3) {
        let word =
            group.iter().fold(0u32, |w, b| w << 8 | u32::from(*b)) << (8 * (3 - group.len()));
        for i in 0..4 {
            let digit = DIGITS[(word >> (18 - 6 * i) & 63) as usize];
            text.push(if i > group.len() { '=' } else { digit.into() });
        }
    }
    text
}

fn picture(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url, "detail": "high"}})
}

fn ask(messages: Value) -> Value {
    json!({"model": MODEL, "messages": messages})
}

fn seeing() -> Capabilities {
    Capabilities {
        pictures: Some(PictureShape {
            patch: 14,
            merge: 2,
            max_side: 1540,
        }),
        ..capabilities()
    }
}

#[tokio::test]
async fn pictures_become_numbered_places() {
    let server = start_with(
        ToyScript::default(),
        test_config(),
        seeing(),
        Arc::new(ToyCodec),
    )
    .await;
    let (red, blue) = (url(80, 50, [200, 0, 0]), url(80, 50, [0, 0, 200]));
    let text = json!({"type": "text", "text": "x"});
    let request = ask(json!([
        {"role": "user", "content": [text, picture(&red), picture(&blue)]},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": [picture(&red)]},
    ]));
    let response = server.post(&request).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let sent = server.engine.last_request().unwrap();
    // 80 x 50 pixels are 3 x 2 tokens.
    let [a, b, c] = sent.pictures.as_slice() else {
        panic!("{} pictures", sent.pictures.len());
    };
    assert_eq!((a.places, a.width, a.height), (6, 84, 56));
    assert_eq!(a.pixels.len(), 3 * 84 * 56);
    assert_ne!(a.first, b.first, "two pictures, one number");
    assert_eq!((a.first, &a.pixels), (c.first, &c.pixels));
    let places: Vec<u32> = sent
        .prompt
        .iter()
        .copied()
        .filter(|t| *t >= 1 << 31)
        .collect();
    let run = |first: u32| first..first + 6;
    let want: Vec<u32> = run(a.first)
        .chain(run(b.first))
        .chain(run(a.first))
        .collect();
    assert_eq!(places, want);

    // The same picture in the next request has the same numbers.
    let next = ask(json!([{"role": "user", "content": [picture(&blue)]}]));
    assert_eq!(server.post(&next).await.status, 200);
    let again = server.engine.last_request().unwrap();
    assert_eq!(again.pictures[0].first, b.first);
}

/// The same pictures through `/v1/messages` give the same prompt.
#[tokio::test]
async fn pictures_of_the_messages_api_are_the_same() {
    let config = moe_server::Config {
        messages_api: true,
        ..test_config()
    };
    let server = start_with(ToyScript::default(), config, seeing(), Arc::new(ToyCodec)).await;
    let red = url(80, 50, [200, 0, 0]);
    let text = json!({"type": "text", "text": "x"});
    let chat = ask(json!([{"role": "user", "content": [text, picture(&red)]}]));
    assert_eq!(server.post(&chat).await.status, 200);
    let wanted = server.engine.last_request().unwrap();

    let send = async |source: Value| {
        let image = json!({"type": "image", "source": source});
        let body = ask(json!([{"role": "user", "content": [text, image]}])).to_string();
        let path = "/v1/messages";
        server.send("POST", path, &[], body.as_bytes()).await
    };
    let data = red.split_once(',').unwrap().1;
    let source = json!({"type": "base64", "media_type": "image/png", "data": data});
    let response = send(source).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let sent = server.engine.last_request().unwrap();
    assert_eq!(sent.prompt, wanted.prompt);
    assert_eq!(sent.pictures[0].pixels, wanted.pictures[0].pixels);

    // Never fetched, and damaged ones are named by their place.
    let response = send(json!({"type": "url", "url": "https://example.com/a.png"})).await;
    assert_eq!(response.status, 400);
    assert!(
        response.text().contains("does not fetch"),
        "{}",
        response.text()
    );
    let damaged = json!({"type": "base64", "media_type": "image/png", "data": "AAAA"});
    let response = send(damaged).await;
    assert_eq!(response.status, 400);
    assert!(
        response.text().contains("messages[0].content[1]"),
        "{}",
        response.text()
    );
}

#[tokio::test]
async fn what_is_no_picture_is_refused_with_its_place() {
    let server = start_with(
        ToyScript::default(),
        test_config(),
        seeing(),
        Arc::new(ToyCodec),
    )
    .await;
    let good = url(28, 28, [1, 2, 3]);
    for (role, part, code, says) in [
        (
            "user",
            picture("https://example.com/a.png"),
            "unsupported_content",
            "does not fetch",
        ),
        (
            "user",
            picture("file:///etc/passwd"),
            "unsupported_content",
            "does not fetch",
        ),
        (
            "user",
            picture("data:image/png;base64,AAAA"),
            "invalid_image",
            "not a PNG",
        ),
        (
            "user",
            picture("data:image/png;base64,A?AA"),
            "invalid_value",
            "base64",
        ),
        (
            "user",
            picture("data:image/png,AAAA"),
            "invalid_value",
            "base64",
        ),
        (
            "user",
            json!({"type": "image_url"}),
            "invalid_value",
            "data:image",
        ),
        (
            "system",
            picture(&good),
            "unsupported_content",
            "user and tool",
        ),
        (
            "assistant",
            picture(&good),
            "unsupported_content",
            "user and tool",
        ),
    ] {
        let request = ask(json!([{"role": role, "content": [part]}]));
        let response = server.post(&request).await;
        assert_eq!(response.status, 400, "{says}");
        let error = &response.json()["error"];
        assert_eq!(error["code"], code, "{error}");
        assert!(error["message"].as_str().unwrap().contains(says), "{error}");
        let param = error["param"].as_str().unwrap();
        assert!(param.starts_with("messages[0].content"), "{error}");
    }
}

#[tokio::test]
async fn without_the_encoder_the_answer_names_the_option() {
    let server = start(ToyScript::default()).await;
    let request = ask(json!([{"role": "user", "content": [picture(&url(28, 28, [0; 3]))]}]));
    let response = server.post(&request).await;
    assert_eq!(response.status, 400);
    let error = &response.json()["error"];
    assert_eq!(error["code"], "unsupported_content");
    assert!(
        error["message"].as_str().unwrap().contains("--vision"),
        "{error}"
    );
}
