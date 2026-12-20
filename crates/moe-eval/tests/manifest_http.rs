//! The accuracy manifest and the approximate comparison over HTTP (against a local mock).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::Duration;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_eval::corpus::{ByteTokenizer, TokenizedText, Tokenizer};
use moe_eval::describe::{Approximation, CorpusInfo, FileRef, ModelInfo, SideInfo, tokens_digest};
use moe_eval::error::Side;
use moe_eval::http::{
    APPROXIMATION_NOTE, HttpCompletions, HttpConfig, TokenTexts, TopSource, compare_http,
};
use moe_eval::manifest::{AccuracyManifest, MANIFEST_SCHEMA, WriteSection};
use moe_eval::read::{BackendSource, PositionSelect, ReadConfig, compare_read};
use moe_eval::toy::{KeyedGumbel, Perturbation, ToyBackend};
use moe_eval::write::{Chooser, StepWriter, WriteConfig, compare_write, prompts_from};

const VOCAB: usize = 300;

fn toy() -> ToyBackend {
    ToyBackend::new(VOCAB, 16, 0xFEED)
}

fn texts() -> Vec<TokenizedText> {
    (0..12)
        .map(|i| TokenizedText {
            id: format!("text-{i:02}"),
            tokens: ByteTokenizer
                .encode(&format!(
                    "Entry {i:03}. The vessel carried {} t of gravel to berth {}. \
                     Der Sack lag im Fach Nummer {}; die Summe betrug {},40 Euro.",
                    180 + 5 * i,
                    1 + i % 6,
                    i + 3,
                    50 + i
                ))
                .unwrap(),
        })
        .collect()
}

fn side(tier: &str, approximations: Vec<Approximation>) -> SideInfo {
    SideInfo {
        engine: "moe-eval-toy".into(),
        engine_version: "0.0.0".into(),
        backend: "toy".into(),
        tier: tier.into(),
        recipe: String::new(),
        approximations,
    }
}

fn manifest_for(texts: &[TokenizedText]) -> AccuracyManifest {
    AccuracyManifest::new(
        ModelInfo {
            id: "toy".into(),
            files: vec![FileRef {
                name: "weights".into(),
                bytes: 4,
                sha256: "ab".repeat(32),
            }],
        },
        VOCAB,
        side("exact", Vec::new()),
        side(
            "fast",
            vec![Approximation {
                name: "toy-logit-noise".into(),
                value: "sigma=0.1".into(),
            }],
        ),
        CorpusInfo {
            name: "unit".into(),
            revision: "1".into(),
            set: "all".into(),
            sha256: "cd".repeat(32),
            tokenizer: ByteTokenizer.id(),
            texts: texts.len(),
            tokens: texts.iter().map(|t| t.tokens.len()).sum(),
            tokens_sha256: tokens_digest(texts),
        },
    )
}

#[test]
fn manifest_round_trips_and_maps_to_the_leaderboard() {
    let texts = texts();
    let noisy = || {
        toy().perturbed(Perturbation::LogitNoise {
            sigma: 0.1,
            seed: 2,
        })
    };
    let mut manifest = manifest_for(&texts);
    assert!(
        manifest.validate().is_err(),
        "a manifest without results is not valid"
    );

    let read = compare_read(&mut toy(), &mut noisy(), &texts, &ReadConfig::default()).unwrap();
    manifest.read = Some(read.clone());
    let chooser = KeyedGumbel {
        seed: 3,
        temperature: 1.0,
    };
    let mut reference = StepWriter::new(toy(), chooser);
    let mut candidate = StepWriter::new(noisy(), chooser);
    let config = WriteConfig {
        new_tokens: 30,
        ..WriteConfig::default()
    };
    let write = compare_write(
        &mut reference,
        &mut candidate,
        &prompts_from(&texts, 32),
        &chooser.id(),
        &config,
    )
    .unwrap();
    manifest.write = Some(WriteSection {
        prompt_tokens: 32,
        report: write.clone(),
    });
    manifest.notes.push("unit test".into());
    manifest.validate().unwrap();

    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("accuracy-manifest.json");
    manifest.write(&path).unwrap();
    let loaded = AccuracyManifest::read(&path).unwrap();
    assert_eq!(loaded, manifest);
    // Writing twice gives the same bytes: no clock, no host.
    let first = std::fs::read(&path).unwrap();
    loaded.write(&path).unwrap();
    assert_eq!(first, std::fs::read(&path).unwrap());

    let json: serde_json::Value = serde_json::from_slice(&first).unwrap();
    assert_eq!(json["schema"], MANIFEST_SCHEMA);
    assert_eq!(
        json["candidate"]["approximations"][0]["name"],
        "toy-logit-noise"
    );
    assert_eq!(json["read"]["summary"]["positions"], read.summary.positions);
    assert!(json["read"]["summary"]["ci"]["kl_mean"]["lo"].is_number());
    assert!(json["write"]["token_mismatch_rate"].is_number());
    assert_eq!(json["write"]["prompt_tokens"], 32);
    assert!(json["write"]["summary"]["kl_mean"].is_number());
    assert!(json["http"].is_null());

    let accuracy = manifest.leaderboard_accuracy("toy-exact").unwrap();
    assert_eq!(accuracy["status"], "measured");
    assert_eq!(accuracy["reference_tier"], "exact");
    assert_eq!(accuracy["corpus_sha256"], "cd".repeat(32));
    assert_eq!(accuracy["reference_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(accuracy["prefill"]["positions"], read.summary.positions);
    assert_eq!(accuracy["prefill"]["kld_mean"], read.summary.kl_mean);
    assert_eq!(accuracy["prefill"]["kld_p99"], read.summary.kl_p99);
    assert_eq!(
        accuracy["prefill"]["top1_agreement_pct"].as_f64().unwrap(),
        read.summary.top1_agreement * 100.0
    );
    assert_eq!(accuracy["decode"]["positions"], write.summary.positions);
    assert_eq!(accuracy["decode"]["kld_mean"], write.summary.kl_mean);
    let old = manifest.leaderboard_accuracy_0_1("toy-exact").unwrap();
    assert_eq!(old["kld_mean"], read.summary.kl_mean);
    assert_eq!(old["reference_sha256"], accuracy["reference_sha256"]);
    assert!(old.get("status").is_none());

    // Only an `exact` reference can go to the leaderboard, and both paths are needed.
    let mut wrong = manifest.clone();
    wrong.reference.tier = "fast".into();
    assert!(wrong.leaderboard_accuracy("x").is_err());
    let mut half = manifest.clone();
    half.write = None;
    assert!(half.leaderboard_accuracy("x").is_err());
    assert!(half.leaderboard_accuracy_0_1("x").is_ok());

    // Broken files are refused without panic.
    for (name, bytes) in [
        ("empty", Vec::new()),
        ("garbage", b"{\"schema\": 1}".to_vec()),
        (
            "version",
            String::from_utf8(first.clone())
                .unwrap()
                .replace("\"0.1\"", "\"9.9\"")
                .into_bytes(),
        ),
    ] {
        let bad = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("accuracy-{name}.json"));
        std::fs::write(&bad, bytes).unwrap();
        assert!(AccuracyManifest::read(&bad).is_err(), "{name}");
    }
}

/// A local server that answers `/v1/completions` from a toy backend: the "other engine".
fn serve(
    mut backend: ToyBackend,
    chat_layout: bool,
    requests: usize,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        for _ in 0..requests {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut length = 0usize;
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0u8; length];
            reader.read_exact(&mut body).unwrap();
            let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let answer = if !request_line.starts_with("POST /v1/completions ") {
                (404, String::from("{\"error\": \"not found\"}"))
            } else if request["model"] != "toy" {
                (400, String::from("{\"error\": \"unknown model\"}"))
            } else {
                let prompt: Vec<u32> = request["prompt"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let n = request["logprobs"].as_u64().unwrap() as usize;
                assert_eq!(request["max_tokens"], 1);
                backend.open(1).unwrap();
                let rows: Vec<RowRequest> = prompt
                    .iter()
                    .enumerate()
                    .map(|(i, &token)| RowRequest {
                        row: Row {
                            conversation: 1,
                            position: i as u64,
                            parent: i.checked_sub(1).map(|p| p as u32),
                        },
                        token,
                        logits: i + 1 == prompt.len(),
                    })
                    .collect();
                let pass = backend.forward(&rows, &PassOptions::default()).unwrap();
                backend.close(1).unwrap();
                let logits = pass.logits(rows.len() - 1).unwrap();
                let lse = moe_eval::metrics::log_sum_exp(logits);
                let mut top = Vec::new();
                moe_eval::metrics::top_k(logits, n, &mut top);
                let entry =
                    |&(logit, id): &(f32, u32)| (format!("tok{id}"), id, f64::from(logit) - lse);
                let logprobs = if chat_layout {
                    let list: Vec<serde_json::Value> = top
                        .iter()
                        .map(entry)
                        .map(|(text, id, lp)| serde_json::json!({"token": text, "logprob": lp, "id": id}))
                        .collect();
                    serde_json::json!({"content": [{"token": "x", "logprob": 0.0, "top_logprobs": list}]})
                } else {
                    let map: serde_json::Map<String, serde_json::Value> = top
                        .iter()
                        .map(entry)
                        .map(|(text, _, lp)| (text, serde_json::json!(lp)))
                        .collect();
                    serde_json::json!({"top_logprobs": [map]})
                };
                (
                    200,
                    serde_json::json!({"choices": [{"text": "", "logprobs": logprobs}]})
                        .to_string(),
                )
            };
            let mut stream = reader.into_inner();
            write!(
                stream,
                "HTTP/1.1 {} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                answer.0,
                answer.1.len(),
                answer.1
            )
            .unwrap();
        }
    });
    (address, handle)
}

fn token_texts() -> TokenTexts {
    TokenTexts::new(VOCAB, |id| Some(format!("tok{id}")))
}

#[test]
fn http_comparison_against_a_mock_engine() {
    let texts = &texts()[..4];
    let config = HttpConfig {
        top_n: 20,
        top_k: 5,
        select: PositionSelect {
            stride: 6,
            offset: 5,
        },
        ..HttpConfig::default()
    };
    let positions: usize = texts
        .iter()
        .map(|t| config.select.count(t.tokens.len()))
        .sum();

    // The same model behind the endpoint: top-1 always agrees, the bound is zero up to the
    // precision of the transmitted numbers. Both answer layouts.
    for chat_layout in [false, true] {
        let (address, server) = serve(toy(), chat_layout, positions);
        let mut remote = HttpCompletions::new(&address, "toy", Duration::from_secs(20));
        let mut reference = toy();
        let report = compare_http(
            &mut BackendSource::new(&mut reference, Side::Reference),
            &mut remote,
            &token_texts(),
            texts,
            &config,
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(remote.requests as usize, positions);
        assert_eq!(report.positions, positions);
        assert_eq!(report.top1_agreement, 1.0);
        assert_eq!(report.topk_agreement, 1.0);
        assert!(
            report.kl_lower_bound_mean < 1e-9,
            "{}",
            report.kl_lower_bound_mean
        );
        assert_eq!(report.unresolved_tokens, 0);
        assert_eq!(report.approximation, APPROXIMATION_NOTE);
        assert!(report.reference_mass_covered_mean > 0.5);
        assert!(!report.endpoint.contains("127.0.0.1"));
    }

    // A disturbed model behind the endpoint: the bound is positive and below the divergence
    // that the full logits give on the same positions.
    let noisy = || {
        toy().perturbed(Perturbation::LogitNoise {
            sigma: 0.3,
            seed: 8,
        })
    };
    let (address, server) = serve(noisy(), false, positions);
    let mut remote = HttpCompletions::new(&address, "toy", Duration::from_secs(20));
    let mut reference = toy();
    let report = compare_http(
        &mut BackendSource::new(&mut reference, Side::Reference),
        &mut remote,
        &token_texts(),
        texts,
        &config,
    )
    .unwrap();
    server.join().unwrap();
    let exact_config = ReadConfig {
        select: config.select,
        ..ReadConfig::default()
    };
    let exact = compare_read(&mut toy(), &mut noisy(), texts, &exact_config).unwrap();
    assert_eq!(exact.summary.positions, report.positions);
    assert!(report.kl_lower_bound_mean > 0.0);
    assert!(report.kl_lower_bound_mean <= exact.summary.kl_mean + 1e-9);
    assert!(report.kl_lower_bound_mean > 0.2 * exact.summary.kl_mean);
    assert!((report.top1_agreement - exact.summary.top1_agreement).abs() < 1e-12);
    assert_eq!(
        report.top1_agreement_decided,
        exact.summary.top1_agreement_decided
    );
    let ci = report.kl_lower_bound_mean_ci.unwrap();
    assert!(ci.lo <= report.kl_lower_bound_mean && report.kl_lower_bound_mean <= ci.hi);

    // The report fits into a manifest and survives the file.
    let mut manifest = manifest_for(texts);
    manifest.http = Some(report);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("accuracy-http.json");
    manifest.write(&path).unwrap();
    assert_eq!(AccuracyManifest::read(&path).unwrap(), manifest);
}

#[test]
fn http_failures_are_errors_not_numbers() {
    // Wrong model name: the server answers 400.
    let (address, server) = serve(toy(), false, 1);
    let mut remote = HttpCompletions::new(&address, "other", Duration::from_secs(20));
    let error = remote.top(&[1, 2, 3], 5).unwrap_err().to_string();
    server.join().unwrap();
    assert!(error.contains("status 400"), "{error}");

    // Nobody listens.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let mut remote = HttpCompletions::new(&address, "toy", Duration::from_secs(5));
    assert!(remote.top(&[1], 5).is_err());

    // An answer that is not JSON.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buffer = [0u8; 4096];
        let _ = stream.read(&mut buffer);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello")
            .unwrap();
    });
    let mut remote = HttpCompletions::new(&address, "toy", Duration::from_secs(5));
    let error = remote.top(&[1], 5).unwrap_err().to_string();
    server.join().unwrap();
    assert!(error.contains("not JSON"), "{error}");

    // Bad settings.
    let mut reference = toy();
    let mut source = BackendSource::new(&mut reference, Side::Reference);
    let bad = HttpConfig {
        top_k: 30,
        top_n: 20,
        ..HttpConfig::default()
    };
    assert!(compare_http(&mut source, &mut remote, &token_texts(), &texts(), &bad).is_err());
}
