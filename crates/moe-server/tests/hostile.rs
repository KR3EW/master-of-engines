//! Clients that mean harm: memory, time and connections of the server, and what others get to
//! see. The memory is counted in this process, so the tests run one after the other.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::{MODEL, TestServer, capabilities, say, start, start_with, test_config};
use moe_server::{ChatCodec, CodecError, Config, OutputSplitter, ToyCodec, ToyScript};
use moe_tokenizer::{ChatRequest, EncodedPrompt};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Counts the bytes in use.
struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator unchanged; only sizes are counted.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        MOST.fetch_max(now, Ordering::Relaxed);
        // SAFETY: the caller keeps the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller keeps the contract of `dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static MEMORY: Counting = Counting;

static ALONE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Bytes in use now; from here on the most is counted anew.
fn begin_counting() -> usize {
    let now = NOW.load(Ordering::Relaxed);
    MOST.store(now, Ordering::Relaxed);
    now
}

fn most_since(begin: usize) -> usize {
    MOST.load(Ordering::Relaxed).saturating_sub(begin)
}

async fn is_idle(server: &TestServer) {
    for _ in 0..500 {
        let requests = server.get("/health").await.json()["requests"].clone();
        if requests["active"] == 0 && requests["queued"] == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("a place is still taken");
}

/// A few bytes of JSON can be some hundred bytes in memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn small_values_do_not_take_memory_without_bounds() {
    let _alone = ALONE.lock().await;
    let server = start(say("ok")).await;
    let many = |value: &str| vec![value; (4 << 20) / (value.len() + 1)].join(",");
    let user = r#"{"role":"user","content":"a"}"#;
    for (what, body) in [
        (
            "messages",
            format!(r#"{{"messages":[{}]}}"#, many(r#"{"":0}"#)),
        ),
        ("messages", format!(r#"{{"messages":[{}]}}"#, many("[]"))),
        (
            "stop",
            format!(r#"{{"messages":[{user}],"stop":[{}]}}"#, many(r#"{"":0}"#)),
        ),
        (
            "n",
            format!(r#"{{"messages":[{user}],"n":[{}]}}"#, many(r#"{"":0}"#)),
        ),
        (
            "arguments",
            format!(
                r#"{{"messages":[{user},{{"role":"assistant","tool_calls":[{{"id":"a","type":"function","function":{{"name":"f","arguments":{{"a":[{}]}}}}}}]}}]}}"#,
                many(r#"{"":0}"#)
            ),
        ),
    ] {
        let begin = begin_counting();
        let response = server
            .send("POST", "/v1/chat/completions", &[], body.as_bytes())
            .await;
        let factor = most_since(begin) / body.len();
        assert_eq!(response.status, 400, "{what}");
        assert!(response.body.len() < 1000, "{what}");
        assert!(
            factor < 40,
            "{what}: {factor} times the size of the request"
        );
    }
}

/// Commas and brackets in a text are no values: a long text is a request like any other.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_text_full_of_brackets_is_no_problem() {
    let _alone = ALONE.lock().await;
    let server = start(say("ok")).await;
    for text in ["[,{".repeat(400_000), "\\\",[{\\".repeat(200_000)] {
        let body = json!({"messages": [{"role": "user", "content": text}]});
        let response = server.post(&body).await;
        // It gets as far as the context length.
        assert_eq!(
            response.json()["error"]["code"],
            "context_length_exceeded",
            "{}",
            response.text()
        );
    }
}

/// Requests wait for a place only once they are read; until then nothing else limits them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn many_unfinished_requests_do_not_add_up() {
    let _alone = ALONE.lock().await;
    const LARGEST: usize = 1 << 20;
    let config = Config {
        max_body_bytes: LARGEST,
        ..test_config()
    };
    let server = start_with(say("ok"), config, capabilities(), Arc::new(ToyCodec)).await;
    let part = vec![b' '; LARGEST - 1024];
    let begin = begin_counting();
    let mut open = Vec::new();
    for _ in 0..80 {
        let mut stream = TcpStream::connect(server.addr).await.unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {LARGEST}\r\n\r\n"
        );
        stream.write_all(head.as_bytes()).await.unwrap();
        // The server may leave it lying: no more than it takes.
        let _ = tokio::time::timeout(Duration::from_millis(100), stream.write_all(&part)).await;
        open.push(stream);
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    let most = most_since(begin);
    assert!(most < 40 * LARGEST, "{} MiB", most >> 20);
    // Small requests are not held up by it.
    let body = json!({"messages": [{"role": "user", "content": "Hi"}]});
    let answer = tokio::time::timeout(Duration::from_secs(2), server.post(&body)).await;
    assert_eq!(answer.expect("a small request waits").status, 200);
    // And large ones are taken again as soon as those have gone.
    drop(open);
    let text = "a".repeat(LARGEST / 2);
    let body = json!({"messages": [{"role": "user", "content": text}]});
    let answer = tokio::time::timeout(Duration::from_secs(5), server.post(&body)).await;
    let answer = answer.expect("a large request waits");
    assert_eq!(answer.json()["error"]["code"], "context_length_exceeded");
}

/// Takes its time for every prompt.
struct SlowCodec;

impl ChatCodec for SlowCodec {
    fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt, CodecError> {
        std::thread::sleep(Duration::from_secs(1));
        ToyCodec.encode_chat(request)
    }
    fn splitter(&self, start_in_thinking: bool) -> Box<dyn OutputSplitter + '_> {
        Box::new(ToySplit(start_in_thinking))
    }
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        ToyCodec.token_bytes(id)
    }
    fn reasoning_efforts(&self) -> Vec<String> {
        ToyCodec.reasoning_efforts()
    }
    fn default_reasoning_effort(&self) -> Option<String> {
        ToyCodec.default_reasoning_effort()
    }
}

/// No answer gets this far.
struct ToySplit(bool);

impl OutputSplitter for ToySplit {
    fn push(&mut self, _: u32, _: &mut Vec<moe_tokenizer::OutputEvent>) -> Result<(), CodecError> {
        Ok(())
    }
    fn finish(&mut self, _: &mut Vec<moe_tokenizer::OutputEvent>) {}
    fn in_thinking(&self) -> bool {
        self.0
    }
}

/// While a long text becomes a prompt, the answers of others go on.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_long_text_does_not_hold_up_other_connections() {
    let _alone = ALONE.lock().await;
    let server = start_with(
        say("ok"),
        test_config(),
        capabilities(),
        Arc::new(SlowCodec),
    )
    .await;
    let body = json!({"messages": [{"role": "user", "content": "a".repeat(1 << 20)}]}).to_string();
    let mut long = server
        .open("POST", "/v1/chat/completions", &[], body.as_bytes())
        .await;
    let mut slowest = Duration::ZERO;
    for _ in 0..12 {
        let started = Instant::now();
        assert_eq!(server.get("/health").await.status, 200);
        slowest = slowest.max(started.elapsed());
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let mut answer = Vec::new();
    long.read_to_end(&mut answer).await.unwrap();
    assert!(String::from_utf8_lossy(&answer).contains("context_length_exceeded"));
    assert!(slowest < Duration::from_millis(500), "{slowest:?}");
}

/// What the server changed is named in a header, which clients and proxies read only up to a
/// few kilobytes, and in the log.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_list_of_changes_is_cut_short() {
    let _alone = ALONE.lock().await;
    let server = start(say("ok")).await;
    let mut messages = vec![json!({"role": "user", "content": "a"})];
    messages.extend((0..5000).map(|_| json!({"role": "assistant", "content": ""})));
    messages.push(json!({"role": "user", "content": "b"}));
    let response = server.post(&json!({ "messages": messages })).await;
    assert_eq!(response.status, 200);
    let named = response.header("x-moe-adjusted").unwrap();
    assert!(named.len() < 2000, "a header of {} bytes", named.len());
    assert!(named.contains("messages[1] left out"), "{named}");
    assert!(named.contains("4992 more"), "{named}");
}

/// Stop strings are searched after every token.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_stop_strings_do_not_slow_the_answer_down() {
    let _alone = ALONE.lock().await;
    let server = start(say(&"abcdefgh".repeat(250))).await;
    let stop: Vec<String> = (0..15)
        .map(|i| format!("{}{i}", "h".repeat(1 << 20)))
        .collect();
    let body = json!({"messages": [{"role": "user", "content": "a"}], "stop": stop});
    let started = Instant::now();
    let response = tokio::time::timeout(Duration::from_secs(8), server.post(&body)).await;
    let response = response.expect("too slow");
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(
        response.json()["choices"][0]["message"]["content"],
        "abcdefgh".repeat(250)
    );
    println!("{:?}", started.elapsed());
}

/// Clients that hang up anywhere: no place stays taken and the server goes on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clients_that_hang_up_leave_nothing_behind() {
    let _alone = ALONE.lock().await;
    let config = Config {
        max_concurrent: 2,
        max_queue: 4,
        ..test_config()
    };
    let script = ToyScript {
        delay: Duration::from_millis(1),
        prompt_delay: Duration::from_millis(3),
        ..say(&"word ".repeat(40))
    };
    let server = start_with(script, config, capabilities(), Arc::new(ToyCodec)).await;
    let mut state = 0x2026_1231_u64;
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) % n
    };
    for _ in 0..60 {
        let mut clients = Vec::new();
        for _ in 0..8 {
            let body = json!({"messages": [{"role": "user", "content": "a"}],
                "stream": below(2) == 0})
            .to_string();
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let cut = match below(3) {
                0 => below(request.len() as u64) as usize,
                _ => request.len(),
            };
            let (wait, half) = (below(25), below(4) == 0);
            let addr = server.addr;
            clients.push(tokio::spawn(async move {
                let mut stream = TcpStream::connect(addr).await.unwrap();
                let _ = stream.write_all(&request.as_bytes()[..cut]).await;
                if half {
                    let _ = stream.shutdown().await;
                }
                let mut some = [0; 64];
                let _ =
                    tokio::time::timeout(Duration::from_millis(wait), stream.read(&mut some)).await;
            }));
        }
        for client in clients {
            client.await.unwrap();
        }
    }
    is_idle(&server).await;
    let body = json!({"messages": [{"role": "user", "content": "a"}]});
    assert_eq!(server.post(&body).await.status, 200);
}

/// Nothing a client writes as a value comes out in the log, in the counters or in what
/// everybody can read.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_value_of_a_request_is_shown_to_others() {
    let _alone = ALONE.lock().await;
    let server = start(say("Zwiebelkuchen")).await;
    let valid = json!({
        "model": MODEL, "stream": false, "max_tokens": 50, "temperature": 0.7, "top_p": 0.9,
        "top_k": 20, "min_p": 0.1, "seed": 3, "stop": ["x"], "reasoning_effort": "low",
        "logprobs": true, "top_logprobs": 1, "tool_choice": "auto", "user": "u",
        "prompt_cache_key": "k", "metadata": {}, "service_tier": "auto", "n": 1,
        "prediction": {"type": "content", "content": "p"},
        "response_format": {"type": "text"},
        "tools": [{"type": "function", "function": {"name": "f", "description": "d",
            "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "s", "name": "n"},
            {"role": "user", "content": [{"type": "text", "text": "u"}]},
            {"role": "assistant", "content": "c", "reasoning_content": "r", "tool_calls": [
                {"id": "abc123def", "type": "function",
                    "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "abc123def", "content": "r"},
        ],
    });
    fn places(value: &Value, at: &str, out: &mut Vec<String>) {
        out.push(at.to_owned());
        match value {
            Value::Object(map) => map
                .iter()
                .for_each(|(k, v)| places(v, &format!("{at}/{k}"), out)),
            Value::Array(list) => {
                (list.iter().enumerate()).for_each(|(i, v)| places(v, &format!("{at}/{i}"), out))
            }
            _ => {}
        }
    }
    let mut all = Vec::new();
    places(&valid, "", &mut all);
    let mut statuses = std::collections::BTreeMap::new();
    // The name of an effort is no text of a conversation: what it became is reported with it.
    let places = all
        .iter()
        .filter(|p| !p.is_empty() && *p != "/reasoning_effort");
    for place in places {
        for secret in [
            json!("Apfelstrudel"),
            json!(["Apfelstrudel"]),
            json!({"type": "Apfelstrudel"}),
            json!([{"type": "text", "text": "Apfelstrudel"}]),
        ] {
            let mut body = valid.clone();
            *body.pointer_mut(place).unwrap() = secret;
            let status = server.post(&body).await.status;
            *statuses.entry(status).or_insert(0) += 1;
            assert!([200, 400, 404].contains(&status), "{place}: {status}");
        }
    }
    println!("{statuses:?}");
    let logs = server.logs.lock().unwrap().join("\n");
    let seen = [
        logs,
        server.get("/health").await.text(),
        server.get("/v1/moe/stats").await.text(),
        server.get("/v1/models").await.text(),
    ];
    for text in seen {
        for secret in ["Apfelstrudel", "Zwiebelkuchen"] {
            let at = text.find(secret);
            assert_eq!(at, None, "{}", &text[at.unwrap_or(0).saturating_sub(300)..]);
        }
    }
}
