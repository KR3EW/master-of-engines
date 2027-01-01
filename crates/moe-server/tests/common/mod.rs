//! Shared helpers of the integration tests: a server in the same process
//! with the toy engine, and a small HTTP/1.1 client.
#![allow(dead_code)]

pub mod json_mask;

use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use moe_server::{
    Capabilities, ChatCodec, Config, ModelInfo, Server, ToyCodec, ToyEngine, ToyScript,
};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

pub const MODEL: &str = "toy-model";

pub struct TestServer {
    pub addr: SocketAddr,
    pub engine: Arc<ToyEngine>,
    pub logs: Arc<Mutex<Vec<String>>>,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

pub fn capabilities() -> Capabilities {
    Capabilities {
        grammar: false,
        logprobs: true,
        max_top_logprobs: 5,
        pictures: None,
    }
}

pub fn test_config() -> Config {
    Config {
        port: 0,
        max_concurrent: 4,
        ..Config::default()
    }
}

pub async fn start(script: ToyScript) -> TestServer {
    start_with(script, test_config(), capabilities(), Arc::new(ToyCodec)).await
}

pub async fn start_with(
    script: ToyScript,
    config: Config,
    capabilities: Capabilities,
    codec: Arc<dyn ChatCodec>,
) -> TestServer {
    let engine = Arc::new(ToyEngine::new(
        ModelInfo {
            id: MODEL.to_owned(),
            context_length: 4096,
            capabilities,
        },
        script,
    ));
    let logs = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&logs);
    let server = Server::with_log(
        engine.clone(),
        codec,
        config,
        Arc::new(move |line: &str| sink.lock().unwrap().push(line.to_owned())),
    );
    let listener = server.bind().await.expect("bind");
    let addr = listener.local_addr().expect("address");
    let (shutdown, stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        server
            .serve(listener, async {
                let _ = stopped.await;
            })
            .await
            .expect("serve");
    });
    TestServer {
        addr,
        engine,
        logs,
        shutdown: Some(shutdown),
    }
}

impl TestServer {
    pub fn log_lines(&self) -> Vec<Value> {
        self.logs
            .lock()
            .unwrap()
            .iter()
            .map(|line| serde_json::from_str(line).expect("log line is JSON"))
            .collect()
    }

    /// Waits for the `chat` log line of a request id.
    pub async fn chat_log(&self, id: &str) -> Value {
        for _ in 0..200 {
            if let Some(line) = self
                .log_lines()
                .into_iter()
                .find(|line| line["event"] == "chat" && line["id"] == id)
            {
                return line;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("no chat log line for {id}");
    }

    pub async fn wait_cancelled(&self, count: u64) {
        let counters = self.engine.counters();
        for _ in 0..300 {
            if counters.cancelled.load(Ordering::SeqCst) >= count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "engine saw {} cancellations, expected {count}",
            counters.cancelled.load(Ordering::SeqCst)
        );
    }

    pub async fn post(&self, body: &Value) -> HttpResponse {
        self.send(
            "POST",
            "/v1/chat/completions",
            &[],
            body.to_string().as_bytes(),
        )
        .await
    }

    pub async fn get(&self, path: &str) -> HttpResponse {
        self.send("GET", path, &[], b"").await
    }

    pub async fn send(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> HttpResponse {
        let mut stream = self.open(method, path, headers, body).await;
        let mut raw = Vec::new();
        // A reset after the answer (the server closed while we were still
        // sending a too-large body) still leaves the answer readable.
        let _ = stream.read_to_end(&mut raw).await;
        HttpResponse::parse(&raw)
    }

    /// Sends a request and returns the open connection.
    pub async fn open(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> TcpStream {
        let mut stream = TcpStream::connect(self.addr).await.expect("connect");
        let mut head = format!(
            "{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\nContent-Length: {}\r\n",
            body.len()
        );
        if method == "POST"
            && !headers
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case("content-type"))
        {
            head.push_str("Content-Type: application/json\r\n");
        }
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        let _ = stream.write_all(head.as_bytes()).await;
        let _ = stream.write_all(body).await;
        stream
    }
}

#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn parse(raw: &[u8]) -> Self {
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap_or_else(|| panic!("no header end in {:?}", String::from_utf8_lossy(raw)));
        let head = String::from_utf8_lossy(&raw[..split]).into_owned();
        let mut lines = head.split("\r\n");
        let status = lines
            .next()
            .and_then(|line| line.split(' ').nth(1))
            .and_then(|code| code.parse().ok())
            .expect("status line");
        let headers: Vec<(String, String)> = lines
            .filter_map(|line| line.split_once(':'))
            .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
            .collect();
        let mut body = raw[split + 4..].to_vec();
        if headers
            .iter()
            .any(|(name, value)| name == "transfer-encoding" && value.contains("chunked"))
        {
            body = dechunk(&body);
        }
        HttpResponse {
            status,
            headers,
            body,
        }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("body is not JSON ({e}): {}", self.text()))
    }

    /// The `data:` payloads of an event stream; `[DONE]` stays a string.
    pub fn events(&self) -> Vec<Value> {
        self.text()
            .split("\n\n")
            .filter_map(|block| block.strip_prefix("data: "))
            .map(|data| {
                if data == "[DONE]" {
                    Value::String(data.to_owned())
                } else {
                    serde_json::from_str(data)
                        .unwrap_or_else(|e| panic!("chunk is not JSON ({e}): {data}"))
                }
            })
            .collect()
    }
}

fn dechunk(mut raw: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    while let Some(end) = raw.windows(2).position(|window| window == b"\r\n") {
        let size = usize::from_str_radix(String::from_utf8_lossy(&raw[..end]).trim(), 16)
            .expect("chunk size");
        raw = &raw[end + 2..];
        if size == 0 || raw.len() < size {
            break;
        }
        body.extend_from_slice(&raw[..size]);
        raw = &raw[(size + 2).min(raw.len())..];
    }
    body
}

/// A script that answers with a plain text.
pub fn say(text: &str) -> ToyScript {
    ToyScript {
        tokens: ToyCodec::text(text),
        ..ToyScript::default()
    }
}

/// Joins the deltas of a stream: (reasoning, content).
pub fn joined(events: &[Value]) -> (String, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    for event in events {
        let delta = &event["choices"][0]["delta"];
        if let Some(text) = delta["reasoning_content"].as_str() {
            reasoning.push_str(text);
        }
        if let Some(text) = delta["content"].as_str() {
            content.push_str(text);
        }
    }
    (reasoning, content)
}
