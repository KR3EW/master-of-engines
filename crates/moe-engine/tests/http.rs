//! The engine behind the HTTP server, with clients that do not read, read slowly or leave.
//!
//! The stubs of `moe-server` answer at the pace of the server. Here the engine runs ahead, as it
//! does on a device, so the answer is done while the client still has to take it.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use moe_engine::toy::ToyBackend;
use moe_engine::{Engine, EngineConfig, EngineStats, Policy};
use moe_server::{ChatCodec, CodecError, Config, OutputSplitter, Server, ToyCodec};
use moe_tokenizer::{ChatRequest, EncodedPrompt, OutputEvent};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpSocket, TcpStream};
use tokio::sync::oneshot;

/// Every token is a word.
struct Words;

impl OutputSplitter for Words {
    fn push(&mut self, id: u32, events: &mut Vec<OutputEvent>) -> Result<(), CodecError> {
        events.push(OutputEvent::Text(format!("w{id} ")));
        Ok(())
    }
    fn finish(&mut self, _: &mut Vec<OutputEvent>) {}
    fn in_thinking(&self) -> bool {
        false
    }
}

impl ChatCodec for Words {
    fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt, CodecError> {
        ToyCodec.encode_chat(request)
    }
    fn splitter(&self, _: bool) -> Box<dyn OutputSplitter + '_> {
        Box::new(Words)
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

/// More than any system keeps for a client that does not read.
const LONG: u32 = 40_000;

struct There {
    addr: SocketAddr,
    engine: Arc<Engine>,
    logs: Arc<Mutex<Vec<String>>>,
    stop: Option<oneshot::Sender<()>>,
    /// As the second signal does it, after the engine was stopped.
    at_once: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
}

/// A server for one user. `pass`: how long the engine takes for a token.
async fn serve(pass: Duration, more: impl FnOnce(&mut Config)) -> There {
    let engine = Engine::start(
        ToyBackend::new(400, 0).with_pass_delay(pass),
        EngineConfig {
            model_id: "toy".into(),
            draft: Policy::Off,
            context_length: 200_000,
            max_active: 1,
            ..EngineConfig::default()
        },
    );
    let engine = Arc::new(engine.unwrap());
    let mut config = Config {
        port: 0,
        max_concurrent: 1,
        queue_timeout: Duration::from_secs(3),
        ..Config::default()
    };
    more(&mut config);
    let logs = Arc::new(Mutex::new(Vec::new()));
    let sink = logs.clone();
    let log = Arc::new(move |line: &str| sink.lock().unwrap().push(line.to_owned()));
    let server = Server::with_log(engine.clone(), Arc::new(Words), config, log);
    let listener = server.bind().await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let (at_once, second) = oneshot::channel::<()>();
    let first = async {
        let _ = stopped.await;
    };
    let task = tokio::spawn(server.serve_until(listener, first, async {
        let _ = second.await;
    }));
    There {
        addr,
        engine,
        logs,
        stop: Some(stop),
        at_once: Some(at_once),
        task,
    }
}

impl There {
    async fn until(&self, what: &str, done: impl Fn(&EngineStats) -> bool) {
        let begun = Instant::now();
        while !done(&self.engine.stats()) {
            let late = begun.elapsed() > Duration::from_secs(60);
            assert!(!late, "{what}: {:?}", self.engine.stats());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn logged(&self, event: &str) -> bool {
        self.logs.lock().unwrap().iter().any(|l| l.contains(event))
    }

    /// Asks for `tokens` tokens, for a client that reads the answer now or later.
    async fn ask(&self, tokens: u32, stream: bool) -> TcpStream {
        self.ask_with(TcpSocket::new_v4().unwrap(), tokens, stream)
            .await
    }

    /// The same with a small window, so that little of the answer is on its way.
    ///
    /// Not for a client that is to be quick: packets on loopback have up to 64 KB, and to a window
    /// below that Linux sometimes sends only one piece whenever a timer of up to 200 ms runs out.
    /// All of it arrives, but at 100 KB in a second.
    async fn ask_small(&self, tokens: u32, stream: bool) -> TcpStream {
        let socket = TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(16 << 10).unwrap();
        self.ask_with(socket, tokens, stream).await
    }

    async fn ask_with(&self, socket: TcpSocket, tokens: u32, stream: bool) -> TcpStream {
        let mut stream_ = socket.connect(self.addr).await.unwrap();
        let body = json!({"model": "toy", "messages": [{"role": "user", "content": "x"}],
            "max_tokens": tokens, "stream": stream, "temperature": 0})
        .to_string();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream_.write_all(head.as_bytes()).await.unwrap();
        stream_
    }

    /// Requests that are served and that wait, as the server says.
    async fn places(&self) -> (u64, u64) {
        let mut stream = TcpStream::connect(self.addr).await.unwrap();
        let ask = b"GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n";
        stream.write_all(ask).await.unwrap();
        let text = self.rest(&mut stream).await;
        let body = text.split("\r\n\r\n").nth(1).unwrap();
        let said: serde_json::Value = serde_json::from_str(body).unwrap();
        let count = |what: &str| said["requests"][what].as_u64().unwrap();
        (count("active"), count("queued"))
    }

    async fn until_places(&self, active: u64, queued: u64) {
        let begun = Instant::now();
        while self.places().await != (active, queued) {
            let late = begun.elapsed() > Duration::from_secs(60);
            assert!(!late, "{active} and {queued}: {:?}", self.places().await);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Everything until the connection ends. If it does not, says who waits for whom.
    async fn rest(&self, stream: &mut TcpStream) -> String {
        match read_all(stream, QUIET).await {
            Ok(text) => text,
            Err(what) => {
                let logs = self.logs.lock().unwrap();
                let last = logs[logs.len().saturating_sub(12)..].join("\n  ");
                panic!(
                    "{what}\nengine: {:?}\nthe server said last:\n  {last}",
                    self.engine.stats()
                );
            }
        }
    }

    /// The status of a short question.
    async fn status(&self) -> String {
        let text = self.rest(&mut self.ask(5, false).await).await;
        text.lines().next().unwrap_or_default().to_owned()
    }
}

/// Longest time without a single byte. How long the whole takes says nothing: a slow connection is
/// not one that was forgotten.
const QUIET: Duration = Duration::from_secs(60);

/// Everything until the connection ends, or what is known of it when nothing came for `quiet`.
async fn read_all(stream: &mut TcpStream, quiet: Duration) -> Result<String, String> {
    let (mut all, begun) = (Vec::new(), Instant::now());
    let mut some = vec![0; 64 << 10];
    loop {
        match tokio::time::timeout(quiet, stream.read(&mut some)).await {
            // An error is an end as well: a connection that was cut off.
            Ok(Ok(0) | Err(_)) => return Ok(String::from_utf8_lossy(&all).into_owned()),
            Ok(Ok(n)) => all.extend_from_slice(&some[..n]),
            Err(_) => break,
        }
    }
    let tail = String::from_utf8_lossy(&all[all.len().saturating_sub(300)..]).into_owned();
    Err(format!(
        "nothing for {quiet:?}, and the connection is open. Read {} bytes in {:?}, the last: \
         {tail:?}\nsockets: {}",
        all.len(),
        begun.elapsed(),
        sockets(stream)
    ))
}

/// Both ends as Linux sees them. What the server has written is what was read and what lies in
/// the two queues.
fn sockets(stream: &TcpStream) -> String {
    let (Ok(here), Ok(there)) = (stream.local_addr(), stream.peer_addr()) else {
        return "it has no address any more".into();
    };
    let Ok(table) = std::fs::read_to_string("/proc/net/tcp") else {
        return "this system does not say".into();
    };
    let port = |a: SocketAddr| format!(":{:04X}", a.port());
    let end = |from: SocketAddr, to: SocketAddr| {
        let of = |l: &&str| {
            let mut fields = l.split_whitespace().skip(1);
            fields.next().is_some_and(|a| a.ends_with(&port(from)))
                && fields.next().is_some_and(|a| a.ends_with(&port(to)))
        };
        let line = table.lines().find(of).unwrap_or("gone");
        line.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    format!(
        "(local remote state to-send:to-read timer:when retries)\n  client {}\n  server {}",
        end(here, there),
        end(there, here)
    )
}

fn words(text: &str) -> usize {
    text.matches("\"content\":\"w").count()
}

/// One user, and a client that asked for a long answer and does not read it, as a computer that
/// went to sleep. The next one gets its answer, and when the first wakes up it has all of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_that_nobody_fetches_takes_no_place() {
    let t = serve(Duration::ZERO, |_| {}).await;
    let mut sleeps = t.ask(LONG, true).await;
    t.until("the engine is done", |s| s.completed == 1).await;
    assert_eq!(t.status().await, "HTTP/1.1 200 OK");
    let text = t.rest(&mut sleeps).await;
    assert_eq!(words(&text), LONG as usize);
    assert!(text.contains("[DONE]"));
}

/// The memory for such answers has a limit: beyond it they keep their place, as long as nobody
/// fetches them or leaves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answers_that_nobody_fetches_have_a_limit() {
    let t = serve(Duration::ZERO, |c| {
        c.max_unread_bytes = 100 << 10;
        c.queue_timeout = Duration::from_millis(500);
    })
    .await;
    let sleeps = t.ask(LONG, true).await;
    t.until("the engine is done", |s| s.completed == 1).await;
    assert!(t.status().await.contains("503"));
    drop(sleeps);
    t.until_places(0, 0).await;
    assert_eq!(t.status().await, "HTTP/1.1 200 OK");
}

/// A client that takes nothing for so long loses its connection, and the engine stops writing for
/// it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_takes_nothing_is_cut_off() {
    let limit = Duration::from_secs(1);
    let t = serve(Duration::from_micros(50), |c| c.write_timeout = Some(limit)).await;
    let mut sleeps = t.ask_small(190_000, true).await;
    t.until("the engine stops", |s| s.cancelled == 1).await;
    assert!(t.logged("\"write_timeout\",\"level\""));
    // It wakes up: what was on its way, and then the end of the connection without `[DONE]`.
    let text = t.rest(&mut sleeps).await;
    assert!(words(&text) > 0 && !text.contains("[DONE]"));
    assert_eq!(t.status().await, "HTTP/1.1 200 OK");
}

/// One that is slow but steady is not, however long all of it takes. It has to take enough for the
/// system to have room again within the limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_client_gets_everything() {
    let limit = Duration::from_secs(3);
    let t = serve(Duration::ZERO, |c| c.write_timeout = Some(limit)).await;
    let mut slow = t.ask_small(8000, true).await;
    let (mut all, begun) = (Vec::new(), Instant::now());
    let mut some = vec![0; 16 << 10];
    loop {
        match slow.read(&mut some).await.unwrap() {
            0 => break,
            n => all.extend_from_slice(&some[..n]),
        }
        // At most 160 KB in a second.
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let text = String::from_utf8_lossy(&all);
    assert_eq!(words(&text), 8000);
    assert!(text.contains("[DONE]"));
    assert!(begun.elapsed() > 2 * limit, "{:?}", begun.elapsed());
}

/// Who gives up in the queue is never computed, and the next one does not wait for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn who_leaves_the_queue_is_not_computed() {
    for stream in [true, false] {
        let t = serve(Duration::from_millis(1), |c| {
            c.queue_timeout = Duration::from_secs(60);
        })
        .await;
        let first = t.ask(100_000, true).await;
        t.until("the first one is there", |s| s.requests == 1).await;
        let mut waiting = Vec::new();
        for _ in 0..5 {
            waiting.push(t.ask(5000, stream).await);
        }
        t.until_places(1, 5).await;
        drop(waiting);
        t.until_places(1, 0).await;
        drop(first);
        assert_eq!(t.status().await, "HTTP/1.1 200 OK");
        assert_eq!(t.engine.stats().requests, 2, "stream {stream}");
    }
}

/// The second signal ends the server at once, also with a client that does not read. One that
/// reads still gets to know that its answer was cut off.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_signal_waits_for_nobody() {
    for reads in [false, true] {
        let mut t = serve(Duration::from_micros(50), |_| {}).await;
        let mut client = Some(t.ask_small(190_000, true).await);
        t.until("it is there", |s| s.requests == 1).await;
        let reader = reads.then(|| {
            let mut client = client.take().unwrap();
            tokio::spawn(async move { read_all(&mut client, QUIET).await })
        });
        // Some MB, so that the buffers are full. The log says below whether they were.
        t.until("the buffers are full", |s| s.passes > 10_000).await;
        let begun = Instant::now();
        let _ = t.stop.take().unwrap().send(());
        let engine = t.engine.clone();
        let ends = tokio::task::spawn_blocking(move || engine.shutdown());
        ends.await.unwrap();
        let _ = t.at_once.take().unwrap().send(());
        // The grace period is 30 seconds.
        let ended = tokio::time::timeout(Duration::from_secs(10), &mut t.task).await;
        assert!(ended.is_ok(), "reads {reads}: after {:?}", begun.elapsed());
        // It was in the way until the end, or this says nothing.
        assert!(reads || t.logged("\"shutdown_timeout\""));
        if let Some(reader) = reader {
            let text = reader.await.unwrap().unwrap();
            assert!(text.contains("\"error\""), "it does not say why it ended");
        }
    }
}

/// A connection without a request does not hold up the end, and an answer that is being read may
/// finish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_server_ends_when_the_answers_do() {
    let mut t = serve(Duration::from_millis(1), |_| {}).await;
    let _idle = TcpStream::connect(t.addr).await.unwrap();
    let mut reads = t.ask(300, true).await;
    t.until("it is there", |s| s.requests == 1).await;
    let begun = Instant::now();
    let _ = t.stop.take().unwrap().send(());
    let text = t.rest(&mut reads).await;
    assert_eq!(words(&text), 300);
    let ended = tokio::time::timeout(Duration::from_secs(20), &mut t.task).await;
    assert!(ended.is_ok(), "after {:?}", begun.elapsed());
}

/// Clients that read, read a part and leave, never read, or leave at once, in random order and
/// several at a time. Afterwards no place and no share of the memory is lost.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clients_of_every_kind_leave_nothing_behind() {
    // Room for one long answer that nobody fetches, not for two.
    let t = serve(Duration::ZERO, |c| {
        c.max_unread_bytes = 3 << 20;
        c.queue_timeout = Duration::from_secs(60);
        c.max_queue = 100;
    })
    .await;
    let t = Arc::new(t);
    let mut seed = 20_261_226_u64;
    let mut below = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % n
    };
    for round in 0..12 {
        let mut clients = Vec::new();
        for client in 0..5 {
            let (kind, pause, stream) = (below(4), below(60), below(3) > 0);
            let tokens = [5, 300, 6000, LONG][below(4) as usize];
            let t = t.clone();
            clients.push(tokio::spawn(async move {
                // Printed only if the test fails.
                let who = format!("client {client} of round {round}");
                let begun = Instant::now();
                println!("{who}: kind {kind}, {tokens} tokens, stream {stream}");
                let mut client = t.ask(tokens, stream).await;
                match kind {
                    0 | 1 => {
                        let text = t.rest(&mut client).await;
                        assert!(text.starts_with("HTTP/1.1 200"), "{text}");
                        if stream {
                            assert_eq!(words(&text), tokens as usize);
                        }
                    }
                    2 => {
                        let mut some = [0; 4096];
                        let _ = client.read(&mut some).await;
                    }
                    _ => tokio::time::sleep(Duration::from_millis(pause)).await,
                }
                println!("{who}: done after {:?}", begun.elapsed());
            }));
        }
        for c in clients {
            c.await.unwrap();
        }
    }
    // Twice, because the second one needs the share of the first.
    for _ in 0..2 {
        let done = t.engine.stats().completed;
        let sleeps = t.ask(LONG, true).await;
        t.until("the engine is done", |s| s.completed == done + 1)
            .await;
        assert_eq!(t.status().await, "HTTP/1.1 200 OK");
        drop(sleeps);
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    let stats = t.engine.stats();
    assert_eq!((stats.active, stats.queued, stats.failed), (0, 0, 0));
}

/// The clients here wait as long as something comes, however long it takes, and no longer. Then
/// they say how far it came.
#[tokio::test]
async fn a_client_waits_for_progress_and_not_for_the_end() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let quiet = Duration::from_secs(2);
    let mut client = TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let (mut server, _) = listener.accept().await.unwrap();
    let writes = tokio::spawn(async move {
        for _ in 0..30 {
            server.write_all(b"x").await.unwrap();
            tokio::time::sleep(quiet / 20).await;
        }
        server
    });
    // It never ends the connection, but it was busy for longer than the limit.
    let said = read_all(&mut client, quiet).await.unwrap_err();
    assert!(said.contains("Read 30 bytes"), "{said}");
    #[cfg(target_os = "linux")]
    assert!(said.contains("server ") && !said.contains("gone"), "{said}");
    drop(writes.await.unwrap());
    assert_eq!(read_all(&mut client, quiet).await.unwrap(), "");
}
