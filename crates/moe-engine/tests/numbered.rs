//! Files with line numbers in a chat, written again without them: from the HTTP request to the
//! rows of the backend. The answers are the same with `copy_numbered` and without, and with it
//! they take fewer passes.

#[path = "numbered/beside_first_token.rs"]
mod beside_first_token;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use moe_core::backend::MtpDraft;
use moe_core::{Backend, ConversationState, ModelDesc, PassOptions, PassOutput, RowRequest};
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{CopyConfig, Engine, EngineConfig, EngineStats, ManualClock, Policy};
use moe_server::{Config, Server, ToyCodec};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

/// The bytes of [`ToyCodec`] and its control tokens.
const VOCAB: usize = 512;

/// The answers a [`Scripted`] backend knows, by the last byte of the question.
type Answers = HashMap<u8, Vec<u32>>;
/// Hears of the rows of every pass and the tokens on the path of each, before they are answered.
type Watch = Box<dyn FnMut(&[RowRequest], &[Vec<u32>]) + Send>;

/// The toy backend with a mind of its own: it answers the last question with the answer known
/// for it, computed from nothing but the tokens on the path of each row.
struct Scripted {
    inner: ToyBackend,
    answers: Answers,
    committed: HashMap<u64, Vec<u32>>,
    pass: Vec<RowRequest>,
    /// Prompt tokens that were read, for each conversation in turn.
    read: Arc<Mutex<Vec<u32>>>,
    watch: Option<Watch>,
}

impl Scripted {
    fn next(&self, path: &[u32]) -> u32 {
        let Some(end) = path.iter().rposition(|&t| t == ToyCodec::END_INST) else {
            return 0;
        };
        let question = path[end - 1] - ToyCodec::BYTE_BASE;
        let answer = &self.answers[&(question as u8)];
        match answer.strip_prefix(&path[end + 1..]) {
            Some(rest) => rest.first().copied().unwrap_or(ToyCodec::EOS),
            // Behind a wrong token.
            None => ToyCodec::BYTE_BASE + u32::from(b'?'),
        }
    }
}

impl Backend for Scripted {
    type Error = ToyError;
    type Checkpoint = usize;

    fn desc(&self) -> &ModelDesc {
        self.inner.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), ToyError> {
        self.committed.insert(c, Vec::new());
        self.inner.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), ToyError> {
        self.committed.remove(&c);
        self.inner.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.inner.committed_len(c)
    }
    fn forward(&mut self, rows: &[RowRequest], o: &PassOptions) -> Result<PassOutput, ToyError> {
        // Checks the rows: every token within the vocabulary, every position the next one.
        self.inner.forward(rows, o)?;
        self.pass = rows.to_vec();
        let mut out = PassOutput::new(self.desc().dim, VOCAB);
        let hidden = vec![0.0; self.desc().dim];
        let mut paths: Vec<Vec<u32>> = Vec::new();
        for r in rows {
            let mut path = match r.row.parent {
                Some(p) => paths[p as usize].clone(),
                None => self.committed[&r.row.conversation].clone(),
            };
            path.push(r.token);
            let logits = r.logits.then(|| {
                let mut logits = vec![0.0; VOCAB];
                logits[self.next(&path) as usize] = 60.0;
                logits
            });
            out.push_row(&hidden, logits.as_deref(), None);
            paths.push(path);
        }
        if let Some(watch) = &mut self.watch {
            watch(rows, &paths);
        }
        Ok(out)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        self.inner.commit(rows)?;
        for &i in rows {
            let r = self.pass[i as usize];
            let tokens = self.committed.get_mut(&r.row.conversation).unwrap();
            tokens.push(r.token);
            if !r.logits {
                self.read.lock().unwrap().push(r.token);
            }
        }
        Ok(())
    }
    fn checkpoint(&mut self, c: u64) -> Result<usize, ToyError> {
        self.inner.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, point: &usize) -> Result<(), ToyError> {
        self.committed.get_mut(&c).unwrap().truncate(*point);
        self.inner.rollback(c, point)
    }
    fn export_state(&self, c: u64) -> Result<ConversationState, ToyError> {
        self.inner.export_state(c)
    }
    fn import_state(&mut self, c: u64, state: ConversationState) -> Result<(), ToyError> {
        self.inner.import_state(c, state)
    }
    fn mtp_draft(&mut self, c: u64, first: u32, steps: usize) -> Result<MtpDraft, ToyError> {
        self.inner.mtp_draft(c, first, steps)
    }
    fn fork(&mut self, from: u64, to: u64, point: Option<&usize>) -> Result<(), ToyError> {
        self.inner.fork(from, to, point)?;
        let mut tokens = self.committed[&from].clone();
        tokens.truncate(point.copied().unwrap_or(usize::MAX));
        self.committed.insert(to, tokens);
        Ok(())
    }
}

struct There {
    addr: std::net::SocketAddr,
    engine: Arc<Engine>,
    read: Arc<Mutex<Vec<u32>>>,
    _stop: oneshot::Sender<()>,
}

/// A server for `users`, with the option or without. `pass`: how long a pass takes.
async fn serve(answers: &Answers, on: bool, users: usize, pass: Duration) -> There {
    serve_with(answers, on, users, pass, 0, None).await
}

/// The same with blocks of up to `blocks` rows, and somebody who hears of every pass.
async fn serve_with(
    answers: &Answers,
    on: bool,
    users: usize,
    pass: Duration,
    blocks: usize,
    watch: Option<Watch>,
) -> There {
    let read = Arc::default();
    // Given costs: how wide a chain is depends on them, and so does the number of passes.
    let clock = Arc::new(ManualClock::default());
    let ms = Duration::from_millis;
    let backend = Scripted {
        inner: ToyBackend::new(VOCAB, 0)
            .with_pass_delay(pass)
            .with_given_cost(clock.clone(), ms(10), ms(1), ms(0)),
        answers: answers.clone(),
        committed: HashMap::new(),
        pass: Vec::new(),
        read: Arc::clone(&read),
        watch,
    };
    let config = EngineConfig {
        model_id: "toy".into(),
        draft: Policy::FixedDepth(1),
        copy: CopyConfig {
            edits: true,
            blocks,
            ..CopyConfig::up_to(8)
        },
        max_rows_per_pass: 8,
        max_active: users,
        eos: vec![ToyCodec::EOS],
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::start_with_clock(backend, config, clock).unwrap());
    let config = Config {
        port: 0,
        max_concurrent: users,
        copy_numbered: on,
        ..Config::default()
    };
    let log = Arc::new(|_: &str| {});
    let server = Server::with_log(engine.clone(), Arc::new(ToyCodec), config, log);
    let listener = server.bind().await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    tokio::spawn(server.serve(listener, async {
        let _ = stopped.await;
    }));
    There {
        addr,
        engine,
        read,
        _stop: stop,
    }
}

impl There {
    async fn send(&self, messages: &Value, more: Value) -> TcpStream {
        let mut body = json!({"model": "toy", "messages": messages});
        for (key, value) in more.as_object().unwrap() {
            body[key] = value.clone();
        }
        let body = body.to_string();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut stream = TcpStream::connect(self.addr).await.unwrap();
        stream.write_all(head.as_bytes()).await.unwrap();
        stream
    }

    /// The answer, its message and its usage.
    async fn ask(&self, messages: &Value, more: Value) -> (Value, Value) {
        let mut stream = self.send(messages, more).await;
        let mut text = String::new();
        stream.read_to_string(&mut text).await.unwrap();
        let body = text.split_once("\r\n\r\n").unwrap().1;
        let said: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert!(said["error"].is_null(), "{said}");
        let mut message = said["choices"][0]["message"].clone();
        for call in message["tool_calls"].as_array_mut().into_iter().flatten() {
            // Made up by the server for each answer.
            call["id"] = Value::Null;
        }
        (message, said["usage"].clone())
    }

    /// The counters, once every request is out of the engine.
    async fn stats(&self) -> EngineStats {
        loop {
            let stats = self.engine.stats();
            if stats.active + stats.queued == 0 {
                return stats;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
}

/// A source file of `n` lines with names of its own, and its listing.
fn source(name: &str, n: usize) -> (String, String) {
    let line = |i: usize| match i % 4 {
        0 => format!("fn {name}_{}(x: &str) {{\n", i * 37 % 101),
        1 => format!("    let v{i} = \"{}\";\n", i * i % 997),
        2 => format!("\tcall(v{});\n", i * 53 % 89),
        _ => "}\n".to_owned(),
    };
    let plain: Vec<String> = (0..n).map(line).collect();
    let numbered = plain.iter().enumerate();
    let numbered = numbered
        .map(|(i, l)| format!("{:05}| {l}", i + 1))
        .collect();
    (plain.concat(), numbered)
}

/// Every 9th line another one.
fn changed(plain: &str) -> String {
    let lines = plain.split_inclusive('\n').enumerate();
    lines
        .map(|(i, l)| match i % 9 {
            8 => format!("// changed {i}\n"),
            _ => l.to_owned(),
        })
        .collect()
}

/// A call of a tool that writes `text` to a file.
fn call(text: &str) -> Vec<u32> {
    let mut out = vec![ToyCodec::TOOL_CALLS];
    out.extend(ToyCodec::text("write"));
    out.push(ToyCodec::ARGS);
    out.extend(ToyCodec::text(&json!({"content": text}).to_string()));
    out
}

const TOOLS: &str = r#"[{"type": "function", "function": {"name": "write",
    "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}}]"#;

/// One request on a fresh server, with the option and without. The passes and rows of both.
async fn compare(messages: &Value, answer: Vec<u32>, more: &Value) -> [EngineStats; 2] {
    let last = messages.as_array().unwrap().last().unwrap()["content"].as_str();
    let question = *last.unwrap().as_bytes().last().unwrap();
    let answers = Answers::from([(question, answer.clone())]);
    let mut all = Vec::new();
    for on in [false, true] {
        let there = serve(&answers, on, 1, Duration::ZERO).await;
        let said = there.ask(messages, more.clone()).await;
        let stats = there.stats().await;
        let read = there.read.lock().unwrap().clone();
        assert_eq!(said.1["completion_tokens"], answer.len() + 1);
        all.push((said, read, stats));
    }
    let [off, on] = <[_; 2]>::try_from(all).unwrap();
    assert_eq!(off.0, on.0, "the answer");
    assert_eq!(off.1, on.1, "what was read");
    assert_eq!((off.2.copied.text_rows, off.2.copied.text_accepted), (0, 0));
    [off.2, on.2]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn numbered_files_are_written_with_fewer_passes() {
    let (plain, listing) = source("lamp", 80);
    let new = changed(&plain);
    let tools: Value = serde_json::from_str(TOOLS).unwrap();
    let user = |text: String| json!([{"role": "user", "content": text}]);
    let wrapped = json!({"content": listing, "total_lines": 80}).to_string();
    let tool = json!([
        {"role": "user", "content": "Change it"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "abc123def",
            "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "abc123def", "content": wrapped},
        {"role": "user", "content": "now A"},
    ]);
    for (what, messages, answer) in [
        (
            "text",
            user(format!("<file>\n{listing}</file> A")),
            ToyCodec::text(&new),
        ),
        ("call", user(format!("```\n{listing}```\nA")), call(&new)),
        ("call after a tool", tool, call(&new)),
    ] {
        for more in [
            json!({"tools": tools, "temperature": 0}),
            json!({"tools": tools, "temperature": 0.8, "seed": 7}),
        ] {
            let [off, on] = compare(&messages, answer.clone(), &more).await;
            println!(
                "{what}: {} tokens, {} passes before, {} after; {} of {} rows from the file",
                answer.len(),
                off.passes,
                on.passes,
                on.copied.text_accepted,
                on.copied.text_rows
            );
            assert!(20 * on.passes < 17 * off.passes, "{what}");
            assert!(on.copied.text_accepted > 500, "{what}: {:?}", on.copied);
        }
    }
}

/// With copy blocks as well, long passages of the file are checked many rows at once: fewer passes
/// than with either of the two, the same answer from a backend whose rows do not depend on the
/// pass, and the same passes when the request comes again. Without a listing the option moves no
/// block.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn numbered_files_are_checked_in_blocks_too() {
    let (plain, listing) = source("lamp", 160);
    // A word here and there, and long passages as they were.
    let new: String = (plain.split_inclusive('\n').enumerate())
        .map(|(i, l)| match i % 40 {
            39 => format!("// changed {i}\n"),
            _ => l.to_owned(),
        })
        .collect();
    let tools: Value = serde_json::from_str(TOOLS).unwrap();
    let wrapped = json!({"content": listing, "total_lines": 160}).to_string();
    for (shown, answer, numbers) in [
        (format!("<file>\n{listing}</file> A"), call(&new), true),
        (format!("{listing}A"), ToyCodec::text(&new), true),
        (format!("{wrapped}\nA"), ToyCodec::text(&new), false),
        (format!("{plain}A"), ToyCodec::text(&new), false),
    ] {
        let messages = json!([{"role": "user", "content": shown}]);
        let answers = Answers::from([(b'A', answer.clone())]);
        let mut seen = Vec::new();
        for (on, blocks) in [
            (false, 0),
            (true, 0),
            (false, 128),
            (true, 128),
            (true, 128),
        ] {
            let widths: Arc<Mutex<Vec<(u64, usize)>>> = Arc::default();
            let heard = Arc::clone(&widths);
            let watch: Watch = Box::new(move |rows, _| {
                if rows[0].logits {
                    let at = rows[0].row.position.into();
                    heard.lock().unwrap().push((at, rows.len()));
                }
            });
            let there = serve_with(&answers, on, 1, Duration::ZERO, blocks, Some(watch)).await;
            let more = json!({"tools": tools, "temperature": 0});
            let (said, usage) = there.ask(&messages, more).await;
            assert_eq!(usage["completion_tokens"], answer.len() + 1);
            let stats = there.stats().await;
            let passes = widths.lock().unwrap().clone();
            seen.push((said, passes, stats.copied.text_accepted));
        }
        assert!(seen.iter().all(|s| s.0 == seen[0].0), "the answer");
        assert_eq!(seen[3], seen[4], "the same request again");
        let wide = |i: usize| seen[i].1.iter().filter(|p| p.1 >= 32).count();
        let passes = |i: usize| seen[i].1.len();
        println!(
            "{:?} passes, {:?} blocks",
            [0, 1, 2, 3].map(passes),
            [0, 1, 2, 3].map(wide)
        );
        assert_eq!((wide(0), wide(1)), (0, 0));
        if numbers {
            assert!(wide(3) > 5 && wide(3) > wide(2), "{} {}", wide(3), wide(2));
            assert!(2 * passes(3) < passes(1).min(passes(2)));
            assert!(seen[3].2 > 1000, "{} from the file", seen[3].2);
        } else {
            assert_eq!((&seen[0].1, &seen[2].1), (&seen[1].1, &seen[3].1));
        }
    }
}

/// Without a numbered file, and for an answer that has nothing of it, no pass is different. An
/// answer that quotes the numbers takes no more.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn other_requests_take_no_more_passes() {
    let (plain, listing) = source("lamp", 60);
    let prose = "A cold wind blows over the hills. In the evening it grows quiet. The light in \
                 the hut is still on, and somebody waits by the door until late.";
    for (text, answer) in [
        (format!("{plain}A"), changed(&plain)),
        ("Tell me a story A".to_owned(), prose.to_owned()),
        (format!("{listing}A"), prose.to_owned()),
        (format!("{listing}A"), listing.clone()),
    ] {
        let messages = json!([{"role": "user", "content": text}]);
        let [off, on] = compare(&messages, ToyCodec::text(&answer), &json!({})).await;
        if answer == listing {
            assert!(on.passes <= off.passes, "{} {}", on.passes, off.passes);
        } else {
            assert_eq!((on.passes, on.rows), (off.passes, off.rows));
            assert_eq!(on.copied, off.copied);
        }
    }
}

/// Two users at once with files of their own, one of whom leaves in the middle of the answer.
/// The next chat goes on from what the engine still has of the first, with the file it sends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_users_one_who_leaves_and_a_next_turn() {
    let (lamp, lamps) = source("lamp", 80);
    let (door, doors) = source("door", 80);
    let answers = Answers::from([
        (b'A', ToyCodec::text(&changed(&lamp))),
        (b'B', ToyCodec::text(&changed(&door))),
        (b'C', ToyCodec::text(&lamp)),
        // Asked for a file the chat does not have.
        (b'D', ToyCodec::text(&door)),
    ]);
    let first = json!([{"role": "user", "content": format!("{lamps}A")}]);
    let second = json!([{"role": "user", "content": format!("{doors}B")}]);
    let next = json!([first[0], {"role": "assistant", "content": changed(&lamp)},
        {"role": "user", "content": "Undo that C"}]);
    let foreign = json!([{"role": "user", "content": format!("{lamps}D")}]);
    let mut passes = Vec::new();
    for on in [false, true] {
        let there = serve(&answers, on, 2, Duration::from_micros(300)).await;
        // Both write at the same time.
        let (a, b) = tokio::join!(there.ask(&first, json!({})), there.ask(&second, json!({})));
        assert_eq!(a.0["content"], changed(&lamp));
        assert_eq!(b.0["content"], changed(&door));
        let both = there.stats().await;
        assert_eq!(both.copied.text_accepted > 300, on, "{:?}", both.copied);

        // One leaves, the other does not notice.
        let left = async {
            let mut stream = there.send(&second, json!({"stream": true})).await;
            let mut some = [0; 2000];
            stream.read_exact(&mut some).await.unwrap();
        };
        let ((), a) = tokio::join!(left, there.ask(&first, json!({"seed": 3})));
        assert_eq!(a.0["content"], changed(&lamp));
        let after = there.stats().await;
        assert_eq!(after.cancelled, 1);

        // The next turn begins with what was read and written before.
        let (said, usage) = there.ask(&next, json!({})).await;
        assert_eq!(said["content"], lamp);
        let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
        assert!(cached.unwrap() > lamps.len() as u64, "{usage}");
        let turn = there.stats().await;
        let texts = turn.copied.text_accepted - after.copied.text_accepted;
        assert_eq!(texts > 0, on, "{texts}");

        // The file of the other user is not there to copy from.
        let (said, _) = there.ask(&foreign, json!({})).await;
        assert_eq!(said["content"], door);
        let last = there.stats().await;
        println!(
            "{on}: {} passes for two at once, {} for the next turn, {} for the foreign file",
            both.passes,
            turn.passes - after.passes,
            last.passes - turn.passes
        );
        passes.push([both.passes, turn.passes - after.passes]);
        assert_eq!(last.failed, 0);
    }
    assert!(passes[1][0] < passes[0][0], "{passes:?}");
    assert!(passes[1][1] <= passes[0][1], "{passes:?}");
}
