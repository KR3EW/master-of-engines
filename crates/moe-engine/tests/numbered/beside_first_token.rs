//! `copy_numbered` of the server and `first_token_first` of the engine, both at once and without
//! copied blocks: several chats with files of their own whose answers begin with a control token.
//! The worker stands still between two rounds and goes on only when a test says so, on the clock
//! of a stage. What a client does is waited for, so every run does the same in the same order.

use std::future::Future;

use moe_engine::stage::{Rounds, Stage};
use moe_server::{EngineError, Event, EventStream, GenerateRequest, ModelInfo};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::task::JoinHandle;

use super::*;

const THOUGHT: &str = "Go through the file";

/// What the backend computed.
#[derive(Clone, Debug, PartialEq)]
enum Did {
    /// A step of a prompt, by its last token: the last one ends with the letter of the question.
    Read(u32),
    /// Whose answers a pass wrote, by that letter, and how many tokens each had before.
    Pass(Vec<(u8, usize)>),
}

/// The engine as the server sees it. It tells the test when a request is in its queue, and when
/// one has been given up.
struct Told {
    engine: Arc<Engine>,
    asked: UnboundedSender<()>,
    left: UnboundedSender<()>,
    given: Given,
}

/// The texts each request brought to copy from, by the letter of its question.
type Given = Arc<Mutex<Vec<(u8, Vec<String>)>>>;

impl moe_server::Engine for Told {
    fn models(&self) -> Vec<ModelInfo> {
        moe_server::Engine::models(&*self.engine)
    }

    fn generate(&self, request: GenerateRequest) -> Result<EventStream, EngineError> {
        let texts = request.copy_texts.iter().map(|t| ToyCodec::render(t));
        let given = (answers(&request.prompt).0, texts.collect());
        self.given.lock().unwrap().push(given);
        let mut from = moe_server::Engine::generate(&*self.engine, request)?;
        let (to, stream) = EventStream::channel(1 << 14);
        let left = self.left.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    () = to.cancelled() => {
                        drop(from);
                        let _ = left.send(());
                        return;
                    }
                    event = from.next() => {
                        let Some(event) = event else { return };
                        let ends = matches!(event, Event::End(_));
                        let _ = to.send(event).await;
                        if ends {
                            return;
                        }
                    }
                }
            }
        });
        let _ = self.asked.send(());
        Ok(stream)
    }
}

struct Table {
    // Goes before the engine does.
    rounds: Rounds,
    there: There,
    did: Arc<Mutex<Vec<Did>>>,
    asked: UnboundedReceiver<()>,
    left: UnboundedReceiver<()>,
    given: Given,
}

/// Only so that a test that fails does not hang.
async fn soon<T>(what: impl Future<Output = T>) -> T {
    let limit = Duration::from_secs(120);
    tokio::time::timeout(limit, what).await.expect("it comes")
}

/// The letter of the question a path answers, and the tokens of the answer on it.
fn answers(path: &[u32]) -> (u8, usize) {
    let end = path.iter().rposition(|t| *t == ToyCodec::END_INST).unwrap();
    let letter = (path[end - 1] - ToyCodec::BYTE_BASE) as u8;
    (letter, path.len() - 1 - end)
}

impl Table {
    /// `foreign`: what no draft for the answer to a question may end with.
    async fn new(known: &Answers, copy: bool, first: bool, foreign: &[(u8, &str)]) -> Table {
        let stage = Arc::new(Stage::default());
        let did: Arc<Mutex<Vec<Did>>> = Arc::default();
        let read = Arc::default();
        let (clock, log) = (stage.clone(), did.clone());
        let foreign: Vec<(u8, Vec<u32>)> = foreign
            .iter()
            .map(|(letter, name)| (*letter, ToyCodec::text(name)))
            .collect();
        let watch = move |rows: &[RowRequest], paths: &[Vec<u32>]| {
            clock.advance(Duration::from_millis(10 + rows.len() as u64 / 8));
            if !rows[0].logits {
                let last = rows.last().unwrap().token;
                log.lock().unwrap().push(Did::Read(last));
                return;
            }
            let mut pass = Vec::new();
            for (row, path) in rows.iter().zip(paths) {
                let (letter, written) = answers(path);
                if row.row.parent.is_none() {
                    pass.push((letter, written));
                }
                let strange = |(l, name): &(u8, Vec<u32>)| *l == letter && path.ends_with(name);
                assert!(!foreign.iter().any(strange), "the file of another chat");
            }
            pass.sort_unstable();
            log.lock().unwrap().push(Did::Pass(pass));
        };
        let backend = Scripted {
            inner: ToyBackend::new(VOCAB, 0),
            answers: known.clone(),
            committed: HashMap::new(),
            pass: Vec::new(),
            read: Arc::clone(&read),
            watch: Some(Box::new(watch)),
        };
        let config = EngineConfig {
            model_id: "toy".into(),
            draft: Policy::FixedDepth(1),
            copy: CopyConfig {
                edits: true,
                blocks: 0,
                ..CopyConfig::up_to(8)
            },
            max_rows_per_pass: 8,
            max_active: 4,
            eos: vec![ToyCodec::EOS],
            // A prompt is one step, or two; all of them fit into one pause.
            prefill_chunk: 8192,
            serial_prompts: true,
            read_pause: Duration::from_secs(60),
            read_pause_long: Duration::from_secs(60),
            first_token_first: first,
            ..EngineConfig::default()
        };
        let rounds = stage.rounds();
        let engine = Arc::new(Engine::start_on_stage(backend, config, stage).unwrap());
        let (asked_tx, asked) = unbounded_channel();
        let (left_tx, left) = unbounded_channel();
        let told = Told {
            engine: engine.clone(),
            asked: asked_tx,
            left: left_tx,
            given: Arc::default(),
        };
        let given = told.given.clone();
        let config = Config {
            port: 0,
            max_concurrent: 4,
            copy_numbered: copy,
            ..Config::default()
        };
        let log = Arc::new(|_: &str| {});
        let server = Server::with_log(Arc::new(told), Arc::new(ToyCodec), config, log);
        let listener = server.bind().await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        tokio::spawn(server.serve(listener, async {
            let _ = stopped.await;
        }));
        Table {
            rounds,
            there: There {
                addr,
                engine,
                read,
                _stop: stop,
            },
            did,
            asked,
            left,
            given,
        }
    }

    /// Sends a request and waits until the engine has it, behind all before.
    async fn send(&mut self, messages: &Value, more: Value) -> TcpStream {
        let stream = self.there.send(messages, more).await;
        soon(self.asked.recv()).await.unwrap();
        stream
    }

    /// The same with somebody who reads the whole answer: its tokens, message and usage.
    async fn ask(&mut self, messages: &Value) -> JoinHandle<[Value; 3]> {
        let mut stream = self.send(messages, json!({"return_token_ids": true})).await;
        tokio::spawn(async move {
            let mut text = String::new();
            stream.read_to_string(&mut text).await.unwrap();
            let body = text.split_once("\r\n\r\n").unwrap().1;
            let said: Value = serde_json::from_str(body).unwrap();
            let choice = &said["choices"][0];
            [&choice["token_ids"], &choice["message"], &said["usage"]].map(Clone::clone)
        })
    }

    /// Hangs up, and waits until the engine can know.
    async fn leave(&mut self, stream: TcpStream) {
        assert!(self.left.try_recv().is_err(), "nobody has left before");
        drop(stream);
        soon(self.left.recv()).await.unwrap();
    }

    fn until(&mut self, what: &str, done: impl Fn(&Table) -> bool) {
        for _ in 0..20_000 {
            if done(self) {
                return;
            }
            self.rounds.go(Duration::from_micros(10));
        }
        panic!("never: {what}");
    }

    fn finish(&mut self) {
        self.until("all answers end", |t| {
            let stats = t.there.engine.stats();
            stats.active + stats.queued == 0
        });
    }

    /// Every request brought its own file, as it is and within JSON, and nothing else.
    fn gave(&self, copy: bool, files: &[(u8, &str)]) {
        let own = |(letter, file): &(u8, &str)| {
            let quoted = json!(file).to_string();
            let inner = quoted[1..quoted.len() - 1].to_owned();
            let texts = [inner, (*file).to_owned()];
            (*letter, texts.into_iter().filter(|_| copy).collect())
        };
        let own: Vec<(u8, Vec<String>)> = files.iter().map(own).collect();
        assert!(
            *self.given.lock().unwrap() == own,
            "files of others, or none"
        );
    }

    fn did(&self) -> Vec<Did> {
        self.did.lock().unwrap().clone()
    }
}

/// The tokens written for `letter` before its latest pass.
fn written(did: &[Did], letter: u8) -> Option<usize> {
    let of = |d: &Did| match d {
        Did::Pass(who) => who.iter().find(|w| w.0 == letter).map(|w| w.1),
        Did::Read(_) => None,
    };
    did.iter().rev().find_map(of)
}

fn passes(did: &[Did], letter: u8) -> usize {
    let has = |d: &&Did| matches!(d, Did::Pass(who) if who.iter().any(|w| w.0 == letter));
    did.iter().filter(has).count()
}

/// Whether the first token of `letter` was computed, in a pass of its own, between its prompt and
/// the next one. If not, `next` was read before any answer began.
fn begins_first(did: &[Did], letter: u8, next: u8) -> bool {
    let read = |l: u8| {
        let last = Did::Read(ToyCodec::BYTE_BASE + u32::from(l));
        did.iter().position(|d| *d == last).unwrap()
    };
    let between = &did[read(letter) + 1..read(next)];
    let of = |d: &&Did| matches!(d, Did::Pass(_));
    let between: Vec<&Did> = between.iter().filter(of).collect();
    if between.is_empty() {
        return false;
    }
    assert_eq!(between, [&Did::Pass(vec![(letter, 0)])]);
    assert!(matches!(did[read(letter) + 1], Did::Pass(_)), "at once");
    true
}

/// An answer that thinks first: its first token is a control token without a text.
fn thinks(text: &str) -> Vec<u32> {
    let mut out = vec![ToyCodec::THINK];
    out.extend(ToyCodec::text(THOUGHT));
    out.push(ToyCodec::END_THINK);
    out.extend(ToyCodec::text(text));
    out
}

fn question(text: String) -> Value {
    json!([{"role": "user", "content": text}])
}

fn is_whole(said: &[Value; 3], text: &str) {
    assert_eq!(said[0][0], ToyCodec::THINK);
    assert_eq!(said[1]["reasoning_content"], THOUGHT);
    assert_eq!(said[1]["content"], text);
    assert_eq!(said[2]["completion_tokens"], thinks(text).len() + 1);
}

fn cached(said: &[Value; 3]) -> usize {
    let cached = &said[2]["prompt_tokens_details"]["cached_tokens"];
    cached.as_u64().unwrap() as usize
}

/// Without either option, with each alone and with both.
const ALL: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// Two chats at once, one of which is left in the middle of its text, and the next turn of both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn both_options_with_one_who_leaves_and_next_turns() {
    let (lamp, lamps) = source("lamp", 80);
    let (door, doors) = source("door", 80);
    let known = Answers::from([
        (b'A', thinks(&changed(&lamp))),
        (b'B', thinks(&changed(&door))),
        (b'C', thinks(&lamp)),
        (b'D', thinks(&changed(&door))),
    ]);
    let foreign = [
        (b'A', "door"),
        (b'B', "lamp"),
        (b'C', "door"),
        (b'D', "lamp"),
    ];
    let first = question(format!("{lamps}A"));
    let second = question(format!("{doors}B"));
    // One client sends the reasoning back, the other one only the text it saw.
    let first_next = json!([first[0], {"role": "assistant", "content": changed(&lamp),
        "reasoning_content": THOUGHT}, {"role": "user", "content": "Undo that C"}]);
    let second_next = json!([second[0], {"role": "assistant", "content": &changed(&door)[..50]},
        {"role": "user", "content": "Once more D"}]);
    let mut runs = Vec::new();
    for (copy, early) in ALL {
        let mut t = Table::new(&known, copy, early, &foreign).await;
        let a = t.ask(&first).await;
        let mut leaves = t.send(&second, json!({"stream": true})).await;
        t.until("the second one writes its file", |t| {
            written(&t.did(), b'B') > Some(400)
        });
        assert!(written(&t.did(), b'A').unwrap() < known[&b'A'].len());
        // It has seen some of the text.
        let mut seen = String::new();
        while !seen.contains("\"content\":\"f\"") {
            let mut some = [0; 512];
            let n = soon(leaves.read(&mut some)).await.unwrap();
            assert!(n > 0, "{seen}");
            seen.push_str(&String::from_utf8_lossy(&some[..n]));
        }
        t.leave(leaves).await;
        let gone = passes(&t.did(), b'B');
        t.finish();
        let a = soon(a).await.unwrap();
        is_whole(&a, &changed(&lamp));
        let turn = t.there.engine.stats();
        assert_eq!((turn.cancelled, turn.completed), (1, 1));
        assert_eq!(passes(&t.did(), b'B'), gone, "nothing for who has left");
        assert_eq!(begins_first(&t.did(), b'A', b'B'), early);
        assert_eq!(turn.first_token_passes, u64::from(early));
        assert_eq!(turn.copied.text_accepted > 300, copy, "{:?}", turn.copied);

        let before = t.there.read.lock().unwrap().len();
        let c = t.ask(&first_next).await;
        let d = t.ask(&second_next).await;
        t.finish();
        let (c, d) = (soon(c).await.unwrap(), soon(d).await.unwrap());
        is_whole(&c, &lamp);
        is_whole(&d, &changed(&door));
        // One goes on behind its answer, the other one behind its question.
        assert!(cached(&c) > lamps.len() + known[&b'A'].len(), "{}", c[2]);
        assert!(cached(&d) > doors.len(), "{}", d[2]);
        let again = t.there.read.lock().unwrap().len() - before;
        assert!(again < 200, "{again} tokens read for the next turns");
        let did = t.did();
        assert_eq!(begins_first(&did, b'C', b'D'), early);
        let last = t.there.engine.stats();
        assert_eq!(last.first_token_passes, 2 * u64::from(early));
        let texts = last.copied.text_accepted - turn.copied.text_accepted;
        assert_eq!(texts > 0, copy, "{texts}");
        assert_eq!((last.failed, last.completed), (0, 3));
        t.gave(
            copy,
            &[(b'A', &lamp), (b'B', &door), (b'C', &lamp), (b'D', &door)],
        );
        let passes = b"ACD".map(|l| passes(&did, l));
        println!("copy {copy}, first {early}: {passes:?} passes, {texts} copied in the next turns");
        runs.push(([a, c, d], passes));
    }
    for (said, _) in &runs[1..] {
        assert_eq!(*said, runs[0].0, "answers, tokens and usage");
    }
    // Copying saves passes, also beside the other option.
    for (without, with) in [(0, 1), (2, 3)] {
        assert!(runs[with].1[0] < runs[without].1[0], "{with}");
    }
}

/// The first of three leaves when it has its first token, of which it sees nothing: with the
/// option the others are not read yet, and the next one is the first then.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_leaves_before_its_first_text() {
    let names = ["lamp", "door", "roof"];
    let files = names.map(|name| source(name, 40));
    let letters = *b"ABC";
    let known: Answers = (0..3)
        .map(|i| (letters[i], thinks(&changed(&files[i].0))))
        .collect();
    let mut foreign = Vec::new();
    for (i, letter) in letters.into_iter().enumerate() {
        let others = names.iter().filter(|n| **n != names[i]);
        foreign.extend(others.map(|n| (letter, *n)));
    }
    let asks: Vec<Value> = (0..3)
        .map(|i| question(format!("{}{}", files[i].1, char::from(letters[i]))))
        .collect();
    let mut runs = Vec::new();
    for (copy, early) in ALL {
        let mut t = Table::new(&known, copy, early, &foreign).await;
        let leaves = t.send(&asks[0], json!({"stream": true})).await;
        let b = t.ask(&asks[1]).await;
        let c = t.ask(&asks[2]).await;
        t.until("the first one begins", |t| {
            written(&t.did(), b'A').is_some()
        });
        assert_eq!(written(&t.did(), b'A'), Some(0));
        let others = t
            .did()
            .contains(&Did::Read(ToyCodec::BYTE_BASE + u32::from(b'B')));
        assert_eq!(others, !early, "whether the next one is read");
        t.leave(leaves).await;
        t.finish();
        let (b, c) = (soon(b).await.unwrap(), soon(c).await.unwrap());
        is_whole(&b, &changed(&files[1].0));
        is_whole(&c, &changed(&files[2].0));
        let did = t.did();
        assert_eq!(passes(&did, b'A'), 1);
        assert_eq!(begins_first(&did, b'B', b'C'), early);
        let stats = t.there.engine.stats();
        assert_eq!(stats.first_token_passes, 2 * u64::from(early));
        assert_eq!(stats.copied.text_accepted > 0, copy, "{:?}", stats.copied);
        assert_eq!((stats.cancelled, stats.failed), (1, 0));

        // The one who left asks again: only the answer is new.
        let a = t.ask(&asks[0]).await;
        t.finish();
        let a = soon(a).await.unwrap();
        is_whole(&a, &changed(&files[0].0));
        assert!(cached(&a) > files[0].1.len(), "{}", a[2]);
        let of = |i: usize| (letters[i], files[i].0.as_str());
        t.gave(copy, &[of(0), of(1), of(2), of(0)]);
        runs.push([a, b, c]);
    }
    for said in &runs[1..] {
        assert_eq!(*said, runs[0], "answers, tokens and usage");
    }
}
