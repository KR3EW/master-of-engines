//! `moe tune --long`: writing in very long conversations, where only the reading of the index grows.
//!
//! One text is read once and stays: the first length is measured on the way to the second. Every
//! answer branches off at its end. The switch is changed while the conversation is there; its
//! coarse copies stay in both cases, so nothing is read twice, and without the switch the kernels
//! are those of a server without it.

use super::*;

/// Lengths that are measured, and the measure of each.
const LENGTHS: [(u32, &str); 2] = [(250_000, rules::LONG_250), (500_000, rules::LONG_500)];
/// Longest conversation of this command.
const CONTEXT: u32 = 1 << 19;
/// What an answer adds to a length: its question, its tokens and pages that are begun.
const BEYOND: u32 = 2_048;
/// Answers after a change of length that are not measured: the copies of the pages are made.
const BEFORE: usize = 2;
const NAME: &str = "index_sieve";

/// Paragraphs of the texts of this program in another order every time around, up to `most` tokens;
/// with a file, its text first.
pub(super) fn text(
    tokenizer: &moe_tokenizer::Tekken,
    file: Option<&Path>,
    most: usize,
) -> Result<Vec<u32>, String> {
    let encode = |t: &str| tokenizer.encode(t).map_err(|e| e.to_string());
    let mut out = match file {
        Some(f) => encode(&own_text(f)?)?,
        None => Vec::new(),
    };
    if file.is_some() && out.len() < most {
        let n = out.len();
        say(&format!(
            "the file has {n} tokens; texts of this program follow"
        ));
    }
    let texts = crate::prepare::TEXTS.iter().flat_map(|t| t.split("\n\n"));
    let mut parts = Vec::new();
    for part in texts.filter(|p| !p.trim().is_empty()) {
        parts.push(encode(&format!("{part}\n\n"))?);
    }
    if parts.iter().all(Vec::is_empty) {
        return Err("no tokens".into());
    }
    let mut state = 20_261_226_u64;
    while out.len() < most {
        for i in (1..parts.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            parts.swap(i, (state >> 33) as usize % (i + 1));
        }
        parts.iter().for_each(|p| out.extend(p));
    }
    out.truncate(most);
    Ok(out)
}

fn own_text(file: &Path) -> Result<String, String> {
    std::fs::read_to_string(file).map_err(|e| format!("--long-text {}: {e}", file.display()))
}

/// Seconds, computed from the speed of 0.2.0: nobody has seen this run on a device.
fn seconds(left: &[(u32, &str)]) -> f64 {
    const LOADING: f64 = 150.0;
    let read = |n: f64| 0.275 + 0.000_58 * n + 7.6e-10 * n * n;
    let mut all = LOADING;
    for (tokens, _) in left {
        all += of_length(*tokens);
    }
    all + left.last().map_or(0.0, |(n, _)| read(f64::from(*n)))
}

/// The answers at one length and the three changes of kernels between them.
fn of_length(tokens: u32) -> f64 {
    let rate = if tokens > 300_000 { 46.0 } else { 57.0 };
    let answer = 0.6 + f64::from(WRITE_TOKENS) / rate;
    (BEFORE + 16) as f64 * answer + 3.0 * 12.0
}

/// Which lengths fit, and what to say about the others.
fn that_fit<'a>(
    left: &[(u32, &'a str)],
    room: Option<u64>,
) -> (Vec<(u32, &'a str)>, Option<String>) {
    let Some(room) = room else {
        return (left.to_vec(), None);
    };
    let fits = |l: &&(u32, &str)| u64::from(l.0 + BEYOND) <= room;
    let list: Vec<_> = left.iter().filter(fits).copied().collect();
    if list.len() == left.len() {
        return (list, None);
    }
    let (what, then) = match list.last() {
        None => {
            let least = left.first().map_or(0, |l| l.0 + BEYOND);
            (
                format!("--long needs {least}. Nothing was measured"),
                "End other programs that use much memory and start it again",
            )
        }
        Some((n, _)) => (
            format!("only {n} are measured"),
            "With more free memory the next call goes on",
        ),
    };
    let why =
        format!("the free memory is enough for a conversation of {room} tokens; {what}. {then}");
    (list, Some(why))
}

/// The settings of a server with long conversations and these switches.
fn line(cache: Option<&Path>, names: &[&'static str]) -> Result<BackendArgs, String> {
    let more = ["--grow-context", "--conversation-format", "f32"];
    let mut line = backend_args_with(1, cache, CONTEXT, &more)?;
    let mut profile = crate::profile::preset()?;
    rules::apply(&mut profile, names);
    line.tuned = Some(profile.to_string());
    Ok(line)
}

/// The switch works only with `--grow-context`, and that does not go with the original weights.
/// Said before anything is opened or loaded, with what to do.
pub(super) fn goes_with(weights: model::PromptWeights) -> Result<(), String> {
    if weights == model::PromptWeights::Original {
        return Err(
            "--long does not go with --prompt-weights original: what it measures works only with \
             --grow-context, and that needs the packed weights. Leave --prompt-weights out here; \
             nothing was loaded or measured"
                .into(),
        );
    }
    Ok(())
}

/// The conversation that stays, and what the switch is set to.
struct Long<'a> {
    m: &'a Machine,
    engine: moe_engine::Engine,
    /// What is on in every measurement.
    beside: Vec<&'static str>,
    on: bool,
    text: &'a [u32],
    questions: Vec<Vec<u32>>,
    stop: &'a AtomicBool,
}

impl<'a> Long<'a> {
    fn new(
        m: &'a Machine,
        p: &'a Prompts,
        beside: &[&'static str],
        stop: &'a AtomicBool,
    ) -> Result<Long<'a>, String> {
        let mut config = m.config.clone();
        config.copy.blocks = 0;
        share_passes(&mut config, &Sharing::of(beside), 1)?;
        config.max_active = 1;
        config.max_held = moe_engine::HOLD_ALL;
        // Nothing happens between two answers but what is asked for here.
        let never = Duration::from_secs(1 << 30);
        config.settle_after = never;
        config.prove_after = never;
        config.spare_after = never;
        let engine = moe_engine::Engine::start(m.shared.clone(), config)
            .map_err(|e| format!("cannot start the engine: {e}"))?;
        let prose = p.round.iter();
        let prose = prose.filter(|r| [rules::PROSE_EN, rules::PROSE_DE].contains(&r.0));
        // The same texts once more from their middle, so that four answers differ.
        let questions = prose
            .flat_map(|(_, t, _)| [t.clone(), [&t[t.len() / 2..], &t[..t.len() / 2]].concat()])
            .collect();
        Ok(Long {
            m,
            engine,
            beside: beside.to_vec(),
            on: true,
            text: &p.long,
            questions,
            stop,
        })
    }

    /// Other kernels under the same conversation. All of them ran alone twice when the backend
    /// was opened: the switch adds some and takes none away.
    fn switch(&mut self, on: bool) -> Result<(), String> {
        if self.on == on {
            return Ok(());
        }
        let mut names = self.beside.clone();
        names.extend(on.then_some(NAME));
        let args = with(&self.m.line, &self.m.args, &names)?;
        let options = model::vulkan_options(&args, args.max_context)?;
        let kernels = options.kernels.ok_or("no kernels are named")?;
        let mut vk = self.m.shared.lock();
        vk.set_kernel_tuning(kernels).map_err(|e| e.to_string())?;
        let proof = Reproof::new(&args)?.beside_others();
        proof.run(&mut vk, Changed::Writing, false, 0)?;
        self.on = on;
        Ok(())
    }

    /// Goes on reading up to this length.
    fn read(&self, tokens: u32) -> Result<(), End> {
        let prompt = self.text[..tokens as usize].to_vec();
        answer(&self.engine, prompt, 1, Draw::Usual, self.stop).map(drop)
    }

    fn write(&self, tokens: u32, question: usize) -> Result<Answer, End> {
        let q = &self.questions[question % self.questions.len()];
        let prompt = [&self.text[..tokens as usize], q].concat();
        let a = answer(&self.engine, prompt, WRITE_TOKENS, Draw::Usual, self.stop)?;
        if a.summary.cached_tokens + 256 < tokens {
            return Err(End::Broken(
                "the long conversation was read again; the memory is not enough".into(),
            ));
        }
        Ok(a)
    }

    fn reading(&mut self, on: bool, (tokens, measure): (u32, &str)) -> Result<Reading, End> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(End::Asked);
        }
        self.switch(on)?;
        let (mut out, mut words, mut seconds) = (Reading::default(), 0.0, 0.0);
        for i in 0..self.questions.len() {
            let a = self.write(tokens, i)?;
            words += a.tokens.len() as f64;
            seconds += a.summary.generation_time.as_secs_f64();
            let name = format!("{measure}-{i}");
            out.answers.insert(name, digest(&a.tokens));
        }
        if seconds > 0.0 {
            out.put(measure, words / seconds);
        }
        Ok(out)
    }

    /// Without, with, with, without, at one length.
    fn block(&mut self, length: (u32, &str)) -> Result<Block, End> {
        self.switch(true)?;
        self.read(length.0)?;
        for i in 0..BEFORE {
            self.write(length.0, i)?;
        }
        Ok(Block {
            before: self.reading(false, length)?,
            first: self.reading(true, length)?,
            second: self.reading(true, length)?,
            after: self.reading(false, length)?,
            likeness: None,
            upon: Vec::new(),
        })
    }
}

/// All lengths as one measurement, for the rules.
fn as_one(blocks: &BTreeMap<u32, Block>) -> Option<Block> {
    let mut list = blocks.values();
    let mut all = list.next()?.clone();
    for b in list {
        for (to, from) in [
            (&mut all.before, &b.before),
            (&mut all.first, &b.first),
            (&mut all.second, &b.second),
            (&mut all.after, &b.after),
        ] {
            to.values.extend(from.values.clone());
            to.answers.extend(from.answers.clone());
        }
    }
    Some(all)
}

/// What the lengths measured so far say, and their gains.
pub(super) fn verdict(work: &Work) -> Option<(Verdict, serde_json::Value)> {
    let all = as_one(&work.long)?;
    let switch = rules::find(NAME)?;
    let verdict = rules::judge(switch, &all, &[&all], false);
    Some((verdict, rules::table(&all)))
}

/// Puts the verdict into what is there for one user: everything else stays as it was found.
pub(super) fn enter(work: &Work, found: &mut Found) {
    found.switches.retain(|n| n != NAME);
    let Some((verdict, gains)) = verdict(work) else {
        return;
    };
    if matches!(verdict, Verdict::Faster(_)) {
        found.switches.push(NAME.into());
    }
    let entry = json!({"verdict": verdict.text(), "gains": gains});
    found.measured.insert(NAME.into(), entry);
    let names: Vec<&str> = found.switches.iter().map(String::as_str).collect();
    found.settings = tuned::settings(&names);
}

/// What earlier calls found for one user and a server of long conversations has on as well.
fn found_before(dir: &Path, key: &Key) -> Vec<&'static str> {
    let found = Tuned::find(dir, key).ok();
    let found = found.and_then(|t| t.users.get(&1).map(|f| f.switches.clone()));
    let names = found.unwrap_or_default();
    let list = names.iter().filter_map(|n| rules::find(n));
    list.filter(|s| !s.rounds && s.part != Part::Long)
        .map(|s| s.name)
        .collect()
}

type State<'a> = (&'a Path, &'a Key, &'a mut Progress);

/// Measures what is left and fits. Each length is written down when it is done as a whole.
fn measure(
    long: &mut Long,
    left: &[(u32, &str)],
    deadline: Instant,
    (dir, key, progress): State,
) -> Result<(), End> {
    let mut read = 0;
    for length in left {
        let more = [(length.0 - read, length.1)];
        // Loading is behind, and what is read already as well.
        let needs = Duration::from_secs_f64(seconds(&more) - 150.0);
        if Instant::now() + needs > deadline {
            say(&format!(
                "no time left for {} tokens; the next call goes on, or --minutes gives this one more",
                length.0
            ));
            break;
        }
        let from = Instant::now();
        say(&format!(
            "reading up to {} tokens, then writing there",
            length.0
        ));
        progress.users.entry(1).or_default().trying = Some(vec![NAME.into()]);
        progress.save(dir, key)?;
        let block = long.block(*length);
        let block = block.and_then(|b| same_power(key, &tuned::power_now()).map(|()| b));
        let work = progress.users.entry(1).or_default();
        if !matches!(block, Err(End::Broken(_))) {
            work.trying = None;
        }
        let block = match block {
            Ok(b) => b,
            Err(e) => {
                progress.save(dir, key)?;
                return Err(e);
            }
        };
        let one = BTreeMap::from([(length.0, block.clone())]);
        work.long.insert(length.0, block);
        progress.save(dir, key)?;
        read = length.0;
        let alone = Work {
            long: one,
            ..Work::default()
        };
        if let Some((v, _)) = verdict(&alone) {
            let s = from.elapsed().as_secs();
            say(&format!("{} tokens: {} ({s} s)", length.0, v.text()));
        }
    }
    Ok(())
}

pub(super) fn run(args: &Args) -> Result<String, String> {
    goes_with(args.prompt_weights)?;
    let begun = Instant::now();
    let minutes = args.minutes.unwrap_or(45);
    let deadline = begun + Duration::from_secs(u64::from(minutes) * 60);
    if let Some(file) = &args.long_text {
        own_text(file)?;
    }
    let dir = model::own_cache_dir()?;
    let key = Key::here()?;
    let mut progress = Progress::open(&dir, &key);
    let asked = Progress::was_asked(&dir, &key);
    let work = progress.users.entry(1).or_default();
    if let Some(what) = work.after_a_crash(asked) {
        say(&what);
    }
    if args.fresh {
        work.long.clear();
        work.left_out.remove(NAME);
    }
    if let Some(why) = work.left_out.get(NAME).cloned() {
        progress.save(&dir, &key)?;
        say(&format!("not measured: {why}"));
        return Ok(String::new());
    }
    let left: Vec<(u32, &str)> = LENGTHS
        .into_iter()
        .filter(|(n, _)| !work.long.contains_key(n))
        .collect();
    progress.save(&dir, &key)?;
    let write_down = |progress: &Progress| -> Result<String, String> {
        let mut t = Tuned::find(&dir, &key).unwrap_or_else(|_| Tuned::new(key.clone()));
        t.checks = progress.checks.clone();
        if let Some(work) = progress.users.get(&1) {
            enter(work, t.users.entry(1).or_default());
        }
        say(&format!("written: {}", t.save(&dir)?.display()));
        say(&format!(
            "it matters only with: moe serve --device-profile {} --grow-context \
             --conversation-format f32 --tuned",
            crate::profile::NAME
        ));
        Ok(t.text_to_share())
    };
    if left.is_empty() {
        say("both lengths are measured already; --fresh measures them again");
        return write_down(&progress);
    }
    let needed = (seconds(&left) / 60.0).ceil();
    let lengths: Vec<String> = left.iter().map(|l| l.0.to_string()).collect();
    say(&format!(
        "computed, not measured: about {needed} minutes for {} tokens, most of it reading. Ctrl-C \
         stops at any time: a length that is not done as a whole counts for nothing",
        lengths.join(" and ")
    ));
    if progress.checks.is_empty() {
        progress.checks = check_device(args.kernel_cache.clone())?;
        progress.save(&dir, &key)?;
    }
    if progress.checks.get(tuned::MATRIX).map(String::as_str) != Some(tuned::PASSED) {
        return Err(
            "the matrix instruction of this driver does not work as the device profile \
                    needs it; nothing was measured"
                .into(),
        );
    }
    let beside = found_before(&dir, &key);
    if !beside.is_empty() {
        say(&format!("on in every measurement: {}", beside.join(", ")));
    }
    let mut names = beside.clone();
    names.push(NAME);
    let line = line(args.kernel_cache.as_deref(), &names)?;
    say("loading the model; this takes minutes");
    let Some((machine, prompts)) = load(args, &line)? else {
        return again();
    };
    let room = machine.shared.lock().conversation_room(1, CONTEXT);
    let (left, why) = that_fit(&left, room.map(|r| r.tokens_each));
    if let Some(why) = why {
        say(&why);
    }
    if left.is_empty() {
        return Ok(String::new());
    }
    let stop = Arc::new(AtomicBool::new(false));
    listen(stop.clone(), Progress::asked(&dir, &key))?;
    let mut long = Long::new(&machine, &prompts, &beside, &stop)?;
    let done = measure(&mut long, &left, deadline, (&dir, &key, &mut progress));
    let ended = machine.finish(long.engine);
    Progress::was_asked(&dir, &key);
    match done {
        Ok(()) => {
            ended?;
            write_down(&progress)
        }
        Err(End::Asked) => {
            say("stopped; the same command goes on from here. The file for --tuned is as before");
            Ok(String::new())
        }
        Err(End::Changed(e)) => Err(format!(
            "stopped: {e}. That length does not count, and the file for --tuned is as before"
        )),
        Err(End::Broken(e)) => Err(format!(
            "stopped: {e}. The file for --tuned is as before; --fresh tries it again"
        )),
    }
}

/// For `moe rehearse --tune`, on a driver that computes nothing: both lengths, shorter, with the
/// kernels of each side, a stop in the middle, no time, and the file.
pub(super) fn rehearse(
    model: &Path,
    ready: impl Fn(&mut BackendArgs) -> Result<(), String>,
) -> Result<serde_json::Value, String> {
    let text = |e: End| match e {
        End::Asked => "stopped".to_owned(),
        End::Changed(e) | End::Broken(e) => e,
    };
    let lengths = [(70_000, rules::LONG_250), (90_000, rules::LONG_500)];
    let line = line(None, &[NAME])?;
    let mut base = line.clone();
    ready(&mut base)?;
    base.hold = None;
    let loaded = model::load(model, None, &base)?;
    let config = config(&loaded, &base)?;
    let mut prompts = Prompts::new(&loaded.tokenizer, 1)?;
    prompts.long = self::text(&loaded.tokenizer, None, 90_000)?;
    let model::AnyBackend::Vulkan(vk) = loaded.backend else {
        return Err("no Vulkan backend".into());
    };
    let m = machine(*vk, &line, base, config, CONTEXT as usize);
    let stop = AtomicBool::new(false);
    let mut long = Long::new(&m, &prompts, &[], &stop)?;
    let scratch = crate::kernels::Scratch::new("moe-tune-long");
    let (dir, key) = (scratch.0.clone(), Key::here()?);
    let mut progress = Progress::default();
    // No time: nothing begins.
    let now = Instant::now();
    let state = (&*dir, &key, &mut progress);
    measure(&mut long, &lengths, now, state).map_err(text)?;
    if !progress.users.is_empty() {
        return Err("something was measured without time".into());
    }
    let later = now + Duration::from_secs(36_000);
    let state = (&*dir, &key, &mut progress);
    measure(&mut long, &lengths[..1], later, state).map_err(text)?;
    // A stop leaves the first length as it is, and nothing of the second.
    stop.store(true, Ordering::Relaxed);
    let state = (&*dir, &key, &mut progress);
    if !matches!(
        measure(&mut long, &lengths[1..], later, state),
        Err(End::Asked)
    ) {
        return Err("a signal did not stop it".into());
    }
    stop.store(false, Ordering::Relaxed);
    let work = progress.users.get(&1).ok_or("nothing was written")?;
    if work.long.len() != 1 || work.trying.is_some() || Progress::open(&dir, &key) != progress {
        return Err("a stop left half a result".into());
    }
    let state = (&*dir, &key, &mut progress);
    measure(&mut long, &lengths[1..], later, state).map_err(text)?;
    // Each side runs its own kernels: those of the sieve with it, none of them without.
    let mut kernels = Vec::new();
    for (round, on) in [
        (model::REPROOF_ROUND + 3, false),
        (model::REPROOF_ROUND + 4, true),
    ] {
        long.switch(on)?;
        m.shared.lock().note_walk_round(round);
        long.write(90_000, 0).map_err(text)?;
        kernels.push(m.shared.lock().modules_of_round(round));
    }
    let more = kernels[1].difference(&kernels[0]).count();
    let less = kernels[0].difference(&kernels[1]).count();
    if more < 5 || kernels[0].is_empty() {
        return Err(format!(
            "the switch changes nothing: {more} kernels more, {less} less"
        ));
    }
    let blocks = &progress.users.get(&1).ok_or("nothing was written")?.long;
    let whole = |b: &Block| {
        let all = [&b.before, &b.first, &b.second, &b.after];
        all.iter()
            .all(|r| r.answers.len() == 4 && r.values.len() == 1)
            && all.iter().all(|r| r.answers == b.before.answers)
    };
    if blocks.len() != 2 || !blocks.values().all(whole) {
        return Err("a length was not measured as a whole".into());
    }
    let mut found = Found::default();
    let work = progress.users.get(&1).ok_or("nothing was written")?;
    enter(work, &mut found);
    if !found.measured.contains_key(NAME) {
        return Err("the verdict is missing".into());
    }
    m.finish(long.engine)?;
    Ok(json!({"lengths": blocks.keys().collect::<Vec<_>>(), "more_kernels": more, "less": less}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(measure: &str, without: f64, with: f64, words: &str) -> Block {
        let reading = |v: f64, w: &str| Reading {
            rows: BTreeMap::new(),
            whole: None,
            values: [(measure.to_owned(), v)].into(),
            answers: [(format!("{measure}-0"), w.to_owned())].into(),
        };
        Block {
            before: reading(without, "a"),
            first: reading(with, words),
            second: reading(with + 0.1, words),
            after: reading(without + 0.1, "a"),
            likeness: None,
            upon: Vec::new(),
        }
    }

    fn work(list: &[(f64, f64, &str)]) -> Work {
        let blocks = LENGTHS.iter().zip(list);
        let long = blocks.map(|((n, m), (a, b, w))| (*n, block(m, *a, *b, w)));
        Work {
            long: long.collect(),
            ..Work::default()
        }
    }

    #[test]
    fn it_wins_by_the_rules_of_every_switch() {
        let of = |list: &[(f64, f64, &str)]| verdict(&work(list)).unwrap().0;
        assert!(matches!(
            of(&[(57.0, 60.0, "a"), (46.0, 54.0, "a")]),
            Verdict::Faster(_)
        ));
        assert!(matches!(of(&[(57.0, 60.0, "a")]), Verdict::Faster(_)));
        // Under one percent, slower at one length, and other words.
        assert_eq!(of(&[(57.0, 57.3, "a")]), Verdict::NotFaster);
        assert!(matches!(
            of(&[(57.0, 50.0, "a"), (46.0, 54.0, "a")]),
            Verdict::SlowerElsewhere(_)
        ));
        let other = [(57.0, 60.0, "a"), (46.0, 54.0, "b")];
        assert_eq!(of(&other), Verdict::OtherTokens);
        assert!(verdict(&Work::default()).is_none());
    }

    #[test]
    fn what_was_found_before_stays() {
        let mut found = Found {
            switches: vec!["join".into()],
            together: json!({"write": 1}),
            ..Found::default()
        };
        let old = found.clone();
        enter(&work(&[(57.0, 60.0, "a")]), &mut found);
        assert_eq!(found.switches, ["join", NAME]);
        assert_eq!(found.together, old.together);
        assert!(found.settings.contains_key("write.fast.index_sieve"));
        // Measured again, and no longer faster.
        enter(&work(&[(57.0, 57.0, "a")]), &mut found);
        assert_eq!(found.switches, old.switches);
        assert!(found.measured.contains_key(NAME));
    }

    #[test]
    fn memory_that_is_not_enough_is_said() {
        let (list, why) = that_fit(&LENGTHS, Some(524_288));
        assert!(list.len() == 2 && why.is_none());
        let (list, why) = that_fit(&LENGTHS, Some(400_000));
        assert_eq!(list, LENGTHS[..1]);
        assert!(why.unwrap().contains("only 250000 are measured"));
        let (list, why) = that_fit(&LENGTHS, Some(90_000));
        assert!(list.is_empty());
        assert!(why.unwrap().contains("Nothing was measured"));
    }

    #[test]
    fn the_time_that_is_said_is_about_a_quarter_of_an_hour() {
        let minutes = seconds(&LENGTHS) / 60.0;
        assert!((13.0..18.0).contains(&minutes), "{minutes}");
        assert!(LENGTHS[1].0 + BEYOND < CONTEXT);
    }
}
