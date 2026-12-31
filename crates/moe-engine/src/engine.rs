//! The handle of an engine: starts the worker thread and feeds its queue.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use moe_core::{Backend, PictureDigest, PictureIds, PictureShape, TokenId};
use moe_sample::SamplerParams;

use crate::stats::EngineStats;
use crate::types::{EngineConfig, Event, Request};
use crate::worker::{self, Command, Sink};

/// A request the engine refuses before it starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// The request is not valid (empty prompt, token outside the vocabulary, sampler settings,
    /// prompt longer than the context).
    Invalid(String),
    /// The queue is full.
    Busy(String),
    /// The worker is gone.
    Stopped,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SubmitError::Invalid(m) => write!(f, "invalid request: {m}"),
            SubmitError::Busy(m) => write!(f, "engine busy: {m}"),
            SubmitError::Stopped => write!(f, "the engine has stopped"),
        }
    }
}

impl std::error::Error for SubmitError {}

/// A running generation. Dropping it cancels the generation.
#[derive(Debug)]
pub struct Generation {
    rx: mpsc::Receiver<Event>,
    cancel: Arc<AtomicBool>,
}

impl Generation {
    /// The next event; `None` after [`Event::End`] or if the engine stopped.
    pub fn recv(&self) -> Option<Event> {
        self.rx.recv().ok()
    }

    /// The next event if it is there already.
    #[doc(hidden)]
    pub fn try_recv(&self) -> Result<Event, mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    /// Asks the engine to stop this generation. It still ends with [`Event::End`].
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Reads to the end: the generated tokens and the final summary. `None` if the engine
    /// stopped before the end.
    pub fn collect(self) -> Option<(Vec<u32>, crate::types::Summary)> {
        let mut tokens = Vec::new();
        while let Some(event) = self.recv() {
            match event {
                Event::Prompt { .. } => {}
                Event::Token { id, .. } => tokens.push(id),
                Event::End(summary) => return Some((tokens, summary)),
            }
        }
        None
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

struct ChannelSink {
    tx: mpsc::Sender<Event>,
    cancel: Arc<AtomicBool>,
}

impl Sink for ChannelSink {
    fn send(&mut self, event: Event) -> bool {
        self.tx.send(event).is_ok()
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// An engine: one worker thread that owns the backend, behind a queue.
pub struct Engine {
    config: EngineConfig,
    prefill_chunk: usize,
    vocab: usize,
    recommended: Option<(SamplerParams, String)>,
    /// How pictures are cut into tokens; `None`: the backend takes none.
    picture_shape: Option<PictureShape>,
    picture_ids: Mutex<PictureIds>,
    tx: mpsc::Sender<Command>,
    queued: Arc<AtomicUsize>,
    stats: Arc<Mutex<EngineStats>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// Starts the worker thread with `backend`.
    ///
    /// # Errors
    /// If the thread cannot be started.
    pub fn start<B>(backend: B, config: EngineConfig) -> std::io::Result<Engine>
    where
        B: Backend + Send + 'static,
    {
        Self::start_with_clock(backend, config, moe_draft::MonotonicClock::shared())
    }

    /// [`Engine::start`] with the clock the worker times its writing passes and draft steps
    /// with, which is what the draft gate learns the costs of the backend from. A test with a
    /// backend of given costs passes the clock that backend advances
    /// ([`crate::toy::ToyBackend::with_given_cost`]); the tokens never depend on the clock.
    ///
    /// # Errors
    /// If the thread cannot be started.
    pub fn start_with_clock<B>(
        backend: B,
        config: EngineConfig,
        clock: moe_draft::SharedClock,
    ) -> std::io::Result<Engine>
    where
        B: Backend + Send + 'static,
    {
        Self::start_on(backend, config, clock, None)
    }

    /// For tests: an engine whose clock and disk the test holds ([`crate::stage`]).
    ///
    /// # Errors
    /// If the thread cannot be started.
    #[doc(hidden)]
    pub fn start_on_stage<B>(
        backend: B,
        config: EngineConfig,
        stage: Arc<crate::stage::Stage>,
    ) -> std::io::Result<Engine>
    where
        B: Backend + Send + 'static,
    {
        Self::start_on(backend, config, stage.clone(), Some(stage))
    }

    fn start_on<B>(
        mut backend: B,
        config: EngineConfig,
        clock: moe_draft::SharedClock,
        stage: Option<Arc<crate::stage::Stage>>,
    ) -> std::io::Result<Engine>
    where
        B: Backend + Send + 'static,
    {
        if config.separate_keys && config.pictures {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "separate_keys does not go with pictures: their vectors are shared",
            ));
        }
        let vocab = backend.desc().vocab;
        let picture_shape = match backend.pictures() {
            Some(encoder) if config.pictures => {
                let shape = encoder.shape();
                let side = config.picture_side.unwrap_or(shape.max_side);
                Some(PictureShape {
                    max_side: side.clamp(shape.patch * shape.merge, shape.max_side),
                    ..shape
                })
            }
            _ => None,
        };
        let prefill_chunk = worker::effective_prefill_chunk(&config, &backend);
        let recommended = match &config.recommended_sampling {
            Some(params) => Some((params.clone(), "engine configuration".to_owned())),
            None => {
                let family = backend.desc().family();
                family.recommended_sampling().map(|vendor| {
                    (
                        SamplerParams {
                            temperature: vendor.temperature,
                            top_k: vendor.top_k,
                            top_p: vendor.top_p,
                            min_p: vendor.min_p,
                            logit_bias: Vec::new(),
                        },
                        family.sampling_source().to_owned(),
                    )
                })
            }
        };
        let (tx, rx) = mpsc::channel();
        let queued = Arc::new(AtomicUsize::new(0));
        let stats = Arc::new(Mutex::new(EngineStats {
            ready_up_to_tokens: backend.proven_len(),
            ..EngineStats::default()
        }));
        let thread = {
            let config = config.clone();
            let queued = Arc::clone(&queued);
            let stats = Arc::clone(&stats);
            std::thread::Builder::new()
                .name("moe-engine".to_owned())
                .spawn(move || {
                    crate::stage::enter(stage);
                    worker::run(backend, config, rx, stats, queued, clock);
                })?
        };
        Ok(Engine {
            config,
            prefill_chunk,
            vocab,
            recommended,
            picture_shape,
            picture_ids: Mutex::default(),
            tx,
            queued,
            stats,
            thread: Mutex::new(Some(thread)),
        })
    }

    /// The settings the engine was started with.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Rows per prefill chunk the engine reads prompts in: [`EngineConfig::prefill_chunk`] if
    /// set, else the backend's preference ([`moe_core::Backend::prefill_chunk`]).
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Name of the backend ([`EngineConfig::backend_name`]).
    pub fn backend_name(&self) -> &str {
        &self.config.backend_name
    }

    /// Vocabulary size of the model.
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// How pictures are cut into tokens; `None`: the backend takes none.
    pub fn picture_shape(&self) -> Option<PictureShape> {
        self.picture_shape
    }

    /// The number of the first place of a picture, by the digest of its preprocessed pixels:
    /// the same for the same picture, never the same for two. `None` if the backend takes no
    /// pictures or the numbers are used up.
    pub fn picture_numbers(&self, digest: PictureDigest, places: u32) -> Option<TokenId> {
        self.picture_shape?;
        let mut ids = self.picture_ids.lock().unwrap_or_else(|e| e.into_inner());
        ids.of(digest, places).map(|numbers| numbers.start)
    }

    /// The sampler settings recommended for the model: those of the configuration, or the
    /// vendor's from the model description. Requests that leave a field out should use these.
    pub fn recommended_sampling(&self) -> Option<&SamplerParams> {
        self.recommended.as_ref().map(|(params, _)| params)
    }

    /// Where [`Engine::recommended_sampling`] comes from, in words.
    pub fn recommended_sampling_source(&self) -> Option<&str> {
        self.recommended.as_ref().map(|(_, source)| source.as_str())
    }

    /// A snapshot of the counters.
    pub fn stats(&self) -> EngineStats {
        let mut stats = match self.stats.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        stats.queued = self.queued.load(Ordering::Relaxed) as u64;
        stats
    }

    /// Queues a generation and returns the handle to read its events from.
    ///
    /// # Errors
    /// See [`SubmitError`].
    pub fn generate(&self, request: Request) -> Result<Generation, SubmitError> {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let sink = ChannelSink {
            tx,
            cancel: Arc::clone(&cancel),
        };
        self.submit(request, Box::new(sink))?;
        Ok(Generation { rx, cancel })
    }

    pub(crate) fn submit(
        &self,
        mut request: Request,
        sink: Box<dyn Sink>,
    ) -> Result<(), SubmitError> {
        if request.prompt.is_empty() {
            return Err(SubmitError::Invalid("the prompt is empty".to_owned()));
        }
        if !request.pictures.is_empty() && self.picture_shape.is_none() {
            return Err(SubmitError::Invalid(
                "this engine takes no pictures".to_owned(),
            ));
        }
        let known = |t: TokenId| {
            (t as usize) < self.vocab || request.pictures.iter().any(|p| p.numbers().contains(&t))
        };
        if let Some(&token) = request.prompt.iter().find(|&&t| !known(t)) {
            return Err(SubmitError::Invalid(format!(
                "token {token} is outside the vocabulary of {}",
                self.vocab
            )));
        }
        for sequence in &request.stop_sequences {
            if let Some(&token) = sequence.iter().find(|&&t| t as usize >= self.vocab) {
                return Err(SubmitError::Invalid(format!(
                    "stop token {token} is outside the vocabulary of {}",
                    self.vocab
                )));
            }
        }
        request
            .sampler
            .validate()
            .map_err(|e| SubmitError::Invalid(e.to_string()))?;
        if request.mask.is_some() && self.config.eos.is_empty() {
            return Err(SubmitError::Invalid(
                "a masked output needs an end token, the engine knows none".to_owned(),
            ));
        }
        let context = self.config.context_length as usize;
        if request.prompt.len() >= context {
            return Err(SubmitError::Invalid(format!(
                "the prompt has {} tokens, the context holds {context}",
                request.prompt.len()
            )));
        }
        let free = u32::try_from(context - request.prompt.len()).unwrap_or(u32::MAX);
        request.max_tokens = request.max_tokens.min(free);
        if self.queued.load(Ordering::Relaxed) >= self.config.max_queue {
            return Err(SubmitError::Busy(format!(
                "{} requests are waiting",
                self.config.max_queue
            )));
        }
        self.queued.fetch_add(1, Ordering::Relaxed);
        if self
            .tx
            .send(Command::Generate(
                Box::new(request),
                sink,
                crate::stage::Instant::now(),
            ))
            .is_err()
        {
            self.queued.fetch_sub(1, Ordering::Relaxed);
            return Err(SubmitError::Stopped);
        }
        Ok(())
    }

    /// The engine will be shut down soon. From now on conversations that are not on disk are
    /// written, also while the last answers are, and after [`Engine::shutdown`] until `until`:
    /// first those that save most reading and will be whole in time. Only with
    /// [`crate::shelf::Keep::Restarts`]. A second call moves the end.
    pub fn save_until(&self, until: std::time::Instant) {
        let _ = self.tx.send(Command::SaveUntil(until.into()));
    }

    /// The first half of [`Engine::shutdown`]: does not wait for the thread.
    #[doc(hidden)]
    pub fn ask_to_stop(&self) {
        let _ = self.tx.send(Command::Shutdown);
    }

    /// Stops the worker: running generations end with an error, the thread is joined.
    pub fn shutdown(&self) {
        let _ = self.tx.send(Command::Shutdown);
        let handle = match self.thread.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}
