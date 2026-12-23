//! Reading the weights in the order of the files before they are used.
//!
//! Tensors are used through the mapping of their file. While the file is not in the page cache,
//! every first use of a page waits for the disk, and many threads that touch pages all over a
//! layer make a hard disk seek instead of read. [`read_ahead`] puts readers in front: they read
//! the ranges that will be needed in pieces of [`PIECE`] bytes, in the order of first use, and
//! whoever uses a tensor waits until its pieces are there ([`Gate::wait`]).
//!
//! Nothing but time depends on it. The bytes that are used are still those of the mapping; what
//! the readers read is dropped, and if they fail, the mapping reads as before. Pieces that are
//! in the page cache already are not read again. The readers stay at most [`WINDOW`] bytes
//! ahead, so a machine with little free memory does not lose pieces before their use; beyond
//! the page cache, which gives way, each of the [`READERS`] takes one piece of memory.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use crate::safetensors::SafetensorsFile;

/// Bytes of one read.
pub const PIECE: usize = 16 << 20;
/// Bytes the readers are ahead of the use at most, unless the caller allows more
/// ([`read_ahead_within`]).
pub const WINDOW: usize = 512 << 20;
/// Readers to use. An array of disks serves several large reads better than one.
pub const READERS: usize = 8;

/// Sees every piece of the files once: after it was read, before anybody uses it.
///
/// With an inspector the pieces lie on a fixed grid: piece `i` of a file is its bytes from
/// `i * PIECE`, the last one ends with the file.
pub trait Inspect: Sync {
    /// The bytes of piece `index` of file `file`, as the mapping has them. `false`: they must
    /// not be used. Called by several readers at the same time, for different pieces.
    fn piece(&self, file: usize, index: usize, bytes: &[u8]) -> bool;
}

/// Where a range of tensor bytes lies: file and range in it.
type Place = (usize, Range<usize>);

struct Piece {
    file: usize,
    range: Range<usize>,
}

#[derive(Default)]
struct State {
    ready: Vec<bool>,
    /// Pieces wanted so far, counted in the order of first use.
    wanted: usize,
    /// Nobody uses tensors any more, or a reader gave up: no waiting on either side.
    over: bool,
    /// The inspector rejected a piece.
    refused: bool,
    read_bytes: u64,
}

/// Holds back the use of tensors until they are read.
pub struct Gate<'f> {
    files: &'f [SafetensorsFile],
    /// In the order of the files.
    pieces: Vec<Piece>,
    /// Indices of `pieces` in the order of first use, and the inverse.
    order: Vec<usize>,
    rank: Vec<usize>,
    next: AtomicUsize,
    state: Mutex<State>,
    changed: Condvar,
    /// Pieces the readers are ahead of the use at most.
    window: usize,
    inspect: Option<&'f dyn Inspect>,
}

impl<'f> Gate<'f> {
    fn new(
        files: &'f [SafetensorsFile],
        spans: &[&[u8]],
        window: usize,
        inspect: Option<&'f dyn Inspect>,
    ) -> Self {
        let places: Vec<Place> = spans.iter().filter_map(|s| place(files, s)).collect();
        let mut sorted = places.clone();
        sorted.sort_by_key(|(file, r)| (*file, r.start));
        // Neighbours become one range, also over a small gap (padding, a small tensor).
        let mut runs: Vec<Place> = Vec::new();
        for (file, r) in sorted {
            match runs.last_mut() {
                Some((f, last)) if *f == file && r.start <= last.end + (1 << 20) => {
                    last.end = last.end.max(r.end);
                }
                _ => runs.push((file, r)),
            }
        }
        if inspect.is_some() {
            // Whole pieces of the grid; two runs may share one.
            let mut whole: Vec<Place> = Vec::new();
            for (file, r) in runs {
                let end = r.end.next_multiple_of(PIECE);
                let end = end.min(files[file].file_bytes().len());
                let start = r.start / PIECE * PIECE;
                match whole.last_mut() {
                    Some((f, last)) if *f == file && start <= last.end => {
                        last.end = last.end.max(end);
                    }
                    _ => whole.push((file, start..end)),
                }
            }
            runs = whole;
        }
        let pieces: Vec<Piece> = runs
            .into_iter()
            .flat_map(|(file, r)| {
                r.clone().step_by(PIECE).map(move |at| Piece {
                    file,
                    range: at..(at + PIECE).min(r.end),
                })
            })
            .collect();
        let mut order = Vec::with_capacity(pieces.len());
        let mut rank = vec![usize::MAX; pieces.len()];
        for p in &places {
            for i in covering(&pieces, p) {
                if rank[i] == usize::MAX {
                    rank[i] = order.len();
                    order.push(i);
                }
            }
        }
        Gate {
            files,
            state: Mutex::new(State {
                ready: vec![false; pieces.len()],
                ..State::default()
            }),
            pieces,
            order,
            rank,
            next: AtomicUsize::new(0),
            changed: Condvar::new(),
            window: (window / PIECE).max(1),
            inspect,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns once the bytes of `spans` are read. Spans that were not announced are not
    /// waited for.
    pub fn wait<'s>(&self, spans: impl IntoIterator<Item = &'s [u8]>) {
        let mut need: Vec<usize> = Vec::new();
        for span in spans {
            if let Some(p) = place(self.files, span) {
                need.extend(covering(&self.pieces, &p));
            }
        }
        let Some(last) = need.iter().map(|&i| self.rank[i]).max() else {
            return;
        };
        let mut state = self.lock();
        if last >= state.wanted {
            state.wanted = last + 1;
            self.changed.notify_all();
        }
        while !state.over && need.iter().any(|&i| !state.ready[i]) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Whether the inspector rejected a piece, or did not see all because a read failed: what
    /// was waited for since then may be damaged.
    pub fn refused(&self) -> bool {
        self.lock().refused
    }

    /// Bytes read from the files so far (without those that were in memory).
    pub fn read_bytes(&self) -> u64 {
        self.lock().read_bytes
    }

    /// One reader: takes piece after piece until all are read or nobody waits any more.
    fn read(&self) {
        let _over = Over(self, false);
        let mut buf = Vec::new();
        loop {
            let rank = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(&i) = self.order.get(rank) else {
                break;
            };
            {
                let mut state = self.lock();
                while !state.over && rank >= state.wanted + self.window {
                    state = self
                        .changed
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                if state.over {
                    break;
                }
            }
            let piece = &self.pieces[i];
            let read = match self.files[piece.file].fetch(piece.range.clone(), &mut buf) {
                Ok(read) => read,
                // The mapping reads on its own, and reports what is wrong with the file.
                Err(_) => {
                    let mut state = self.lock();
                    state.over = true;
                    // Nobody has seen the rest.
                    state.refused |= self.inspect.is_some();
                    drop(state);
                    self.changed.notify_all();
                    break;
                }
            };
            let fine = self.inspect.is_none_or(|inspect| {
                let bytes = &self.files[piece.file].file_bytes()[piece.range.clone()];
                inspect.piece(piece.file, piece.range.start / PIECE, bytes)
            });
            let mut state = self.lock();
            if !fine {
                (state.refused, state.over) = (true, true);
                self.changed.notify_all();
                break;
            }
            state.ready[i] = true;
            state.read_bytes += read;
            self.changed.notify_all();
        }
    }
}

/// Ends the waiting when it is dropped: always, or only by a panic.
struct Over<'a, 'f>(&'a Gate<'f>, bool);

impl Drop for Over<'_, '_> {
    fn drop(&mut self) {
        if self.1 || std::thread::panicking() {
            self.0.lock().over = true;
            self.0.changed.notify_all();
        }
    }
}

fn place(files: &[SafetensorsFile], span: &[u8]) -> Option<Place> {
    let start = span.as_ptr() as usize;
    if span.is_empty() {
        return None;
    }
    files.iter().enumerate().find_map(|(i, f)| {
        let map = f.file_bytes().as_ptr_range();
        let (from, to) = (map.start as usize, map.end as usize);
        (start >= from && start + span.len() <= to)
            .then(|| (i, start - from..start - from + span.len()))
    })
}

fn covering(pieces: &[Piece], (file, r): &Place) -> Range<usize> {
    let first = pieces.partition_point(|p| (p.file, p.range.end) <= (*file, r.start));
    let end = pieces.partition_point(|p| (p.file, p.range.start) < (*file, r.end));
    first..end.max(first)
}

/// Runs `work` while `readers` threads ([`READERS`] is a good number) fetch `spans`, slices of
/// the mappings of `files` in the order `work` uses them. `work` calls [`Gate::wait`] before it
/// uses some of them. With 0 readers nobody waits: the mapping reads, as without this module.
pub fn read_ahead<R>(
    files: &[SafetensorsFile],
    spans: &[&[u8]],
    readers: usize,
    work: impl FnOnce(&Gate<'_>) -> R,
) -> R {
    read_ahead_within(files, spans, readers, WINDOW, work)
}

/// [`read_ahead`] with readers that stay at most `window` bytes ahead. The pages they read are
/// page cache and give way, so `window` bytes should be free for them to be of use.
pub fn read_ahead_within<R>(
    files: &[SafetensorsFile],
    spans: &[&[u8]],
    readers: usize,
    window: usize,
    work: impl FnOnce(&Gate<'_>) -> R,
) -> R {
    read_ahead_inspected(files, spans, readers, window, None, work)
}

/// [`read_ahead_within`] with an inspector: whoever waits for a tensor waits until its pieces
/// were seen. `work` asks [`Gate::refused`] before it relies on them. What is not announced in
/// `spans`, and everything after a failed read, is not inspected; the inspector knows which
/// pieces it has seen.
pub fn read_ahead_inspected<R>(
    files: &[SafetensorsFile],
    spans: &[&[u8]],
    readers: usize,
    window: usize,
    inspect: Option<&dyn Inspect>,
    work: impl FnOnce(&Gate<'_>) -> R,
) -> R {
    let spans = if readers == 0 { &[] } else { spans };
    let gate = Gate::new(files, spans, window, inspect);
    std::thread::scope(|scope| {
        // Also when `work` ends early or panics: the readers then stop after their piece.
        let _over = Over(&gate, true);
        for _ in 0..readers.min(gate.pieces.len()) {
            scope.spawn(|| gate.read());
        }
        work(&gate)
    })
}
