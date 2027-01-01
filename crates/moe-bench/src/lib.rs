//! Benchmark tool for any OpenAI-compatible endpoint.
//!
//! The measurement core ([`client`]) streams a chat completion and stamps every chunk with
//! the monotonic clock. [`runner`] runs the scenarios defined as data under `bench/`
//! ([`suite`]), one endpoint at a time or two in alternation. [`report`] turns the runs into
//! a detail report and, when everything the leaderboard asks for is present, into a result
//! file of format 0.4, with one series per language of the task texts (English ranked). [`machine`] describes the class of the machine without identifying it,
//! [`visible`] takes the answer a reader sees apart from the reasoning before it,
//! [`written`] says which language was really written,
//! and [`privacy`] refuses to write anything that looks like private data. [`toy`] is a
//! stand-in server with a known timeline for tests and for trying the tool.

pub mod client;
pub mod machine;
pub mod mean;
pub mod origin;
pub mod privacy;
pub mod report;
pub mod runner;
pub mod stats;
pub mod suite;
pub mod toy;
pub mod users;
pub mod visible;
pub mod written;

/// Errors of the benchmark tool.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The suite or task definitions are broken, or a name is unknown.
    #[error("suite: {0}")]
    Suite(String),
    /// A file could not be read or written. The path is deliberately not part of the message.
    #[error("file {what}: {kind}")]
    Io {
        /// Which file (a role, not a path).
        what: &'static str,
        /// Kind of the I/O error.
        kind: std::io::ErrorKind,
    },
    /// An input file is not what it should be.
    #[error("input {what}: {problem}")]
    Input {
        /// Which input.
        what: &'static str,
        /// What is wrong.
        problem: String,
    },
    /// The self-check found something that looks like private data. Nothing was written.
    #[error("privacy self-check failed: {0}")]
    Privacy(String),
    /// The session did not start or did not finish as asked; the text says why.
    #[error("{0}")]
    Stopped(String),
    /// A leaderboard result file cannot be written because something mandatory is missing.
    #[error("no leaderboard file: {0}")]
    Incomplete(String),
}
