//! Error type of the crate.

use std::fmt;

/// Everything that can go wrong in this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The Vulkan loader library could not be loaded.
    Loader(String),
    /// No usable Vulkan device (none present, or none with a compute queue).
    NoDevice(String),
    /// A Vulkan call failed.
    Vk {
        /// What the crate was doing.
        what: &'static str,
        /// The Vulkan result code, formatted.
        code: String,
    },
    /// The device lacks something the engine requires.
    Missing(String),
    /// A plan is impossible (arena layout, sequence split, kernel parameters).
    Plan(String),
    /// GLSL to SPIR-V translation failed or no compiler is available.
    Compile(String),
    /// The kernel cache is not exactly the one a device profile lists.
    KernelCache(String),
    /// File system error (kernel cache, tuning store).
    Io(String),
    /// Argument out of range.
    Range(String),
    /// A submission ran longer than the abort limit; nothing else was submitted.
    SafetyStop {
        /// Measured duration of the offending submission in seconds.
        seconds: f64,
        /// The abort limit in seconds.
        limit: f64,
    },
    /// The machine has too little memory left; nothing went wrong on the device.
    Memory(String),
    /// The memory for more conversation tokens is not there (the limit is
    /// reached, or the machine needs it). The device is fine.
    NoRoom(String),
    /// A weight file is damaged; nothing was computed with it.
    Damaged(String),
    /// A numerical self check failed.
    Check(String),
    /// A device opened for a walk over a kernel cache was asked to compute,
    /// or a walk was asked of a device that computes
    /// ([`crate::device::CacheWalk`]).
    CacheWalk(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Loader(m) => write!(f, "vulkan loader: {m}"),
            Error::NoDevice(m) => write!(f, "no vulkan device: {m}"),
            Error::Vk { what, code } => write!(f, "vulkan: {what}: {code}"),
            Error::Missing(m) => write!(f, "device capability missing: {m}"),
            Error::Plan(m) => write!(f, "plan: {m}"),
            Error::Compile(m) => write!(f, "kernel compile: {m}"),
            Error::KernelCache(m) => write!(f, "kernel cache: {m}"),
            Error::Io(m) => write!(f, "io: {m}"),
            Error::Range(m) => write!(f, "out of range: {m}"),
            Error::SafetyStop { seconds, limit } => write!(
                f,
                "safety stop: a submission took {seconds:.3} s (abort limit {limit:.3} s)"
            ),
            Error::Memory(m) | Error::Damaged(m) => f.write_str(m),
            Error::NoRoom(m) => write!(f, "out of conversation memory: {m}"),
            Error::Check(m) => write!(f, "check failed: {m}"),
            Error::CacheWalk(m) => write!(f, "kernel cache walk: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    /// Whether the device stopped answering: lost (for example reset by the
    /// driver's watchdog) or a submission that did not finish within the
    /// fence timeout. Nothing more can run on that device.
    pub fn is_device_lost(&self) -> bool {
        matches!(self, Error::Vk { code, .. } if code.contains("DEVICE_LOST") || code == "TIMEOUT" || code.contains("was lost"))
    }

    /// Whether the driver refused memory: an answer, after which the device goes on. Not if it
    /// was lost over it.
    pub fn is_memory_refused(&self) -> bool {
        matches!(self, Error::Vk { code, .. } if code.contains("OUT_OF")) && !self.is_device_lost()
    }
}

impl From<moe_twin::Error> for Error {
    fn from(e: moe_twin::Error) -> Error {
        match e {
            moe_twin::Error::Plan(m) => Error::Plan(m),
            moe_twin::Error::Range(m) => Error::Range(m),
        }
    }
}

/// Result alias of the crate.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn vk_err(what: &'static str) -> impl Fn(ash::vk::Result) -> Error {
    move |code| {
        if crate::audit::active() {
            crate::audit::stop(format_args!("{what}: {code:?}"))
        }
        Error::Vk {
            what,
            code: format!("{code:?}"),
        }
    }
}
