//! Work a server does for its next start while nobody asks for anything.
//!
//! The part on the device goes in steps as long as a writing pass, called by the one thread that
//! owns the backend. The part on the processor runs on a thread of its own and takes few cores
//! ([`cores`]); while a request is computed it stands still ([`turn`]), because processor and
//! device share one power limit.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use crate::backend::VkBackend;
use crate::error::Result;

/// Something to do in idle time. One value goes through all steps.
pub trait SpareWork: Send {
    /// The next step. `true`: nothing is left. Work that cannot be done says why and is over;
    /// only a fault of the device is an error.
    fn step(&mut self, vk: &mut VkBackend) -> Result<bool>;
    /// A request came: gives back the conversation the steps had open, if any.
    fn stop(&mut self, vk: &mut VkBackend) -> Result<()>;
}

static BUSY: AtomicBool = AtomicBool::new(false);
/// Cores for the work on the processor; 0: all.
static CORES: AtomicUsize = AtomicUsize::new(0);

/// Whether requests are being computed.
pub fn set_busy(busy: bool) {
    BUSY.store(busy, Ordering::Relaxed);
}

/// From now on the work beside the server takes at most `cores` cores and stands still while
/// requests are computed; 0: all cores, as for work nobody else is there to be disturbed by.
pub fn set_cores(cores: usize) {
    CORES.store(cores, Ordering::Relaxed);
}

/// Threads to work with.
pub(crate) fn cores() -> usize {
    let all = std::thread::available_parallelism().map_or(1, usize::from);
    match CORES.load(Ordering::Relaxed) {
        0 => all,
        n => n.min(all),
    }
}

/// Between two pieces of work: waits while requests are computed.
pub(crate) fn turn() {
    while CORES.load(Ordering::Relaxed) > 0 && BUSY.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(5));
    }
}

impl VkBackend {
    /// Work for the time in which no request is there. It begins after a later proof
    /// ([`VkBackend::prove_later`]) is through.
    pub fn set_spare_work(&mut self, work: Box<dyn SpareWork>) {
        self.spare = Some(work);
    }
}
