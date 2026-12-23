use std::collections::BinaryHeap;
use std::cmp::Reverse;

/// Jobs that become due at a time, the earliest first; jobs of the same time keep their order.
#[derive(Default)]
pub struct Schedule<T> {
    heap: BinaryHeap<Reverse<(u64, u64)>>,
    jobs: std::collections::HashMap<u64, T>,
    next: u64,
}

impl<T> Schedule<T> {
    pub fn new() -> Self {
        Self { heap: BinaryHeap::new(), jobs: Default::default(), next: 0 }
    }

    /// Adds a job and returns a number to cancel it with.
    pub fn add(&mut self, due: u64, job: T) -> u64 {
        let id = self.next;
        self.next += 1;
        self.heap.push(Reverse((due, id)));
        self.jobs.insert(id, job);
        id
    }

    pub fn cancel(&mut self, id: u64) -> Option<T> {
        // The entry stays in the heap; `pop_due` skips it.
        self.jobs.remove(&id)
    }

    pub fn pop_due(&mut self, now: u64) -> Option<T> {
        while let Some(&Reverse((due, id))) = self.heap.peek() {
            if due > now {
                return None;
            }
            self.heap.pop();
            if let Some(job) = self.jobs.remove(&id) {
                return Some(job);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_jobs_do_not_run() {
        let mut s = Schedule::new();
        let a = s.add(10, "a");
        s.add(10, "b");
        assert_eq!(s.cancel(a), Some("a"));
        assert_eq!(s.pop_due(9), None);
        assert_eq!(s.pop_due(10), Some("b"));
        assert!(s.pop_due(u64::MAX).is_none());
    }
}
