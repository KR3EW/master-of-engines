//! A fixed-capacity ring buffer with overwrite-on-full semantics.
//!
//! The buffer keeps the most recent `capacity` items. Pushing into a full buffer drops the
//! oldest item and returns it, so the caller can see what was lost.

use std::fmt;

/// A ring buffer that owns its storage.
pub struct RingBuffer<T> {
    slots: Vec<Option<T>>,
    head: usize,
    len: usize,
}

/// Returned when a buffer with capacity zero is requested.
#[derive(Debug, PartialEq, Eq)]
pub struct ZeroCapacity;

impl fmt::Display for ZeroCapacity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a ring buffer needs a capacity of at least one")
    }
}

impl std::error::Error for ZeroCapacity {}

impl<T> RingBuffer<T> {
    /// Creates an empty buffer that can hold `capacity` items.
    pub fn new(capacity: usize) -> Result<Self, ZeroCapacity> {
        if capacity == 0 {
            return Err(ZeroCapacity);
        }
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || None);
        Ok(RingBuffer {
            slots,
            head: 0,
            len: 0,
        })
    }

    /// Number of items the buffer can hold.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of items currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer holds no items.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends an item. If the buffer was full, the oldest item is removed and returned.
    pub fn push(&mut self, item: T) -> Option<T> {
        let capacity = self.capacity();
        let tail = (self.head + self.len) % capacity;
        let dropped = self.slots[tail].replace(item);
        if self.len == capacity {
            self.head = (self.head + 1) % capacity;
        } else {
            self.len += 1;
        }
        dropped
    }

    /// Removes and returns the oldest item.
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let item = self.slots[self.head].take();
        self.head = (self.head + 1) % self.capacity();
        self.len -= 1;
        item
    }

    /// Iterates from the oldest to the newest item.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        let capacity = self.capacity();
        (0..self.len).filter_map(move |offset| self.slots[(self.head + offset) % capacity].as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overwrites_the_oldest_item_when_full() {
        let mut buffer = RingBuffer::new(3).unwrap();
        assert_eq!(buffer.push(1), None);
        assert_eq!(buffer.push(2), None);
        assert_eq!(buffer.push(3), None);
        assert_eq!(buffer.push(4), Some(1));
        assert_eq!(buffer.iter().copied().collect::<Vec<_>>(), vec![2, 3, 4]);
        assert_eq!(buffer.len(), 3);
    }

    #[test]
    fn pops_in_insertion_order() {
        let mut buffer = RingBuffer::new(2).unwrap();
        buffer.push("a");
        buffer.push("b");
        assert_eq!(buffer.pop(), Some("a"));
        buffer.push("c");
        assert_eq!(buffer.pop(), Some("b"));
        assert_eq!(buffer.pop(), Some("c"));
        assert_eq!(buffer.pop(), None);
        assert!(buffer.is_empty());
    }

    #[test]
    fn rejects_zero_capacity() {
        assert_eq!(RingBuffer::<u8>::new(0).err(), Some(ZeroCapacity));
    }
}
