//! Optional pacing for individually audited submissions. No queued successor.
use std::{
    io::Write,
    sync::atomic::{AtomicU8, Ordering},
};
/// Timing controls; all modes use the same guard, deadline and fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Original wait and writing behavior.
    Stock,
    /// Send the complete audit row to the file in one write.
    Direct,
}
static MODE: AtomicU8 = AtomicU8::new(0);
/// Changes pacing, never the deadline or admission checks.
pub fn set(mode: Mode) {
    MODE.store(mode as u8, Ordering::Relaxed);
}
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Direct,
        _ => Mode::Stock,
    }
}
pub(crate) fn line(
    file: &mut impl Write,
    buf: &mut Vec<u8>,
    mode: Mode,
    args: std::fmt::Arguments<'_>,
) -> std::io::Result<()> {
    if mode == Mode::Stock {
        return file.write_fmt(args);
    }
    buf.clear();
    buf.write_fmt(args)?;
    file.write_all(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_write_preserves_errors_and_bytes() {
        struct Target {
            calls: usize,
            data: Vec<u8>,
        }
        impl Write for Target {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.calls += 1;
                self.data.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut buf = Vec::new();
        let mut stock = Target {
            calls: 0,
            data: vec![],
        };
        let mut fast = Target {
            calls: 0,
            data: vec![],
        };
        let a = 42;
        let id = 7;
        line(
            &mut stock,
            &mut buf,
            Mode::Stock,
            format_args!("id={id}, a={a}\n"),
        )
        .unwrap();
        line(
            &mut fast,
            &mut buf,
            Mode::Direct,
            format_args!("id={id}, a={a}\n"),
        )
        .unwrap();
        assert_eq!(stock.data, fast.data);
        assert_eq!(fast.calls, 1);
        let mut short = &mut [0u8; 2][..];
        assert!(line(&mut short, &mut buf, Mode::Direct, format_args!("fail")).is_err());
    }
}
