//! `moe doctor` answers on every system, without a device and without a model.

use std::process::Command;

#[test]
fn it_answers_and_never_fails() {
    let done = Command::new(env!("CARGO_BIN_EXE_moe"))
        .arg("doctor")
        .env("MOE_VULKAN_LIB", "/nonexistent")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&done.stdout);
    assert!(done.status.success() && done.stderr.is_empty(), "{text}");
    // A warning is not a failure either; elsewhere than on Linux nothing is claimed.
    let read = std::path::Path::new("/proc/sys/kernel/osrelease").exists();
    assert_eq!(!read, text.contains("nothing was checked"), "{text}");
}
