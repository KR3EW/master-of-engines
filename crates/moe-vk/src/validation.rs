//! Test runs under the Khronos validation layer.
//!
//! With [`LOG_ENV`] naming a file, every device of this process is opened with the layer
//! `VK_LAYER_KHRONOS_validation`, and what the layer says is appended to that file, one JSON object
//! per line. Without the variable nothing here does anything: no layer, no extension, no names.
//!
//! The layer sees handles. So that a message names kernels, every pipeline gets the name of its
//! kernel and every dispatch a label with it: a hazard then says which kernel wrote and which one
//! reads. What the layer checks is set with its own variables (`VK_KHRONOS_VALIDATION_*`).
//!
//! A device that was asked for the layer and does not get it is an error, never a run without it.

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Write;
use std::sync::Mutex;

use ash::ext::debug_utils;
use ash::vk::{self, Handle};
use ash::{Device, Entry, Instance};
use serde_json::json;

use crate::error::{Error, Result};

/// Environment variable with the file the messages of the layer are appended to.
pub const LOG_ENV: &str = "MOE_VK_VALIDATION_LOG";

const LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Messages this process has written, without what differs from one replay to the next.
static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// The open messengers. They have to go before their instance does.
static MESSENGERS: Mutex<Vec<(u64, debug_utils::Instance, vk::DebugUtilsMessengerEXT)>> =
    Mutex::new(Vec::new());

fn log_path() -> Option<std::ffi::OsString> {
    std::env::var_os(LOG_ENV).filter(|p| !p.is_empty())
}

/// Whether devices are opened with the layer.
pub fn wanted() -> bool {
    log_path().is_some() && !crate::null_driver::enabled()
}

fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> Error {
    move |r| Error::Vk {
        what,
        code: format!("{r:?}"),
    }
}

/// Creates the instance `ci` describes, which gets `extensions`; with the layer if it is wanted.
/// The outer error is about the layer, the inner one is that of the call.
pub(crate) fn create_instance(
    entry: &Entry,
    ci: vk::InstanceCreateInfo<'_>,
    extensions: &[*const c_char],
) -> Result<std::result::Result<Instance, vk::Result>> {
    if !wanted() {
        let ci = ci.enabled_extension_names(extensions);
        // SAFETY: `ci` and everything it points to outlive the call.
        return Ok(unsafe { entry.create_instance(&ci, None) });
    }
    // SAFETY: plain query on a loaded entry.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }
        .map_err(vk_err("instance layers"))?;
    let layer = layers
        .iter()
        .find(|l| l.layer_name_as_c_str() == Ok(LAYER))
        .ok_or_else(|| Error::Missing(format!("{LOG_ENV} is set, but there is no {LAYER:?}")))?;
    let v = layer.spec_version;
    write(&json!({
        "event": "instance",
        "layer": format!(
            "{}.{}.{}",
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v)
        ),
        "program": program(),
    }));
    let mut extensions = extensions.to_vec();
    extensions.push(debug_utils::NAME.as_ptr());
    let names = [LAYER.as_ptr()];
    // In the chain for the creation and the end of the instance, on its own for the time between.
    let mut chained = messenger();
    let ci = ci
        .enabled_extension_names(&extensions)
        .enabled_layer_names(&names)
        .push_next(&mut chained);
    // SAFETY: `ci` and everything it points to outlive the call.
    let instance = match unsafe { entry.create_instance(&ci, None) } {
        Ok(i) => i,
        Err(e) => return Ok(Err(e)),
    };
    let ext = debug_utils::Instance::new(entry, &instance);
    // SAFETY: the extension was enabled above; the callback is a function of this program.
    match unsafe { ext.create_debug_utils_messenger(&messenger(), None) } {
        Ok(m) => {
            let mut open = MESSENGERS.lock().unwrap_or_else(|e| e.into_inner());
            open.push((instance.handle().as_raw(), ext, m));
            Ok(Ok(instance))
        }
        Err(e) => {
            // SAFETY: nothing was created from the instance.
            unsafe { instance.destroy_instance(None) };
            Err(vk_err("debug messenger")(e))
        }
    }
}

/// Destroys an instance of [`create_instance`].
///
/// # Safety
/// As `vkDestroyInstance`: nothing made from the instance is alive or used afterwards.
pub(crate) unsafe fn destroy_instance(instance: &Instance) {
    let mine = {
        let mut open = MESSENGERS.lock().unwrap_or_else(|e| e.into_inner());
        let at = open
            .iter()
            .position(|(i, _, _)| *i == instance.handle().as_raw());
        at.map(|at| open.swap_remove(at))
    };
    // SAFETY: the messenger belongs to this instance and goes first; the rest is the caller's.
    unsafe {
        if let Some((_, ext, m)) = mine {
            ext.destroy_debug_utils_messenger(m, None);
        }
        instance.destroy_instance(None);
    }
}

fn messenger() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    use vk::DebugUtilsMessageSeverityFlagsEXT as Severity;
    use vk::DebugUtilsMessageTypeFlagsEXT as Type;
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(Severity::ERROR | Severity::WARNING)
        .message_type(Type::GENERAL | Type::VALIDATION)
        .pfn_user_callback(Some(on_message))
}

/// Called by the layer, on the thread of the call it is about.
unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes a valid structure for the time of the call.
    write(&unsafe { describe(severity, &*data) });
    // The call the message is about goes on.
    vk::FALSE
}

/// The line of the log for a message.
///
/// # Safety
/// The strings of `data` end with a zero, and its list has as many entries as it says.
unsafe fn describe(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    data: &vk::DebugUtilsMessengerCallbackDataEXT<'_>,
) -> serde_json::Value {
    let text = |p: *const c_char| {
        if p.is_null() {
            return String::new();
        }
        // SAFETY: ends with a zero, says the caller.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    };
    let objects = if data.p_objects.is_null() {
        &[][..]
    } else {
        // SAFETY: so many entries, says the caller.
        unsafe { std::slice::from_raw_parts(data.p_objects, data.object_count as usize) }
    };
    let objects: Vec<_> = objects
        .iter()
        .map(|o| json!({"type": format!("{:?}", o.object_type), "name": text(o.p_object_name)}))
        .collect();
    let error = severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR);
    json!({
        "event": "message",
        "severity": if error { "error" } else { "warning" },
        "id": text(data.p_message_id_name),
        "message": text(data.p_message),
        "objects": objects,
        "program": program(),
        "test": std::thread::current().name().unwrap_or("?"),
    })
}

fn program() -> String {
    let path = std::env::current_exe().unwrap_or_default();
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    // Test programs have a digest of their build behind the name.
    match name.rsplit_once('-') {
        Some((n, digest)) if digest.len() == 16 => n.to_owned(),
        _ => name.into_owned(),
    }
}

/// The text without handles and counters, which are different every time.
fn stable(text: &str) -> String {
    const COUNTERS: [&str; 5] = [
        "seq_no =",
        "reset_no =",
        "batch_tag =",
        "submit_index =",
        "batch_index =",
    ];
    let mut out = String::with_capacity(text.len());
    // In the log a line break inside a message is `\\n`.
    for line in text.split("\\n") {
        if COUNTERS.iter().any(|c| line.starts_with(c)) {
            continue;
        }
        let mut parts = line.split("0x");
        out.push_str(parts.next().unwrap_or(""));
        for p in parts {
            out.push_str("0x");
            out.push_str(p.trim_start_matches(|c: char| c.is_ascii_hexdigit()));
        }
        out.push('\n');
    }
    out
}

/// Appends a line to the log, unless this process has written the same before. A message that
/// cannot be written must not get lost: that ends the process.
fn write(line: &serde_json::Value) {
    let Some(path) = log_path() else { return };
    let text = line.to_string();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.get_or_insert_default().insert(stable(&text)) {
        return;
    }
    let file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path);
    if let Err(e) = file.and_then(|mut f| f.write_all(format!("{text}\n").as_bytes())) {
        eprintln!("the messages of the validation layer cannot be written: {e}");
        std::process::abort();
    }
}

/// Names for the pipelines and dispatches of a device.
pub(crate) struct Names {
    ext: debug_utils::Device,
    /// By the number of the pipeline.
    kernels: Vec<CString>,
}

impl Names {
    /// `None` without the layer.
    pub(crate) fn new(instance: &Instance, device: &Device) -> Option<Names> {
        wanted().then(|| Names {
            ext: debug_utils::Device::new(instance, device),
            kernels: Vec::new(),
        })
    }

    /// Names the next pipeline. They come in the order of their numbers.
    pub(crate) fn pipeline(&mut self, pipeline: vk::Pipeline, name: &str) {
        let name = CString::new(name).unwrap_or_default();
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(pipeline)
            .object_name(&name);
        // SAFETY: a live pipeline of this device; the name outlives the call. Without the name
        // the messages would only be harder to read.
        let _ = unsafe { self.ext.set_debug_utils_object_name(&info) };
        self.kernels.push(name);
    }

    /// Everything recorded until [`Names::end`] belongs to pipeline number `at`.
    pub(crate) fn begin(&self, cb: vk::CommandBuffer, at: u32) {
        let name = self.kernels.get(at as usize).map_or(c"", |n| n.as_c_str());
        let label = vk::DebugUtilsLabelEXT::default().label_name(name);
        // SAFETY: `cb` is in the recording state; the label outlives the call.
        unsafe { self.ext.cmd_begin_debug_utils_label(cb, &label) };
    }

    pub(crate) fn end(&self, cb: vk::CommandBuffer) {
        // SAFETY: `cb` is in the recording state, behind a `begin`.
        unsafe { self.ext.cmd_end_debug_utils_label(cb) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replay_says_nothing_new() {
        let line = |handle: &str, seq: u32, kernel: &str| {
            let message = format!(
                "vkCmdDispatch(): VkPipeline {handle}[{kernel}] writes.\nprior_command = x\nseq_no = {seq}\nregion = 3"
            );
            stable(&json!({ "message": message }).to_string())
        };
        let first = line("0xab10", 7, "dense/c512");
        assert_eq!(first, line("0x99f", 1234, "dense/c512"));
        assert_ne!(first, line("0xab10", 7, "dense/c768"));
        assert!(first.contains("prior_command") && first.contains("region = 3"));
    }

    #[test]
    fn a_message_becomes_a_line() {
        let objects = [
            vk::DebugUtilsObjectNameInfoEXT::default().object_handle(vk::Buffer::from_raw(1)),
            vk::DebugUtilsObjectNameInfoEXT::default()
                .object_handle(vk::Pipeline::from_raw(2))
                .object_name(c"dense/c512"),
        ];
        let data = vk::DebugUtilsMessengerCallbackDataEXT::default()
            .message_id_name(c"SYNC-HAZARD-READ-AFTER-WRITE")
            .message(c"one\ntwo \"three\"")
            .objects(&objects);
        // SAFETY: made above from literals and an array.
        let line = unsafe { describe(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR, &data) };
        assert!(!line.to_string().contains('\n'));
        assert_eq!(line["severity"], "error");
        assert_eq!(line["id"], "SYNC-HAZARD-READ-AFTER-WRITE");
        assert_eq!(line["message"], "one\ntwo \"three\"");
        assert_eq!(
            line["objects"],
            json!([{"type": "BUFFER", "name": ""}, {"type": "PIPELINE", "name": "dense/c512"}])
        );
        assert_eq!(line["program"], "moe_vk");
        assert!(line["test"].as_str().unwrap().contains("a_message_becomes"));
    }
}
