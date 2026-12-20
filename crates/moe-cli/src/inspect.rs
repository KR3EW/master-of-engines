//! `moe inspect`: summarise a checkpoint directory from its headers.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use moe_format::mistral::MistralCheckpoint;
use moe_format::summary::Summary;
use serde::Serialize;

/// What `moe inspect --json` prints.
#[derive(Serialize)]
struct JsonReport<'a> {
    /// Time to read `params.json`, validate all headers and map the files, in milliseconds.
    open_ms: f64,
    #[serde(flatten)]
    summary: &'a Summary,
}

/// Runs the subcommand and returns the text to print.
pub fn run(dir: &Path, json: bool) -> moe_format::Result<String> {
    let start = Instant::now();
    let checkpoint = MistralCheckpoint::open(dir)?;
    let open_ms = start.elapsed().as_secs_f64() * 1000.0;
    let summary = Summary::new(&checkpoint);
    if json {
        let report = JsonReport {
            open_ms,
            summary: &summary,
        };
        // Serialising plain structs of numbers and strings cannot fail.
        Ok(serde_json::to_string_pretty(&report).unwrap_or_default())
    } else {
        Ok(render_text(dir, open_ms, &summary))
    }
}

/// Formats an integer with thousands separators: `1234567` becomes `1,234,567`.
fn digits(value: u64) -> String {
    let raw = value.to_string();
    let mut out = String::with_capacity(raw.len() + raw.len() / 3);
    for (index, character) in raw.chars().enumerate() {
        if index > 0 && (raw.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(character);
    }
    out
}

/// Bytes as decimal gigabytes (10^9 bytes).
fn gigabytes(bytes: u64) -> String {
    format!("{:.3} GB", bytes as f64 / 1e9)
}

/// Renders the human readable report.
fn render_text(dir: &Path, open_ms: f64, summary: &Summary) -> String {
    let mut out = String::new();
    // Writing to a String cannot fail; the results are ignored on purpose.
    let _ = writeln!(out, "Checkpoint   {}", dir.display());
    let _ = writeln!(
        out,
        "Opened in    {open_ms:.1} ms (params.json read, headers validated, files memory-mapped)"
    );
    let _ = writeln!(out, "Tensors      {}", digits(summary.tensors as u64));
    let _ = writeln!(
        out,
        "Tensor data  {} bytes ({})",
        digits(summary.data_bytes),
        gigabytes(summary.data_bytes)
    );
    let _ = writeln!(
        out,
        "Parameters   {} total, {} text model (without MTP head and vision)",
        digits(summary.parameters),
        digits(summary.text_parameters)
    );

    let _ = writeln!(out, "\nFiles ({})", summary.files.len());
    for file in &summary.files {
        let _ = writeln!(
            out,
            "  {:<42} {:>15} bytes  {:>7} tensors  header {:>9} bytes",
            file.name,
            digits(file.file_bytes),
            digits(file.tensors as u64),
            digits(file.header_bytes)
        );
    }

    let _ = writeln!(out, "\nBy stored dtype");
    let _ = writeln!(
        out,
        "  {:<6} {:>8} {:>16} {:>16}",
        "dtype", "tensors", "elements", "bytes"
    );
    for row in &summary.by_dtype {
        let _ = writeln!(
            out,
            "  {:<6} {:>8} {:>16} {:>16}",
            row.dtype.name(),
            digits(row.tensors as u64),
            digits(row.elements),
            digits(row.bytes)
        );
    }

    let _ = writeln!(
        out,
        "\nBy weight format (scale tensors counted with their weight)"
    );
    let _ = writeln!(
        out,
        "  {:<16} {:>8} {:>16} {:>16} {:>14}",
        "format", "tensors", "parameters", "weight bytes", "scale bytes"
    );
    for row in &summary.by_format {
        let _ = writeln!(
            out,
            "  {:<16} {:>8} {:>16} {:>16} {:>14}",
            row.format,
            digits(row.tensors as u64),
            digits(row.parameters),
            digits(row.weight_bytes),
            digits(row.scale_bytes)
        );
    }

    let _ = writeln!(out, "\nBy group");
    let _ = writeln!(
        out,
        "  {:<32} {:>8} {:>16} {:>16} {:>14}",
        "group", "tensors", "parameters", "bytes", "of which scales"
    );
    for row in &summary.by_group {
        let _ = writeln!(
            out,
            "  {:<32} {:>8} {:>16} {:>16} {:>14}",
            row.label,
            digits(row.tensors as u64),
            digits(row.parameters),
            digits(row.bytes),
            digits(row.scale_bytes)
        );
    }

    let per_token = &summary.per_token;
    let _ = writeln!(
        out,
        "\nWeight bytes read per token (every dense weight once, top-k experts, one embedding row)"
    );
    let mut line = |label: String, bytes: u64| {
        let _ = writeln!(
            out,
            "  {:<46} {:>15}  {:>10}",
            label,
            digits(bytes),
            gigabytes(bytes)
        );
    };
    line(
        format!(
            "routed experts, top-{} in {} sublayers",
            per_token.experts_per_token, per_token.moe_layers
        ),
        per_token.expert_bytes,
    );
    line("dense trunk as stored".to_string(), per_token.trunk_bytes);
    line("output head".to_string(), per_token.head_bytes);
    line("embedding row".to_string(), per_token.embedding_row_bytes);
    line("total as stored".to_string(), per_token.total_bytes);
    line(
        "total with FP8 where scales are stored".to_string(),
        per_token.total_bytes_fp8,
    );
    if let Some(mtp) = &per_token.mtp_step {
        line("extra per MTP draft step".to_string(), mtp.total_bytes);
    }
    let _ = writeln!(
        out,
        "  parameters read per token: {}; block scales of the dense trunk ({} bytes) not counted",
        digits(per_token.parameters_read),
        digits(per_token.trunk_scale_bytes)
    );

    if summary.layout_issue_count == 0 {
        let _ = writeln!(
            out,
            "\nLayout       ok: every tensor params.json implies is present with the expected shape, \
             nothing else is stored"
        );
    } else {
        let _ = writeln!(
            out,
            "\nLayout       {} deviation(s) from params.json",
            summary.layout_issue_count
        );
        for issue in &summary.layout_issues {
            let _ = writeln!(out, "  - {issue}");
        }
        if summary.layout_issue_count > summary.layout_issues.len() {
            let _ = writeln!(
                out,
                "  ... and {} more",
                summary.layout_issue_count - summary.layout_issues.len()
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thousands_separators() {
        assert_eq!(digits(0), "0");
        assert_eq!(digits(999), "999");
        assert_eq!(digits(1_000), "1,000");
        assert_eq!(digits(63_283_851_710), "63,283,851,710");
        assert_eq!(digits(u64::MAX), "18,446,744,073,709,551,615");
    }

    #[test]
    fn decimal_gigabytes() {
        assert_eq!(gigabytes(63_283_851_710), "63.284 GB");
        assert_eq!(gigabytes(0), "0.000 GB");
    }
}
