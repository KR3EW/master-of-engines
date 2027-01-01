//! Server configuration, read once from `MOE_*` environment variables.

use std::net::IpAddr;
use std::time::Duration;

/// A value that must never be printed.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(pub String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Sampling values used for fields a request leaves out. A value in the
/// request always wins. A sampling field that is `None` here takes the
/// recommendation of the model vendor from the engine
/// ([`crate::Engine::recommended_sampling`]) and, without one, the neutral
/// value.
#[derive(Clone, Debug, PartialEq)]
pub struct Defaults {
    /// `temperature`; `None` = vendor recommendation, else 1.0
    pub temperature: Option<f32>,
    /// `top_p`; `None` = vendor recommendation, else 1.0
    pub top_p: Option<f32>,
    /// `top_k` (0 = off); `None` = vendor recommendation, else off
    pub top_k: Option<u32>,
    /// `min_p` (0 = off); `None` = vendor recommendation, else off
    pub min_p: Option<f32>,
    /// `max_tokens`; `None` means "until the context is full".
    pub max_tokens: Option<u32>,
    /// `reasoning_effort`; `None` means the default of the tokenizer file.
    pub reasoning_effort: Option<String>,
}

/// Everything the server reads from the environment.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Address to bind to.
    pub host: IpAddr,
    /// Port to bind to (0 = any free port).
    pub port: u16,
    /// Bearer key clients must send; `None` disables the check.
    pub api_key: Option<Secret>,
    /// Allow binding to an address other than loopback without a key.
    pub allow_unauthenticated: bool,
    /// Web pages whose scripts may use the server from inside a browser, as the browser names them
    /// (`https://chat.example`, `http://localhost:3000`). Empty: none, no CORS header is sent.
    pub cors_origins: Vec<String>,
    /// Largest accepted request body in bytes.
    pub max_body_bytes: usize,
    /// Generations that run at the same time.
    pub max_concurrent: usize,
    /// Heed `service_tier: "flex"`: such a request runs in the background, on a slot of its
    /// own, and gives way to all others. Off: the field is accepted and ignored.
    pub background: bool,
    /// Heed `service_tier: "priority"` and `"fast"`: such an answer begins sooner while others
    /// write. Off: the field is accepted and ignored.
    pub priority: bool,
    /// Give the engine the numbered files of a request without their line numbers to copy from
    /// ([`crate::GenerateRequest::copy_texts`]). It does not change the prompt, nor the answer of
    /// an engine that computes every row with the same bits.
    pub copy_numbered: bool,
    /// Tell the engine that an answer with reasoning begins with the marker that opens it
    /// ([`crate::GenerateRequest::opening`]), so that the first visible text comes a pass sooner.
    /// It changes neither the prompt nor the answer.
    pub expect_reasoning: bool,
    /// Hold answers to the form a request asks for: `response_format` with JSON, a forced
    /// `tool_choice`, strict tools. Off: such requests are refused.
    pub structured_output: bool,
    /// Serve the Messages API too (`/v1/messages`). Off: the route does not exist.
    pub messages_api: bool,
    /// Requests that may wait for a free slot.
    pub max_queue: usize,
    /// Longest wait for a free slot.
    pub queue_timeout: Duration,
    /// Longest silence of the engine between two events; `None` = no limit.
    pub idle_timeout: Option<Duration>,
    /// Longest time a client may take to send the head of a request, and
    /// again to send its body; `None` = no limit. A slow head closes the
    /// connection, a slow body is answered with 408.
    pub read_timeout: Option<Duration>,
    /// Longest time a client may take nothing of what is to be sent to it; `None` = no limit.
    /// Then its connection is closed. Progress is seen only when the system has room again for more,
    /// so one that is steady but takes very little can be cut off too.
    pub write_timeout: Option<Duration>,
    /// Most bytes of finished answers their clients have not fetched yet. An answer beyond that
    /// keeps its slot until it is fetched.
    pub max_unread_bytes: usize,
    /// After the shutdown signal, running answers may finish for this long;
    /// then their connections are closed.
    pub shutdown_grace: Duration,
    /// Write log lines.
    pub log: bool,
    /// Sampling defaults.
    pub defaults: Defaults,
    /// `MOE_*` variables that were set but are not known.
    pub unknown_env: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            host: IpAddr::from([127, 0, 0, 1]),
            port: 8080,
            api_key: None,
            allow_unauthenticated: false,
            cors_origins: Vec::new(),
            max_body_bytes: 16 * 1024 * 1024,
            max_concurrent: 1,
            background: false,
            priority: false,
            copy_numbered: false,
            expect_reasoning: false,
            structured_output: false,
            messages_api: false,
            max_queue: 16,
            queue_timeout: Duration::from_secs(60),
            idle_timeout: None,
            read_timeout: Some(Duration::from_secs(30)),
            write_timeout: Some(Duration::from_secs(120)),
            max_unread_bytes: 64 << 20,
            shutdown_grace: Duration::from_secs(30),
            log: true,
            defaults: Defaults {
                temperature: None,
                top_p: None,
                top_k: None,
                min_p: None,
                max_tokens: None,
                reasoning_effort: None,
            },
            unknown_env: Vec::new(),
        }
    }
}

/// A variable with a value that cannot be used; the text names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// The variables the server reads: name, default, whether changing it can
/// change the generated output, meaning.
pub const VARIABLES: &[(&str, &str, bool, &str)] = &[
    ("MOE_HOST", "127.0.0.1", false, "address to bind to"),
    ("MOE_PORT", "8080", false, "port to bind to"),
    (
        "MOE_API_KEY",
        "(unset)",
        false,
        "bearer key clients must send",
    ),
    (
        "MOE_ALLOW_UNAUTHENTICATED",
        "0",
        false,
        "1 = allow a bind outside loopback without MOE_API_KEY",
    ),
    (
        "MOE_MESSAGES_API",
        "0",
        false,
        "1 = serve the Messages API too (/v1/messages)",
    ),
    (
        "MOE_MAX_BODY_BYTES",
        "16777216",
        false,
        "largest request body",
    ),
    (
        "MOE_MAX_CONCURRENT",
        "1",
        false,
        "generations running at the same time",
    ),
    (
        "MOE_MAX_QUEUE",
        "16",
        false,
        "requests that may wait for a slot",
    ),
    (
        "MOE_QUEUE_TIMEOUT_S",
        "60",
        false,
        "longest wait for a slot",
    ),
    (
        "MOE_CORS_ORIGINS",
        "(none)",
        false,
        "web pages that may ask from inside a browser, separated by commas",
    ),
    (
        "MOE_IDLE_TIMEOUT_S",
        "0",
        false,
        "longest engine silence, 0 = off",
    ),
    (
        "MOE_WRITE_TIMEOUT_S",
        "120",
        false,
        "longest time a client takes nothing of its answer, 0 = off",
    ),
    (
        "MOE_READ_TIMEOUT_S",
        "30",
        false,
        "longest time to send a request head, and its body, 0 = off",
    ),
    (
        "MOE_SHUTDOWN_GRACE_S",
        "30",
        false,
        "time running answers get to finish after SIGINT or SIGTERM",
    ),
    (
        "MOE_STRUCTURED_OUTPUT",
        "0",
        false,
        "1 = JSON by response_format, forced tool calls and strict tools; 0 = refuse them",
    ),
    ("MOE_LOG", "on", false, "log lines on stderr: on or off"),
    (
        "MOE_DEFAULT_TEMPERATURE",
        "(model vendor, else 1.0)",
        true,
        "temperature if the request has none",
    ),
    (
        "MOE_DEFAULT_TOP_P",
        "(model vendor, else 1.0)",
        true,
        "top_p if the request has none",
    ),
    (
        "MOE_DEFAULT_TOP_K",
        "(model vendor, else 0)",
        true,
        "top_k if the request has none",
    ),
    (
        "MOE_DEFAULT_MIN_P",
        "(model vendor, else 0.0)",
        true,
        "min_p if the request has none",
    ),
    (
        "MOE_DEFAULT_MAX_TOKENS",
        "(unset)",
        true,
        "max_tokens if the request has none",
    ),
    (
        "MOE_DEFAULT_REASONING_EFFORT",
        "(unset)",
        true,
        "reasoning_effort if the request has none",
    ),
];

fn parse<T: std::str::FromStr>(name: &str, value: &str, expected: &str) -> Result<T, ConfigError> {
    value
        .trim()
        .parse()
        .map_err(|_| ConfigError(format!("{name}: expected {expected}")))
}

/// An origin as browsers send it: scheme, host and a port that is not the usual one, nothing else.
/// Not `*` and not `null`, which stand for pages nobody named.
fn is_origin(text: &str) -> bool {
    let usual = [("http://", ":80"), ("https://", ":443")];
    let rest = usual
        .iter()
        .find_map(|(scheme, port)| Some((text.strip_prefix(scheme)?, port)));
    let Some((rest, usual)) = rest else {
        return false;
    };
    // The colons of an IPv6 address stand in brackets.
    let (host, port) = match rest.rsplit_once(':') {
        Some((host, port)) if !port.contains(']') => (host, Some(port)),
        _ => (rest, None),
    };
    let named = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-._".contains(&b);
    let host_fits = match host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        Some(address) => address.parse::<std::net::Ipv6Addr>().is_ok(),
        None => !host.is_empty() && host.bytes().all(named),
    };
    let plain = |p: &str| p.parse::<u16>().is_ok_and(|n| n > 0 && n.to_string() == p);
    host_fits && port.is_none_or(plain) && !rest.ends_with(usual)
}

fn check(ok: bool, name: &str, expected: &str) -> Result<(), ConfigError> {
    if ok {
        Ok(())
    } else {
        Err(ConfigError(format!("{name}: expected {expected}")))
    }
}

impl Config {
    /// Reads the configuration from the process environment. `also_known`
    /// lists `MOE_*` variables that belong to other parts of the program and
    /// must not be reported as unknown.
    pub fn from_env(also_known: &[&str]) -> Result<Self, ConfigError> {
        Self::from_vars(
            std::env::vars_os().filter_map(|(name, value)| {
                Some((
                    name.into_string().ok()?,
                    value.to_string_lossy().into_owned(),
                ))
            }),
            also_known,
        )
    }

    /// Reads the configuration from name and value pairs. Names without the
    /// prefix `MOE_` are skipped. Error texts name the variable and never
    /// contain its value.
    pub fn from_vars(
        vars: impl IntoIterator<Item = (String, String)>,
        also_known: &[&str],
    ) -> Result<Self, ConfigError> {
        let mut config = Config::default();
        for (name, value) in vars {
            if !name.starts_with("MOE_") {
                continue;
            }
            let n = name.as_str();
            match n {
                "MOE_HOST" => config.host = parse(n, &value, "an IP address")?,
                "MOE_PORT" => config.port = parse(n, &value, "a port number")?,
                "MOE_API_KEY" => {
                    check(!value.is_empty(), n, "a non-empty key")?;
                    config.api_key = Some(Secret(value));
                }
                "MOE_ALLOW_UNAUTHENTICATED" => {
                    config.allow_unauthenticated = match value.trim() {
                        "1" | "true" | "on" => true,
                        "0" | "false" | "off" => false,
                        _ => return Err(ConfigError(format!("{n}: expected 1 or 0"))),
                    }
                }
                "MOE_STRUCTURED_OUTPUT" => {
                    config.structured_output = match value.trim() {
                        "1" | "true" | "on" => true,
                        "0" | "false" | "off" => false,
                        _ => return Err(ConfigError(format!("{n}: expected 1 or 0"))),
                    }
                }
                "MOE_MESSAGES_API" => {
                    config.messages_api = match value.trim() {
                        "1" | "true" | "on" => true,
                        "0" | "false" | "off" => false,
                        _ => return Err(ConfigError(format!("{n}: expected 1 or 0"))),
                    }
                }
                "MOE_CORS_ORIGINS" => {
                    let list = value.split(',').map(str::trim).filter(|o| !o.is_empty());
                    config.cors_origins = list.map(str::to_owned).collect();
                    check(
                        config.cors_origins.iter().all(|o| is_origin(o)),
                        n,
                        "origins as a browser sends them, separated by commas, such as \
                         https://chat.example,http://localhost:3000 (small letters, no path, \
                         no / at the end, no :80 or :443 where it is usual, no *)",
                    )?;
                }
                "MOE_MAX_BODY_BYTES" => {
                    config.max_body_bytes = parse(n, &value, "a number of bytes")?;
                    check(config.max_body_bytes > 0, n, "a number above 0")?;
                }
                "MOE_MAX_CONCURRENT" => {
                    config.max_concurrent = parse(n, &value, "a number from 1 to 1024")?;
                    check(
                        (1..=1024).contains(&config.max_concurrent),
                        n,
                        "a number from 1 to 1024",
                    )?;
                }
                "MOE_MAX_QUEUE" => config.max_queue = parse(n, &value, "a number")?,
                "MOE_QUEUE_TIMEOUT_S" => {
                    let seconds: f64 = parse(n, &value, "seconds")?;
                    check(
                        seconds.is_finite() && (0.0..=86400.0).contains(&seconds),
                        n,
                        "seconds from 0 to 86400",
                    )?;
                    config.queue_timeout = Duration::from_secs_f64(seconds);
                }
                "MOE_IDLE_TIMEOUT_S" => {
                    let seconds: f64 = parse(n, &value, "seconds")?;
                    check(
                        seconds.is_finite() && (0.0..=86400.0).contains(&seconds),
                        n,
                        "seconds from 0 to 86400",
                    )?;
                    config.idle_timeout = (seconds > 0.0).then(|| Duration::from_secs_f64(seconds));
                }
                "MOE_READ_TIMEOUT_S" => {
                    let seconds: f64 = parse(n, &value, "seconds")?;
                    check(
                        seconds.is_finite() && (0.0..=86400.0).contains(&seconds),
                        n,
                        "seconds from 0 to 86400",
                    )?;
                    config.read_timeout = (seconds > 0.0).then(|| Duration::from_secs_f64(seconds));
                }
                "MOE_WRITE_TIMEOUT_S" => {
                    let seconds: f64 = parse(n, &value, "seconds")?;
                    check(
                        seconds.is_finite() && (0.0..=86400.0).contains(&seconds),
                        n,
                        "seconds from 0 to 86400",
                    )?;
                    config.write_timeout =
                        (seconds > 0.0).then(|| Duration::from_secs_f64(seconds));
                }
                "MOE_SHUTDOWN_GRACE_S" => {
                    let seconds: f64 = parse(n, &value, "seconds")?;
                    check(
                        seconds.is_finite() && (0.0..=86400.0).contains(&seconds),
                        n,
                        "seconds from 0 to 86400",
                    )?;
                    config.shutdown_grace = Duration::from_secs_f64(seconds);
                }
                "MOE_LOG" => {
                    config.log = match value.trim() {
                        "on" | "1" | "true" => true,
                        "off" | "0" | "false" => false,
                        _ => return Err(ConfigError(format!("{n}: expected on or off"))),
                    }
                }
                "MOE_DEFAULT_TEMPERATURE" => {
                    let v: f32 = parse(n, &value, "a number")?;
                    check(v.is_finite() && v >= 0.0, n, "a number of at least 0")?;
                    config.defaults.temperature = Some(v);
                }
                "MOE_DEFAULT_TOP_P" => {
                    let v: f32 = parse(n, &value, "a number")?;
                    check(v > 0.0 && v <= 1.0, n, "a number above 0 up to 1")?;
                    config.defaults.top_p = Some(v);
                }
                "MOE_DEFAULT_TOP_K" => {
                    config.defaults.top_k = Some(parse(n, &value, "a number")?);
                }
                "MOE_DEFAULT_MIN_P" => {
                    let v: f32 = parse(n, &value, "a number")?;
                    check((0.0..=1.0).contains(&v), n, "a number from 0 to 1")?;
                    config.defaults.min_p = Some(v);
                }
                "MOE_DEFAULT_MAX_TOKENS" => {
                    let v: u32 = parse(n, &value, "a number above 0")?;
                    check(v > 0, n, "a number above 0")?;
                    config.defaults.max_tokens = Some(v);
                }
                "MOE_DEFAULT_REASONING_EFFORT" => {
                    check(!value.trim().is_empty(), n, "a reasoning effort name")?;
                    config.defaults.reasoning_effort = Some(value.trim().to_owned());
                }
                _ => {
                    if !also_known.contains(&n) {
                        config.unknown_env.push(name);
                    }
                }
            }
        }
        config.unknown_env.sort();
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn only_origins_a_browser_sends_are_taken() {
        let of = |v: &str| Config::from_vars(vars(&[("MOE_CORS_ORIGINS", v)]), &[]);
        assert_eq!(
            of(" https://chat.example, http://localhost:3000,http://[::1]:8000 ")
                .unwrap()
                .cors_origins,
            [
                "https://chat.example",
                "http://localhost:3000",
                "http://[::1]:8000"
            ]
        );
        assert!(of("").unwrap().cors_origins.is_empty());
        for bad in [
            "*",
            "null",
            "chat.example",
            "https://*.example",
            "https://chat.example/",
            "https://Chat.example",
            "https://chat.example:443",
            "http://localhost:080",
            "http://localhost:",
            "http://",
            "http://a b",
            "http://[::1",
            "file://x",
            "https://user@chat.example",
            "https://good.example,*",
        ] {
            let error = of(bad).unwrap_err();
            assert!(error.0.starts_with("MOE_CORS_ORIGINS"), "{bad}: {error}");
        }
    }

    #[test]
    fn defaults_bind_to_loopback() {
        let config = Config::from_vars(vars(&[("PATH", "/bin")]), &[]).unwrap();
        assert!(config.host.is_loopback());
        assert_eq!(config, Config::default());
    }

    #[test]
    fn reads_values_and_reports_unknown_names() {
        let config = Config::from_vars(
            vars(&[
                ("MOE_PORT", "9000"),
                ("MOE_DEFAULT_TOP_K", "20"),
                ("MOE_TYPO", "1"),
                ("MOE_TINY_MODEL_DIR", "/x"),
                ("MOE_API_KEY", "s3cret"),
            ]),
            &["MOE_TINY_MODEL_DIR"],
        )
        .unwrap();
        assert_eq!(config.port, 9000);
        assert_eq!(config.defaults.top_k, Some(20));
        assert_eq!(config.unknown_env, vec!["MOE_TYPO".to_owned()]);
        assert!(!format!("{config:?}").contains("s3cret"));
    }

    #[test]
    fn invalid_values_name_the_variable_without_the_value() {
        for (name, value) in [
            ("MOE_PORT", "99999"),
            ("MOE_HOST", "localhost!"),
            ("MOE_MAX_CONCURRENT", "99999"),
            ("MOE_DEFAULT_TOP_P", "1.5"),
            ("MOE_DEFAULT_TEMPERATURE", "NaN"),
            ("MOE_LOG", "maybe"),
            ("MOE_API_KEY", ""),
        ] {
            let error = Config::from_vars(vars(&[(name, value)]), &[]).unwrap_err();
            assert!(error.0.starts_with(name), "{error}");
            assert!(value.is_empty() || !error.0.contains(value), "{error}");
        }
    }

    #[test]
    fn read_timeout_and_shutdown_grace() {
        let config = Config::default();
        assert_eq!(config.read_timeout, Some(Duration::from_secs(30)));
        assert_eq!(config.shutdown_grace, Duration::from_secs(30));
        let config = Config::from_vars(
            vars(&[
                ("MOE_READ_TIMEOUT_S", "0"),
                ("MOE_WRITE_TIMEOUT_S", "7"),
                ("MOE_SHUTDOWN_GRACE_S", "2.5"),
            ]),
            &[],
        )
        .unwrap();
        assert_eq!(config.read_timeout, None);
        assert_eq!(config.write_timeout, Some(Duration::from_secs(7)));
        assert_eq!(config.shutdown_grace, Duration::from_secs_f64(2.5));
        for (name, value) in [("MOE_READ_TIMEOUT_S", "-1"), ("MOE_SHUTDOWN_GRACE_S", "x")] {
            let error = Config::from_vars(vars(&[(name, value)]), &[]).unwrap_err();
            assert!(error.0.starts_with(name), "{error}");
        }
    }

    #[test]
    fn unauthenticated_bind_needs_an_explicit_switch() {
        assert!(!Config::default().allow_unauthenticated);
        let config = Config::from_vars(vars(&[("MOE_ALLOW_UNAUTHENTICATED", "1")]), &[]).unwrap();
        assert!(config.allow_unauthenticated);
        let config = Config::from_vars(vars(&[("MOE_ALLOW_UNAUTHENTICATED", "0")]), &[]).unwrap();
        assert!(!config.allow_unauthenticated);
        let error =
            Config::from_vars(vars(&[("MOE_ALLOW_UNAUTHENTICATED", "yes")]), &[]).unwrap_err();
        assert!(error.0.starts_with("MOE_ALLOW_UNAUTHENTICATED"), "{error}");
    }

    #[test]
    fn every_documented_variable_is_parsed() {
        for (name, ..) in VARIABLES {
            let config = Config::from_vars(vars(&[(name, "1")]), &[]);
            if let Ok(config) = config {
                assert!(config.unknown_env.is_empty(), "{name} is not parsed");
            }
        }
    }
}
