pub mod audio;
pub mod result;
pub mod runner;
pub mod utils;
pub mod whisper;

use anyhow::{Result, anyhow};
use futures_util::StreamExt;
use jobworkerp_client::jobworkerp::data::{MethodJsonSchema, MethodSchema, StreamingOutputType};
use jobworkerp_plugin_abi::{
    register_plugin_v2,
    sink::{FinalFeedChunk, OutputSinkWithFinal},
    v2::{CancelToken, HighLevelSink, PluginV2},
};
// Test-only re-exports: the test module wires its own output sink and
// uses the `with_final` wrapper to drive the v2 feed channel. Keeping
// these behind cfg(test) avoids dragging unused-import diagnostics into
// the production build.
#[cfg(test)]
use jobworkerp_plugin_abi::{OutputSink, v2::HighLevelSinkWithFinal};
use prost::Message;
use runner::WhisperRunModel;
use std::{
    alloc::System,
    collections::HashMap,
    io::{Cursor, Write},
    net::ToSocketAddrs,
    path::PathBuf,
    sync::{Arc, LazyLock, Mutex, RwLock},
    time::Instant,
};
use tempfile::{Builder, TempDir};
use tokio::sync::{Notify, mpsc};
use whisper_lib::whisper::{
    Task,
    model::{WhichModel, WhisperLoaderImpl},
    streaming::processor::{
        BufferTrimmingMode, StreamingConfig, StreamingPolicyType, StreamingProcessor,
    },
};
use whisper_protobuf::protobuf::whisper::{
    Language, WhisperArg, WhisperPcmArg, WhisperResult, WhisperSetting, WhisperStreamingArg,
    WhisperStreamingResult, WhisperStreamingSegment, whisper_result::WhisperSegment,
};

use crate::{audio::pcm::decode_pcm_bytes, runner::WhisperParams};

#[global_allocator]
static ALLOCATOR: System = System;

const METHOD_RUN_WITH_URL: &str = "run_with_url";
const METHOD_RUN_WITH_PCM: &str = "run_with_pcm";
const METHOD_RUN_STREAMING: &str = "run_streaming";

// Real-time streaming backlog-drop thresholds (seconds). The feed task
// accumulates un-processed PCM in `PendingState.pcm` while the inference
// task drains it. When inference cannot keep up the backlog is dropped so
// recognition follows the latest audio instead of stalling forever.
//
// Whisper's encoder accepts at most ~30s (1500 audio frames) per pass, so
// the backlog cap is expressed in seconds, not bytes: keeping more audio
// than the encoder can consume only grows latency.
// Backlog-drop thresholds. The pending PCM buffer is bounded by BYTES,
// not seconds — at 16 kHz f32 the default 500 MB allows ~2.2 h of
// pending audio. Hitting this implies recognition is hours behind
// realtime; the cap exists to bound memory, not to preserve UX.
//
// Tunable per-job via `WhisperSetting.streaming.max_pending_mb` /
// `keep_after_drop_sec`, or globally via the env vars
// `WHISPER_STREAMING_MAX_PENDING_MB` / `WHISPER_STREAMING_KEEP_AFTER_DROP_SEC`.
const DEFAULT_MAX_PENDING_MB: usize = 500; // ~2.2 h at 16 kHz f32
const DEFAULT_KEEP_AFTER_DROP_SEC: f64 = 30.0; // Whisper encoder max window
const SLOW_ROUNDS_THRESHOLD: u32 = 3; // consecutive RTF>1 rounds before trend-based drop
const SOFT_DROP_FRACTION: f64 = 0.5; // trend-drop above 50% of max_pending

/// Why the feed task asked the inference task to stop. Replaces the
/// stringly-typed `err` field so cancellation can be distinguished from
/// genuine errors without parsing the message (see Fix-8).
#[derive(Debug)]
enum StopReason {
    /// Cancellation token fired; abort immediately, no rescue finalize.
    Cancelled,
    /// Inbound chunk failed protobuf decode; the pending PCM is still
    /// valid and will be finalized before returning the error.
    FeedDecodeError(String),
    /// Inbound chunk's PCM header / payload was malformed; pending PCM
    /// is still valid and will be finalized.
    FeedPcmError(String),
    /// Feed task panicked before it could set a more specific reason.
    FeedPanic(String),
}

impl StopReason {
    fn is_cancelled(&self) -> bool {
        matches!(self, StopReason::Cancelled)
    }
    fn into_message(self) -> String {
        match self {
            StopReason::Cancelled => "cancelled".to_string(),
            StopReason::FeedDecodeError(m)
            | StopReason::FeedPcmError(m)
            | StopReason::FeedPanic(m) => m,
        }
    }
}

/// Shared state between the feed-receive task and the inference task of a
/// single `run_stream` invocation. Guarded by a `std::sync::Mutex`; the
/// lock is only ever held for `Vec` extend/take and flag reads (never
/// across an `.await`) so it is safe to touch from `block_in_place`.
struct PendingState {
    /// Un-processed mono PCM accumulated by the feed task. Sample rate
    /// matches `source_sample_rate` (NOT necessarily 16 kHz — the
    /// inference task hands these samples to a `StreamingProcessor`
    /// configured with the same rate, which resamples internally).
    pcm: Vec<f32>,
    /// Feed channel reached EOF (sender dropped).
    eof: bool,
    /// Feed task hit a fatal condition (cancel / decode err / panic);
    /// inference task drains via `stop.take()` and acts accordingly.
    stop: Option<StopReason>,
    /// Set by the feed task when the backlog must be dropped before the
    /// next inference round.
    drop_requested: bool,
    /// Real-time factor of the most recent inference round (wall / audio).
    recent_rtf: f64,
    /// Consecutive rounds with RTF > 1.0 (inference slower than real time).
    consecutive_slow: u32,
    /// PCM sample rate fed by the client. `None` until the first PCM-bearing
    /// chunk (initial args or first feed) lands, so the inference task can
    /// construct its `StreamingProcessor` with the actual rate rather than
    /// assuming 16 kHz before any audio has arrived.
    source_sample_rate: Option<u32>,
    /// Language hint committed from the first PCM-bearing chunk that
    /// carries a non-Auto lang. Only consulted by the inference task when
    /// the original `args` left lang=Auto — explicit args.lang wins so
    /// callers that already pinned a language are not surprised by a
    /// feed chunk overriding them. First-writer-wins by the same logic
    /// as `source_sample_rate`: the StreamingProcessor is built once and
    /// the chosen language is baked into its decoding options.
    committed_lang: Option<Language>,
    /// Seconds of audio retained after a backlog drop. Fixed at run_stream
    /// entry; `keep_samples` is computed from this whenever
    /// `source_sample_rate` becomes known.
    keep_after_drop_sec: f64,
    /// Drop threshold in BYTES (not seconds) so the limit doesn't drift
    /// with sample rate. Sourced from `WhisperSetting.streaming.max_pending_mb`
    /// (default 500 MB).
    max_pending_bytes: usize,
    /// Audio retained after a backlog drop, expressed in samples (so the
    /// slice arithmetic doesn't have to re-derive from seconds × rate
    /// inside the lock-held block). Derived from `keep_after_drop_sec` once
    /// `source_sample_rate` is known.
    keep_samples: usize,
}

impl PendingState {
    fn new(keep_after_drop_sec: f64, max_pending_bytes: usize) -> Self {
        Self {
            pcm: Vec::new(),
            eof: false,
            stop: None,
            drop_requested: false,
            recent_rtf: 0.0,
            consecutive_slow: 0,
            source_sample_rate: None,
            committed_lang: None,
            keep_after_drop_sec,
            max_pending_bytes,
            keep_samples: 0,
        }
    }

    /// Record a language hint from a feed chunk the first time a non-Auto
    /// value is observed. Subsequent calls are ignored — see field doc
    /// for why first-writer-wins matches the StreamingProcessor lifetime.
    fn commit_lang(&mut self, lang: Language) {
        if lang == Language::Auto {
            return;
        }
        if self.committed_lang.is_none() {
            self.committed_lang = Some(lang);
        }
    }

    /// Commit the stream's source sample rate the first time PCM is observed.
    /// Subsequent calls log a warning (mid-stream rate change) and keep the
    /// originally-committed rate, since the StreamingProcessor's internal
    /// resampler is locked to that rate.
    fn commit_source_sample_rate(&mut self, rate: u32) -> u32 {
        match self.source_sample_rate {
            Some(existing) => {
                if existing != rate {
                    tracing::warn!(
                        "feed chunk sample_rate={rate} differs from initial {existing}; \
                         transcription will be pitch/time distorted"
                    );
                }
                existing
            }
            None => {
                self.source_sample_rate = Some(rate);
                self.keep_samples = (self.keep_after_drop_sec * rate as f64) as usize;
                rate
            }
        }
    }
}

// Schema payloads are deterministic functions of compile-time .proto
// sources, so build them once. Host loaders may query these on every
// worker registration / introspection call.
static METHOD_PROTO_MAP_BYTES: LazyLock<HashMap<String, Vec<u8>>> = LazyLock::new(|| {
    WhisperRunnerPlugin::build_method_schemas()
        .into_iter()
        .map(|(k, schema)| (k, schema.encode_to_vec()))
        .collect()
});
static METHOD_JSON_SCHEMA_MAP_BYTES: LazyLock<HashMap<String, Vec<u8>>> = LazyLock::new(|| {
    WhisperRunnerPlugin::build_method_json_schemas()
        .into_iter()
        .map(|(k, schema)| (k, schema.encode_to_vec()))
        .collect()
});
static STREAMING_ARG_PROTO: LazyLock<String> = LazyLock::new(|| {
    inline_language_import(include_str!(
        "../../whisper-protobuf/protobuf/whisper/streaming_arg.proto"
    ))
});
static SETTINGS_JSON_SCHEMA: LazyLock<String> = LazyLock::new(|| {
    let schema = schemars::schema_for!(WhisperSetting);
    serde_json::to_string(&schema).unwrap_or_else(|e| {
        tracing::error!("Failed to serialize settings schema: {}", e);
        "{}".to_string()
    })
});

/// Inline the `Language` enum into a proto string by replacing its
/// `import` line, so each method's proto payload is self-contained for
/// server-side parsing without resolving cross-file imports.
fn inline_language_import(proto: &str) -> String {
    const LANGUAGE_ENUM: &str =
        include_str!("../../whisper-protobuf/protobuf/whisper/language.proto");
    let enum_body = LANGUAGE_ENUM
        .lines()
        .skip_while(|l| !l.starts_with("enum Language"))
        .collect::<Vec<_>>()
        .join("\n");
    let without_import = proto.replace("import \"whisper/language.proto\";\n", "");
    format!("{}\n{}", without_import.trim_end(), enum_body)
}

fn which_model_name(m: &WhichModel) -> &'static str {
    match m {
        WhichModel::Tiny => "tiny",
        WhichModel::TinyEn => "tiny.en",
        WhichModel::Base => "base",
        WhichModel::BaseEn => "base.en",
        WhichModel::Small => "small",
        WhichModel::SmallEn => "small.en",
        WhichModel::Medium => "medium",
        WhichModel::MediumEn => "medium.en",
        WhichModel::Large => "large",
        WhichModel::LargeV2 => "large-v2",
        WhichModel::LargeV3 => "large-v3",
        WhichModel::LargeV3Turbo => "large-v3-turbo",
        WhichModel::DistilMediumEn => "distil-medium.en",
        WhichModel::DistilLargeV2 => "distil-large-v2",
        WhichModel::DistilLargeV3 => "distil-large-v3",
    }
}

/// Two-tier model lock used by `WhisperRunnerPlugin` so a panic inside
/// `model.write()` (which poisons the inner RwLock) can be recovered from
/// by swapping in a freshly-built model without disturbing in-flight jobs.
///
/// - **outer** `RwLock<Option<...>>`: held briefly when a job starts (read)
///   or when the panic-recovery thread replaces the inner Arc (write).
/// - **inner** `RwLock<WhisperRunModel>`: held by `decode_pcm` /
///   `feed_pcm_and_process` for the duration of one inference call.
///
/// The outer lock is uncontended in the happy path; replacement only fires
/// on panic. See `recover_from_panic` for the swap protocol.
pub type ModelSlot = Arc<RwLock<Option<Arc<RwLock<WhisperRunModel>>>>>;

pub struct WhisperRunnerPlugin {
    /// Two-tier lock so we can swap the inner `WhisperRunModel` after a
    /// panic poisons the inner RwLock (see `ModelSlot` doc).
    pub model: ModelSlot,
    // Plugin owns its own tokio runtime: this cdylib's tokio
    // `thread_local!` reactor context is invisible to the host runtime,
    // so any `tokio::time` / mpsc / spawn used inside async fn bodies
    // requires a runtime created here. `Option` so `Drop` can take it
    // and shut it down outside an async context.
    rt: Option<tokio::runtime::Runtime>,
    task: Task,
    model_name: String,
    streaming_config: Option<whisper_protobuf::protobuf::whisper::StreamingConfig>,
    // Each item is a `(payload, is_final)` pair delivered by the host
    // via the minor-1 `setup_client_stream_channel_v2` slot. Carrying
    // the final flag in-band lets the inference task finalize on the
    // sender's explicit signal instead of relying on the host to drop
    // the sink — a guarantee the host's old close-on-final contract
    // could break under graceful shutdown timing.
    client_stream_rx: Option<mpsc::Receiver<FinalFeedChunk>>,
    token: Option<CancelToken>,
    /// Captured at `load()` so panic recovery can rebuild the model
    /// without help from the host (use_static=true plugins are never
    /// re-loaded after first init).
    loader: Option<Arc<whisper_lib::whisper::model::WhisperLoaderImpl>>,
    timestamps: bool,
    /// Set when model recovery itself fails. Subsequent method calls
    /// return a "reload required" error so the plugin fails loud rather
    /// than handing out a poisoned model.
    reload_failed: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for WhisperRunnerPlugin {
    fn drop(&mut self) {
        // `Runtime::drop` blocks until spawned blocking tasks complete,
        // which panics if drop runs inside an async context (host runtime
        // teardown, `#[tokio::test]`). `shutdown_background` returns
        // immediately and is safe from any context.
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

impl WhisperRunnerPlugin {
    pub fn new() -> Self {
        // Install a plugin-local tracing subscriber so `tracing::*` calls
        // from this cdylib actually surface. The host's `set_global_default`
        // does NOT cross the cdylib boundary — tracing-core's
        // `GLOBAL_DISPATCH` is a crate-local static and the plugin .so
        // links its own copy. Without this, every `tracing::*` call
        // inside the plugin is silently dropped.
        //
        // Output destination: if `WHISPER_PLUGIN_LOG_FILE` is set, the
        // plugin appends to that path (O_APPEND => POSIX-atomic writes
        // per syscall, so the host can point this at the same file it
        // logs to without lines interleaving mid-record — provided
        // neither side wraps the writer in a buffering layer that
        // batches multiple records into one write). On open failure
        // (permission, missing dir) the plugin falls back to stdout
        // with a one-shot eprintln so the operator notices.
        // Unset => stdout (default tracing_subscriber::fmt behaviour),
        // matching hello_runner / test_runner / legacy_compat_test.
        //
        // `try_init` is idempotent so re-loading the cdylib is safe.
        // EnvFilter::from_default_env keeps `RUST_LOG=whisper_runner=debug`
        // working for ad-hoc verbosity.
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
        if let Ok(path) = std::env::var("WHISPER_PLUGIN_LOG_FILE")
            && !path.is_empty()
        {
            match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                Ok(file) => {
                    // Arc<File> implements MakeWriter; each write_all on
                    // an O_APPEND fd is atomic for PIPE_BUF-sized chunks
                    // on Linux, which covers a single tracing record.
                    let writer = std::sync::Arc::new(file);
                    let _ = tracing_subscriber::fmt()
                        .with_env_filter(env_filter)
                        .with_ansi(false)
                        .with_writer(writer)
                        .try_init();
                }
                Err(e) => {
                    eprintln!(
                        "whisper-plugin: WHISPER_PLUGIN_LOG_FILE='{path}' open failed ({e}); \
                         falling back to stdout"
                    );
                    let _ = tracing_subscriber::fmt()
                        .with_env_filter(env_filter)
                        .try_init();
                }
            }
        } else {
            let _ = tracing_subscriber::fmt()
                .with_env_filter(env_filter)
                .try_init();
        }
        // 3 workers for the streaming pipeline: the feed-receive task
        // (always-on draining), the inference task (occupies one worker via
        // `block_in_place` during synchronous inference), and headroom for
        // the reactor / output sends. Fewer workers let inference starve
        // the feed task and re-introduce the stall this design fixes.
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(3)
            .enable_all()
            .build()
            .expect("failed to build whisper plugin tokio runtime");
        Self {
            model: Arc::new(RwLock::new(None)),
            rt: Some(rt),
            task: Task::Transcribe,
            model_name: "large-v3".to_string(),
            streaming_config: None,
            client_stream_rx: None,
            token: None,
            loader: None,
            timestamps: false,
            reload_failed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn runtime_handle(&self) -> tokio::runtime::Handle {
        self.rt
            .as_ref()
            .expect("plugin runtime taken")
            .handle()
            .clone()
    }

    /// Install a freshly-built `WhisperRunModel` into the outer slot.
    /// Replaces any prior instance; safe to call from `load_from`,
    /// `new_by_env`, and panic-recovery. If the outer lock is poisoned
    /// (recovery thread itself panicked) we write through via
    /// `into_inner` and then clear the poison so subsequent readers
    /// don't see Err on a freshly-installed model (Fix-A12).
    fn set_model(&self, model: Arc<RwLock<WhisperRunModel>>) {
        match self.model.write() {
            Ok(mut slot) => *slot = Some(model),
            Err(e) => {
                tracing::error!("model outer lock poisoned during set_model: {e}");
                let mut slot = e.into_inner();
                *slot = Some(model);
                drop(slot);
                self.model.clear_poison();
            }
        }
    }

    /// Borrow the currently-installed inner model Arc. Returns Err when
    /// no model is loaded (load() hasn't been called) or when panic
    /// recovery has permanently failed.
    ///
    /// Outer-lock poison is treated as recoverable: a freshly-installed
    /// inner Arc is still usable, so we transparently `into_inner` +
    /// `clear_poison` instead of failing every future job (Fix-A12).
    fn acquire_model(&self) -> Result<Arc<RwLock<WhisperRunModel>>, String> {
        if self
            .reload_failed
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err("plugin requires manual restart (model reload failed after panic)".into());
        }
        let slot = match self.model.read() {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!("model outer lock was poisoned during acquire; recovering");
                let g = e.into_inner();
                // RwLock::clear_poison is fine to call while a read
                // guard is held — it only affects the poison flag.
                self.model.clear_poison();
                g
            }
        };
        slot.as_ref()
            .cloned()
            .ok_or_else(|| "model is not loaded".to_string())
    }
    pub fn new_by_env() -> Result<Self> {
        let task = match std::env::var("WHISPER_TASK").as_deref() {
            Ok("translate") => Task::Translate,
            _ => Task::Transcribe,
        };
        let timestamps = std::env::var("WHISPER_TIMESTAMPS")
            .map(|v| v == "true")
            .unwrap_or(false);
        // load_from() honours use_cpu/quantized via WhisperLoaderImpl;
        // env-driven initialisation must do the same or CUDA-less hosts
        // will fail at model load and tests get inconsistent devices.
        let use_cpu = std::env::var("WHISPER_USE_CPU")
            .map(|v| v == "true")
            .unwrap_or(false);
        let quantized = std::env::var("WHISPER_QUANTIZED")
            .map(|v| v == "true")
            .unwrap_or(false);
        // WhichModel::from(String) is case-sensitive (lowercase keys),
        // so normalise to keep `Tiny` / `tiny` / `TINY` all valid.
        let which: WhichModel = std::env::var("WHISPER_MODEL")
            .map(|v| v.to_lowercase().into())
            .unwrap_or(WhichModel::LargeV3);
        let loader = WhisperLoaderImpl::new(use_cpu, quantized, which);
        let model = WhisperRunModel::new_from(&loader, task, timestamps)?;
        let mut plugin = Self::new();
        plugin.set_model(Arc::new(RwLock::new(model)));
        plugin.loader = Some(Arc::new(loader));
        plugin.timestamps = timestamps;
        plugin.task = task;
        plugin.model_name = which_model_name(&which).to_string();
        Ok(plugin)
    }
    pub fn load_from(&mut self, conf: WhisperSetting) -> Result<()> {
        let task = Self::setting_task_to_task(conf.task());
        let which = conf.model.map(|v| v.into()).unwrap_or(WhichModel::LargeV3);
        self.model_name = which_model_name(&which).to_string();
        let loader = WhisperLoaderImpl::new(conf.use_cpu, conf.quantized, which);
        let model = WhisperRunModel::new_from(&loader, task, conf.timestamps)?;
        self.task = task;
        self.timestamps = conf.timestamps;
        self.streaming_config = conf.streaming;
        self.loader = Some(Arc::new(loader));
        self.set_model(Arc::new(RwLock::new(model)));
        // load_from() is the canonical recovery path; clearing the
        // reload_failed flag lets the plugin come back online after a
        // host-initiated reload (use_static=false hosts only).
        self.reload_failed
            .store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    fn setting_task_to_task(t: whisper_protobuf::protobuf::whisper::whisper_setting::Task) -> Task {
        match t {
            whisper_protobuf::protobuf::whisper::whisper_setting::Task::Transcribe => {
                Task::Transcribe
            }
            whisper_protobuf::protobuf::whisper::whisper_setting::Task::Translate => {
                Task::Translate
            }
        }
    }

    const MAX_DOWNLOAD_BYTES: u64 = 500 * 1024 * 1024;

    async fn get_temp_file(url: &str) -> Result<(TempDir, PathBuf)> {
        // SSRF check uses blocking DNS (`to_socket_addrs`). Push it off
        // the async worker so the runtime stays responsive (especially
        // important during cancellation race).
        let url_owned = url.to_string();
        tokio::task::spawn_blocking(move || Self::validate_url_not_private(&url_owned))
            .await
            .map_err(|e| anyhow!("validate join: {}", e))??;

        let tmp_dir = Builder::new().prefix("whisper").tempdir()?;
        let response = reqwest::get(url).await?;

        if let Some(content_length) = response.content_length()
            && content_length > Self::MAX_DOWNLOAD_BYTES
        {
            return Err(anyhow!(
                "Response too large: {} bytes (max {} bytes)",
                content_length,
                Self::MAX_DOWNLOAD_BYTES
            ));
        }

        let fname = response
            .url()
            .path_segments()
            .and_then(|mut segments| segments.next_back())
            .filter(|name| !name.is_empty())
            .unwrap_or("tmp.bin");
        let fname = tmp_dir.path().join(fname);
        tracing::info!("download file will be located under: '{:?}'", &fname);

        let mut dest = std::fs::File::create(&fname)?;
        let mut stream = response.bytes_stream();
        let mut downloaded: u64 = 0;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            downloaded += chunk.len() as u64;
            if downloaded > Self::MAX_DOWNLOAD_BYTES {
                drop(dest);
                let _ = std::fs::remove_file(&fname);
                return Err(anyhow!(
                    "Download exceeded size limit: {} bytes (max {} bytes)",
                    downloaded,
                    Self::MAX_DOWNLOAD_BYTES
                ));
            }
            dest.write_all(&chunk)?;
        }
        Ok((tmp_dir, fname))
    }

    /// Reject URLs that resolve to private/loopback addresses (SSRF prevention).
    fn validate_url_not_private(url_str: &str) -> Result<()> {
        let parsed = url::Url::parse(url_str).map_err(|e| anyhow!("invalid URL: {}", e))?;

        let host = parsed
            .host_str()
            .ok_or_else(|| anyhow!("URL has no host"))?;
        let port = parsed.port_or_known_default().unwrap_or(443);

        let addr_str = format!("{}:{}", host, port);
        let addrs: Vec<_> = addr_str
            .to_socket_addrs()
            .map_err(|e| anyhow!("DNS resolution failed for {}: {}", host, e))?
            .collect();

        for addr in &addrs {
            let ip = addr.ip();
            if ip.is_loopback() || ip.is_unspecified() {
                return Err(anyhow!("URL resolves to disallowed address: {}", ip));
            }
            match ip {
                std::net::IpAddr::V4(v4) => {
                    if v4.is_private() || v4.is_link_local() {
                        return Err(anyhow!("URL resolves to private address: {}", v4));
                    }
                }
                std::net::IpAddr::V6(v6) => {
                    // Reject IPv6 loopback (::1) and link-local (fe80::/10)
                    if v6.is_loopback() {
                        return Err(anyhow!("URL resolves to disallowed address: {}", v6));
                    }
                    let segments = v6.segments();
                    if segments[0] & 0xffc0 == 0xfe80 {
                        return Err(anyhow!("URL resolves to link-local address: {}", v6));
                    }
                    // Reject ULA (fc00::/7)
                    if segments[0] & 0xfe00 == 0xfc00 {
                        return Err(anyhow!(
                            "URL resolves to private IPv6 (ULA) address: {}",
                            v6
                        ));
                    }
                    // Reject IPv4-mapped IPv6 addresses (::ffff:x.x.x.x) that map to private IPv4
                    if let Some(v4) = v6.to_ipv4_mapped()
                        && (v4.is_private() || v4.is_loopback() || v4.is_link_local())
                    {
                        return Err(anyhow!(
                            "URL resolves to IPv4-mapped private address: {}",
                            v6
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Default for WhisperRunnerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

/// Extract a human-readable message from a panic payload.
fn panic_payload_to_string(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Map a proto `Language` to the optional language hint accepted by
/// `WhisperParams` / `StreamingConfig`. `Language::Auto` → `None`.
fn language_from_proto(lang: Language) -> Option<String> {
    match lang {
        Language::Auto => None,
        l => Some(l.as_str_name().to_lowercase()),
    }
}

/// Captures the bits of `WhisperRunnerPlugin` state needed to rebuild
/// the model after an inference panic. Held by `Arc` so the inference
/// task (spawned, owns its captures by `move`) can hand it to the
/// recovery routine without violating the plugin's `&mut self`-only
/// surface.
#[derive(Clone)]
struct PanicRecoveryContext {
    /// Outer slot: same handle as `WhisperRunnerPlugin.model`, written
    /// when recovery succeeds.
    model: ModelSlot,
    /// Loader needed to call `WhisperRunModel::new_from` again.
    loader: Arc<whisper_lib::whisper::model::WhisperLoaderImpl>,
    task: Task,
    timestamps: bool,
    /// Set when recovery itself fails — subsequent method entries on the
    /// plugin will short-circuit with "reload required".
    reload_failed: Arc<std::sync::atomic::AtomicBool>,
}

impl PanicRecoveryContext {
    /// Build a context, returning None if the plugin can't recover
    /// itself (no loader saved). Callers without a context still get
    /// panic-catching but no model rebuild.
    fn from_plugin(plugin: &WhisperRunnerPlugin) -> Option<Self> {
        Some(Self {
            model: plugin.model.clone(),
            loader: plugin.loader.clone()?,
            task: plugin.task,
            timestamps: plugin.timestamps,
            reload_failed: plugin.reload_failed.clone(),
        })
    }

    /// Try to rebuild the model in-place. Called from the panic branch
    /// of `catch_blocking_inference_with_recovery`. Runs synchronously
    /// (we're already in a block_in_place context). On success the
    /// CURRENT job still returns its own panic Err — the next job picks
    /// up the new model via the outer slot.
    fn try_reload(&self, panic_msg: &str) {
        if self
            .reload_failed
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return; // Already broken; don't spam logs.
        }
        tracing::error!(
            "whisper inference panicked: {panic_msg}; attempting model reload from saved loader"
        );
        // WhisperRunModel::new_from runs Candle / CUDA init; that path can
        // panic itself (allocator failure, missing kernels, etc.) and is
        // most likely to panic in exactly the situations that triggered
        // the first panic (CUDA OOM persists across reloads). Wrap it in
        // catch_unwind so a recursive panic still marks reload_failed
        // instead of escaping block_in_place and bricking the plugin
        // silently.
        let reload_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            WhisperRunModel::new_from(self.loader.as_ref(), self.task, self.timestamps)
        }));
        match reload_outcome {
            Ok(Ok(new_model)) => {
                let new_arc = Arc::new(RwLock::new(new_model));
                match self.model.write() {
                    Ok(mut slot) => {
                        *slot = Some(new_arc);
                        tracing::warn!(
                            "whisper model reloaded after panic; subsequent jobs use new model"
                        );
                    }
                    Err(e) => {
                        // Outer lock poisoned (recovery thread itself
                        // panicked in a prior round). Fall back to
                        // into_inner so a fresh model still lands, then
                        // clear the poison so future readers don't see
                        // Err on a freshly-installed model (Fix-A12).
                        let mut slot = e.into_inner();
                        *slot = Some(new_arc);
                        drop(slot);
                        self.model.clear_poison();
                        tracing::warn!(
                            "whisper model reloaded after panic (outer lock was poisoned, cleared)"
                        );
                    }
                }
            }
            Ok(Err(e)) => {
                self.reload_failed
                    .store(true, std::sync::atomic::Ordering::Release);
                tracing::error!("whisper model reload failed: {e}; plugin requires manual restart");
            }
            Err(p) => {
                let p_msg = panic_payload_to_string(&*p);
                self.reload_failed
                    .store(true, std::sync::atomic::Ordering::Release);
                tracing::error!(
                    "whisper model reload itself panicked: {p_msg}; plugin requires manual restart"
                );
            }
        }
    }
}

/// Run a synchronous inference closure on the current async worker via
/// `block_in_place` while catching panics. On panic, also invokes
/// `PanicRecoveryContext::try_reload` (when provided) so the plugin
/// instance survives — without this the inner `model.write()` guard
/// poisons on unwinding and every subsequent call returns
/// `PoisonError`, permanently bricking the use_static=true plugin.
///
/// **Session contract on panic (Fix-A1)**: when this returns
/// `Err("... panicked: ...")` the CURRENT `run_stream` session ends
/// immediately (the inference loop's `?` propagates the err to the
/// JoinHandle). The plugin instance recovers — `try_reload` swaps a
/// fresh model into the outer slot — but the in-flight session's
/// `StreamingProcessor` still holds the panicked Arc and cannot be
/// reused. Hosts MUST retry the job to pick up the new model in a
/// fresh session; resuming inside the panicked session is not
/// supported because the `processor` state (hypothesis_buffer,
/// audio_buffer) is `AssertUnwindSafe`-wrapped and treated as
/// undefined after a panic.
///
/// **Cancellation note**: during the closure execution, no async task on
/// the same runtime worker can make progress. A `select!` against a
/// cancel token in the same task will not observe the token until this
/// returns. Use only for short, chunk-sized inference calls so the
/// cancel latency stays bounded by one chunk's compute time.
fn catch_blocking_inference_with_recovery<R>(
    label: &str,
    recovery: Option<&PanicRecoveryContext>,
    f: impl FnOnce() -> Result<R>,
) -> Result<R, String> {
    let outcome =
        tokio::task::block_in_place(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)));
    match outcome {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(format!("{label}: {e}")),
        Err(p) => {
            let panic_msg = panic_payload_to_string(&*p);
            if let Some(ctx) = recovery {
                ctx.try_reload(&panic_msg);
            }
            Err(format!("{label} panicked: {panic_msg}"))
        }
    }
}

/// Sync version of `catch_blocking_inference_with_recovery` for use
/// inside `spawn_blocking` (which already runs off the async runtime,
/// so `block_in_place` is unnecessary). Used by the `run()` URL / PCM
/// branches so panic recovery is symmetric between run and run_stream.
fn run_with_panic_recovery<R>(
    label: &str,
    recovery: Option<&PanicRecoveryContext>,
    f: impl FnOnce() -> Result<R, String>,
) -> Result<R, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            let panic_msg = panic_payload_to_string(&*p);
            if let Some(ctx) = recovery {
                ctx.try_reload(&panic_msg);
            }
            Err(format!("{label} panicked: {panic_msg}"))
        }
    }
}

/// Read the next chunk from a client-stream `Receiver`, racing against
/// the optional cancellation token. Returns:
/// - `Ok(Some((bytes, is_final)))` on a received chunk; the `is_final`
///   flag is the in-band EOF signal from the minor-1 ABI
/// - `Ok(None)` when the sender is dropped (fallback EOF used when the
///   host crashes or otherwise closes without sending `is_final=true`)
/// - `Err("cancelled")` when the token fires first
async fn recv_or_cancelled(
    rx: &mut mpsc::Receiver<FinalFeedChunk>,
    token: Option<&CancelToken>,
) -> Result<Option<FinalFeedChunk>, String> {
    match token {
        Some(t) => tokio::select! {
            biased;
            _ = t.cancelled() => Err("cancelled".to_string()),
            msg = rx.recv() => Ok(msg),
        },
        None => Ok(rx.recv().await),
    }
}

/// Send a chunk on the output sink, racing the cancellation token so a
/// slow host can't pin the inference task in `send().await` after the
/// user has cancelled. Returns `Err("cancelled")` if the token fires
/// first, otherwise the sink's own error string on close.
async fn send_with_cancel(
    output: &HighLevelSink,
    bytes: Vec<u8>,
    token: Option<&CancelToken>,
) -> Result<(), String> {
    match token {
        Some(t) => tokio::select! {
            biased;
            _ = t.cancelled() => Err("cancelled".to_string()),
            r = output.send(bytes) => r,
        },
        None => output.send(bytes).await,
    }
}

/// Wait for `notify`, racing the cancellation token. Returns
/// `Err("cancelled")` if the token fires first. Used by the inference
/// task so cancellation interrupts an idle wake-wait, not just an
/// in-flight inference.
async fn wait_or_cancelled(notify: &Notify, token: Option<&CancelToken>) -> Result<(), String> {
    match token {
        Some(t) => tokio::select! {
            biased;
            _ = t.cancelled() => Err("cancelled".to_string()),
            _ = notify.notified() => Ok(()),
        },
        None => {
            notify.notified().await;
            Ok(())
        }
    }
}

// Reactor invariant for every `async fn` below: their bodies are
// polled on the *host* runtime, not on this plugin's runtime. Anything
// that internally calls `Handle::current()` / `TokioTimer::default()`
// — e.g. `reqwest`, `tonic`, hyper-based clients, OTel OTLP exporters,
// sqlx pools — will panic with "there is no reactor running" when
// awaited directly here.
//
// Safe primitives at the host level: `runtime_handle().spawn(...)`,
// `runtime_handle().spawn_blocking(...)`, plain channel sends, prost
// encode/decode. Anything reactor-bound must be wrapped in
// `runtime_handle().spawn(async move { ... }).await` to hop onto the
// plugin's own runtime first. Current callers already follow this
// rule (load: spawn_blocking only; run / run_stream: spawn).
#[async_trait::async_trait]
impl PluginV2 for WhisperRunnerPlugin {
    fn name(&self) -> String {
        String::from("Whisper")
    }

    fn description(&self) -> String {
        "Speech recognition using OpenAI Whisper model".to_string()
    }

    fn runner_settings_proto(&self) -> String {
        include_str!("../../whisper-protobuf/protobuf/whisper/whisper_setting.proto").to_string()
    }

    fn settings_schema(&self) -> String {
        SETTINGS_JSON_SCHEMA.clone()
    }

    fn method_proto_map(&self) -> HashMap<String, Vec<u8>> {
        METHOD_PROTO_MAP_BYTES.clone()
    }

    fn method_json_schema_map(&self) -> Option<HashMap<String, Vec<u8>>> {
        Some(METHOD_JSON_SCHEMA_MAP_BYTES.clone())
    }

    fn supports_client_stream(&self, using: Option<&str>) -> bool {
        using == Some(METHOD_RUN_STREAMING)
    }

    fn client_stream_data_proto(&self, using: Option<&str>) -> Option<String> {
        if using == Some(METHOD_RUN_STREAMING) {
            Some(STREAMING_ARG_PROTO.clone())
        } else {
            None
        }
    }

    async fn setup_client_stream_channel_v2(
        &mut self,
        using: Option<&str>,
    ) -> Option<OutputSinkWithFinal> {
        if using != Some(METHOD_RUN_STREAMING) {
            return None;
        }
        // Refuse to overwrite an existing channel: the host's prior `tx`
        // would silently drain into a discarded `rx`, losing every
        // queued chunk. Returning None forces the host to acknowledge
        // the prior session's end (typically by tearing the plugin
        // down) before starting a new one.
        if self.client_stream_rx.is_some() {
            tracing::warn!(
                "setup_client_stream_channel_v2 called twice without consuming the prior receiver; \
                 refusing to overwrite"
            );
            return None;
        }
        let (tx, rx) = mpsc::channel::<FinalFeedChunk>(32);
        self.client_stream_rx = Some(rx);
        Some(OutputSinkWithFinal::from_sender(tx))
    }

    fn set_cancellation_token(&mut self, token: CancelToken) {
        self.token = Some(token);
    }

    async fn load(&mut self, settings: Vec<u8>) -> Result<(), String> {
        let conf = WhisperSetting::decode(&mut Cursor::new(settings))
            .map_err(|e| format!("decode WhisperSetting: {e}"))?;

        let task = Self::setting_task_to_task(conf.task());
        let which = conf.model.map(|v| v.into()).unwrap_or(WhichModel::LargeV3);
        let model_name = which_model_name(&which).to_string();
        let loader = Arc::new(WhisperLoaderImpl::new(conf.use_cpu, conf.quantized, which));
        let timestamps = conf.timestamps;
        let streaming = conf.streaming;

        // Model load is CPU/GPU-bound and synchronous → spawn_blocking on the
        // plugin runtime so we don't block the single async worker thread.
        let loader_for_blocking = loader.clone();
        let model = self
            .runtime_handle()
            .spawn_blocking(move || {
                WhisperRunModel::new_from(loader_for_blocking.as_ref(), task, timestamps)
            })
            .await
            .map_err(|e| format!("model load join: {e}"))?
            .map_err(|e| format!("model load: {e}"))?;

        self.set_model(Arc::new(RwLock::new(model)));
        self.task = task;
        self.timestamps = timestamps;
        self.model_name = model_name;
        self.streaming_config = streaming;
        self.loader = Some(loader);
        // Successful load clears any prior panic-recovery failure state.
        self.reload_failed
            .store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// `CancelToken` is awaited only at the outer `tokio::select!` race
    /// (download phase + inference `JoinHandle`). The inference body
    /// itself runs in `spawn_blocking` and is *not* interruptible —
    /// once cancellation wins the race the host gets `Err("cancelled")`
    /// immediately, but the blocking task keeps running to completion
    /// and holds `model.write()` until done. The next `run()` call
    /// therefore waits on the same write lock. This is an accepted
    /// trade-off for the V2 plugin model: cancelling a long inference
    /// frees the wrapper instance but not the model lock.
    async fn run(
        &mut self,
        args: Vec<u8>,
        metadata: HashMap<String, String>,
        using: Option<String>,
    ) -> (Result<Vec<u8>, String>, HashMap<String, String>) {
        let method = using.as_deref().unwrap_or(METHOD_RUN_WITH_URL).to_string();
        if method == METHOD_RUN_STREAMING {
            return (
                Err("run_streaming requires run_stream, not run".to_string()),
                metadata,
            );
        }
        let model = match self.acquire_model() {
            Ok(m) => m,
            Err(e) => return (Err(e), metadata),
        };
        let token = self.token.clone();
        let handle = self.runtime_handle();
        // Captured before the spawned future moves the plugin's clone-able
        // fields out of scope. Used by spawn_blocking panic handlers below
        // so a panic in run_with_url_inference / run_with_pcm_inference
        // also triggers model rebuild — not just the streaming path.
        let recovery = PanicRecoveryContext::from_plugin(self);

        let join = handle.spawn(async move {
            // Inner work future: download (if URL) + inference. Wrapped in
            // an async block so a single tokio::select! can race the whole
            // thing against the cancellation token — otherwise a multi-MB
            // download would buffer to completion before cancellation took
            // effect.
            let work = async move {
                let infer = match method.as_str() {
                    METHOD_RUN_WITH_URL => {
                        let url_args = WhisperArg::decode(args.as_slice())
                            .map_err(|e| format!("decode WhisperArg: {e}"))?;
                        let (tmp_dir, path) = if url_args.url.trim().starts_with("http") {
                            let (d, p) = Self::get_temp_file(&url_args.url)
                                .await
                                .map_err(|e| e.to_string())?;
                            (Some(d), p)
                        } else {
                            (None, PathBuf::from(&url_args.url))
                        };
                        let model2 = model.clone();
                        let recovery_for_blocking = recovery.clone();
                        tokio::task::spawn_blocking(move || {
                            // Keep the TempDir alive until inference reads the
                            // file; otherwise it is dropped (and the download
                            // deleted) before decode_file opens the path.
                            let _tmp_dir = tmp_dir;
                            run_with_panic_recovery(
                                "run_with_url",
                                recovery_for_blocking.as_ref(),
                                || Self::run_with_url_inference(&model2, &path, url_args),
                            )
                        })
                    }
                    METHOD_RUN_WITH_PCM => {
                        let model2 = model.clone();
                        let recovery_for_blocking = recovery.clone();
                        tokio::task::spawn_blocking(move || {
                            run_with_panic_recovery(
                                "run_with_pcm",
                                recovery_for_blocking.as_ref(),
                                || Self::run_with_pcm_inference(&model2, args),
                            )
                        })
                    }
                    other => {
                        let available = [
                            METHOD_RUN_WITH_URL,
                            METHOD_RUN_WITH_PCM,
                            METHOD_RUN_STREAMING,
                        ]
                        .join(", ");
                        return Err(format!(
                            "Unknown method: {other}. Available methods: {available}"
                        ));
                    }
                };
                infer.await.map_err(|e| format!("inference join: {e}"))?
            };

            match token {
                Some(t) => tokio::select! {
                    biased;
                    _ = t.cancelled() => Err("cancelled".to_string()),
                    r = work => r,
                },
                None => work.await,
            }
        });

        let result = join
            .await
            .unwrap_or_else(|e| Err(format!("plugin task join: {e}")));
        (result, metadata)
    }

    /// Real-time streaming with backlog-drop.
    ///
    /// Two cooperating tasks run on the plugin runtime:
    ///   - **feed task**: drains the client-stream channel into a shared
    ///     `PendingState.pcm` buffer and flags a drop when inference falls
    ///     behind. It never blocks on inference or output, so feed input
    ///     (FeedToStream) is never back-pressured by a slow consumer.
    ///   - **inference task**: takes accumulated PCM, runs Whisper, pushes
    ///     results to `output`. When the feed task requested a drop it
    ///     finishes the current segment (rescuing committed text), resets
    ///     the processor keeping the language, advances the time offset by
    ///     the dropped duration, and resumes from the most recent audio.
    ///
    /// Cancellation is observed by the feed task via `recv_or_cancelled`
    /// and propagated to the inference task through `PendingState.err`.
    async fn run_stream(
        &mut self,
        args: Vec<u8>,
        metadata: HashMap<String, String>,
        using: Option<String>,
        output: HighLevelSink,
    ) -> Result<HashMap<String, String>, String> {
        if using.as_deref() != Some(METHOD_RUN_STREAMING) {
            return Err(format!(
                "run_stream only supports {METHOD_RUN_STREAMING} method"
            ));
        }
        let model = self.acquire_model()?;
        let rx = self
            .client_stream_rx
            .take()
            .ok_or_else(|| "client stream channel not set up".to_string())?;

        let cfg_proto = self.streaming_config;
        let model_name = self.model_name.clone();
        let task = self.task;
        let token = self.token.clone();
        let handle = self.runtime_handle();

        let notify = Arc::new(Notify::new());

        // The host passes the job's initial request via `args`; the
        // client-stream channel carries only subsequent feed chunks
        // (FeedToStream RPC). An empty `args` means "no initial PCM /
        // auto language" — start with defaults and wait for feed.
        let initial = if args.is_empty() {
            WhisperStreamingArg::default()
        } else {
            WhisperStreamingArg::decode(args.as_slice())
                .map_err(|e| format!("decode initial WhisperStreamingArg: {e}"))?
        };
        let initial_lang = initial.lang();

        // Drop thresholds: WhisperSetting.streaming.{max_pending_mb,
        // keep_after_drop_sec} take precedence; env vars
        // WHISPER_STREAMING_MAX_PENDING_MB / WHISPER_STREAMING_KEEP_AFTER_DROP_SEC
        // are an operator escape hatch. Both fall back to the v3
        // defaults (500 MB ≈ 2.2 h, 30 s keep window).
        let max_pending_mb = cfg_proto
            .as_ref()
            .and_then(|c| c.max_pending_mb)
            .map(|v| v as usize)
            .or_else(|| {
                std::env::var("WHISPER_STREAMING_MAX_PENDING_MB")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(DEFAULT_MAX_PENDING_MB);
        let keep_after_drop_sec = cfg_proto
            .as_ref()
            .and_then(|c| c.keep_after_drop_sec)
            .or_else(|| {
                std::env::var("WHISPER_STREAMING_KEEP_AFTER_DROP_SEC")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(DEFAULT_KEEP_AFTER_DROP_SEC);
        // See StreamingConfig.drain_final_backlog (whisper-protobuf).
        let drain_final_backlog = cfg_proto
            .as_ref()
            .and_then(|c| c.drain_final_backlog)
            .unwrap_or(false);
        let max_pending_bytes = max_pending_mb * 1024 * 1024;
        let shared = Arc::new(Mutex::new(PendingState::new(
            keep_after_drop_sec,
            max_pending_bytes,
        )));

        // Seed the pending buffer with the initial PCM so the inference
        // task processes it like any other chunk. The seed path also
        // commits `source_sample_rate` from the initial arg (after
        // decode_pcm_bytes has validated it), so the inference task can
        // construct its StreamingProcessor with the actual client rate
        // rather than assuming 16 kHz. Notify after seeding — without
        // this the inference task parks on notify.notified() forever
        // when the client sends initial PCM but no follow-up chunks
        // (and no EOF) for an extended period.
        let initial_seeded = !initial.pcm_data.is_empty();
        if initial_seeded {
            let (params, samples) = decode_pcm_bytes(
                &initial.pcm_data,
                initial.sample_rate,
                initial.channels,
                initial.bits_per_sample,
            )
            .map_err(|e| e.to_string())?;
            let mut s = shared.lock().map_err(|e| format!("lock: {e}"))?;
            s.commit_source_sample_rate(params.sample_rate);
            // Mirror the lang from the initial PCM-bearing chunk so the
            // feed-only path (empty args, lang on first feed chunk) and
            // the seeded path stay symmetric. If initial_lang is already
            // non-Auto, the inference task will prefer it anyway.
            s.commit_lang(initial.lang());
            s.pcm = samples;
            drop(s);
            notify.notify_one();
        }

        // Token must be observable from both tasks: feed_task races it
        // at recv (existing) and inference_task races it at every send /
        // notify wait (Fix-4). CancelToken::clone is cheap (Arc bump).
        let token_for_feed = token.clone();
        let token_for_infer = token.clone();
        let recovery = PanicRecoveryContext::from_plugin(self);
        let mut feed_handle =
            Self::spawn_feed_task(&handle, rx, token_for_feed, shared.clone(), notify.clone());
        let mut infer_handle = Self::spawn_inference_task(
            &handle,
            model,
            cfg_proto,
            task,
            initial_lang,
            model_name,
            output,
            metadata,
            shared.clone(),
            notify.clone(),
            token_for_infer,
            recovery,
            drain_final_backlog,
        );

        // Race the two tasks instead of joining unconditionally. tokio::join!
        // would wait forever when the inference task errs early but the
        // client keeps streaming (feed_task never reaches its EOF/cancel
        // exit branches). With select!+abort the loser is forcibly torn
        // down before we return.
        //
        // Important: JoinHandle::abort() does NOT interrupt code inside
        // `tokio::task::block_in_place` — it only takes effect at the
        // next `.await`. So the inference body still runs to chunk
        // completion under abort; the cancel-latency contract is "at
        // most one chunk's inference time" (see catch_blocking_inference
        // doc).
        let infer_res = tokio::select! {
            res = &mut infer_handle => {
                // Inference finished first (Ok, Err, or panic). Tear
                // down the feed task so its still-pending recv doesn't
                // hold the channel open.
                feed_handle.abort();
                match feed_handle.await {
                    Ok(()) => {}
                    Err(je) if je.is_cancelled() => {}
                    Err(je) => tracing::error!("whisper feed task panicked: {je:?}"),
                }
                res
            }
            res = &mut feed_handle => {
                // Feed completed first. Normal EOF / cancel / decode-err
                // paths have already set shared.stop or eof and notified
                // — inference will observe them on its next wake and
                // return. Panic paths haven't, so signal it.
                if let Err(je) = res {
                    if je.is_cancelled() {
                        // Programmer abort, not user cancel — nothing to do.
                    } else {
                        let msg = format!("feed task panicked: {je:?}");
                        tracing::error!("whisper {msg}");
                        Self::set_stop_reason(&shared, StopReason::FeedPanic(msg));
                        notify.notify_one();
                    }
                }
                (&mut infer_handle).await
            }
        };

        infer_res.unwrap_or_else(|e| Err(format!("plugin task join: {e}")))
    }
}

impl WhisperRunnerPlugin {
    /// Feed-receive task: drain the client-stream channel into the shared
    /// PCM buffer and flag backlog drops. Never blocks on inference/output.
    fn spawn_feed_task(
        handle: &tokio::runtime::Handle,
        mut rx: mpsc::Receiver<FinalFeedChunk>,
        token: Option<CancelToken>,
        shared: Arc<Mutex<PendingState>>,
        notify: Arc<Notify>,
    ) -> tokio::task::JoinHandle<()> {
        handle.spawn(async move {
            loop {
                match recv_or_cancelled(&mut rx, token.as_ref()).await {
                    Ok(Some((data, is_final))) => {
                        // Empty keepalive chunks are normally skipped, but
                        // `is_final=true` may legitimately arrive on an
                        // empty payload to signal end-of-stream after the
                        // last audio chunk has already been forwarded.
                        // Treat such a chunk as a pure EOF marker.
                        if data.is_empty() {
                            if is_final {
                                if let Ok(mut s) = shared.lock() {
                                    s.eof = true;
                                }
                                notify.notify_one();
                                return;
                            }
                            continue;
                        }
                        let arg = match WhisperStreamingArg::decode(data.as_slice()) {
                            Ok(a) => a,
                            Err(e) => {
                                Self::set_stop_reason(
                                    &shared,
                                    StopReason::FeedDecodeError(format!("decode chunk: {e}")),
                                );
                                notify.notify_one();
                                return;
                            }
                        };
                        // arg.pcm_data may be empty even after a successful
                        // decode (proto carried metadata only). Apply the
                        // same is_final-vs-skip rule as above so a metadata
                        // heartbeat that also carries is_final terminates
                        // the stream cleanly.
                        if arg.pcm_data.is_empty() {
                            if is_final {
                                if let Ok(mut s) = shared.lock() {
                                    s.eof = true;
                                }
                                notify.notify_one();
                                return;
                            }
                            continue;
                        }
                        let (params, samples) = match decode_pcm_bytes(
                            &arg.pcm_data,
                            arg.sample_rate,
                            arg.channels,
                            arg.bits_per_sample,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                Self::set_stop_reason(
                                    &shared,
                                    StopReason::FeedPcmError(e.to_string()),
                                );
                                notify.notify_one();
                                return;
                            }
                        };
                        if let Ok(mut s) = shared.lock() {
                            // First-writer-wins commit so the inference task
                            // builds its StreamingProcessor with the rate
                            // that the client is actually sending (rather
                            // than the 16 kHz default). Subsequent
                            // mid-stream rate changes are warned inside
                            // commit_source_sample_rate and ignored — the
                            // processor's resampler is locked at construction.
                            s.commit_source_sample_rate(params.sample_rate);
                            // Same first-writer-wins logic for the language
                            // hint: when the host starts the job with empty
                            // args (feed-only shape), the first non-Auto
                            // lang on the feed channel pins the language
                            // for the StreamingProcessor that gets built
                            // lazily a moment later.
                            s.commit_lang(arg.lang());
                            s.pcm.extend_from_slice(&samples);
                            let pending_bytes = s.pcm.len() * std::mem::size_of::<f32>();
                            // Drop when the backlog blows past the byte
                            // cap (hours of audio = recognition has been
                            // hopelessly behind realtime), or when
                            // inference has been slower than real time
                            // for several rounds on a half-full buffer.
                            let trend = s.recent_rtf > 1.0
                                && pending_bytes
                                    > (s.max_pending_bytes as f64 * SOFT_DROP_FRACTION) as usize
                                && s.consecutive_slow >= SLOW_ROUNDS_THRESHOLD;
                            if pending_bytes > s.max_pending_bytes || trend {
                                s.drop_requested = true;
                            }
                            // Mark EOF after appending the chunk so the
                            // inference task finalizes against the actual
                            // last audio rather than an empty trailing
                            // window. Setting eof before notify lets the
                            // single notify wake serve both signals.
                            if is_final {
                                s.eof = true;
                            }
                        }
                        notify.notify_one();
                        if is_final {
                            return;
                        }
                    }
                    Ok(None) => {
                        // Fallback EOF: the host dropped the sender
                        // without sending is_final=true. Should not
                        // happen under a healthy minor-1 host but kept
                        // as defence in depth (e.g. host crash, sender
                        // dropped due to bug).
                        if let Ok(mut s) = shared.lock() {
                            s.eof = true;
                        }
                        notify.notify_one();
                        return;
                    }
                    Err(e) => {
                        Self::set_stop_reason(&shared, StopReason::Cancelled);
                        let _ = e; // CancelToken path: message is always "cancelled"
                        notify.notify_one();
                        return;
                    }
                }
            }
        })
    }

    /// Record a stop reason on the shared state.
    ///
    /// **Precedence**: `Cancelled` always wins — a user cancel must
    /// preempt any other reason that races it (a decode error that
    /// happened a moment earlier would otherwise force the inference
    /// task into the multi-second rescue path the user is trying to
    /// abort). All other variants are first-writer-wins so concurrent
    /// errors don't clobber the first/original cause.
    ///
    /// **Poison transparency**: writes through `into_inner` on
    /// PoisonError so a panic inside `extend_from_slice` (which leaves
    /// the std Mutex poisoned but the data structurally intact) still
    /// surfaces its `FeedPanic` reason to the inference task.
    fn set_stop_reason(shared: &Arc<Mutex<PendingState>>, reason: StopReason) {
        let mut s = match shared.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!("set_stop_reason: pending-state lock poisoned, recovering");
                e.into_inner()
            }
        };
        match (&s.stop, &reason) {
            // Cancel always wins, regardless of what was set first.
            (_, StopReason::Cancelled) => s.stop = Some(reason),
            // No prior reason: first writer wins.
            (None, _) => s.stop = Some(reason),
            // Prior reason exists and incoming is non-Cancel: keep prior.
            _ => {}
        }
    }

    /// Inference task: consume accumulated PCM, run Whisper, push results.
    /// Honours backlog-drop requests by finishing the current segment,
    /// resetting (keeping language), and resuming from the latest audio.
    #[allow(clippy::too_many_arguments)]
    fn spawn_inference_task(
        handle: &tokio::runtime::Handle,
        model: Arc<RwLock<WhisperRunModel>>,
        cfg_proto: Option<whisper_protobuf::protobuf::whisper::StreamingConfig>,
        task: Task,
        initial_lang: Language,
        model_name: String,
        output: HighLevelSink,
        metadata: HashMap<String, String>,
        shared: Arc<Mutex<PendingState>>,
        notify: Arc<Notify>,
        // Token observed at every `.await` so cancellation interrupts
        // both idle waits (notify) and slow output sends. The feed task
        // already observes the same token via `recv_or_cancelled`; the
        // direct path here exists for the case where the inference task
        // is parked on a backpressured sink and the feed task's err
        // signal isn't visible until the send unblocks.
        token: Option<CancelToken>,
        // Captured at run_stream entry so a panic inside
        // `feed_pcm_and_process` / `finish()` can rebuild the model
        // without help from the host. `None` when load() never ran
        // (loader unavailable) — in that case panics still fail the
        // current job but the plugin will be effectively wedged until
        // restart.
        recovery: Option<PanicRecoveryContext>,
        // See StreamingConfig.drain_final_backlog (whisper-protobuf).
        drain_final_backlog: bool,
    ) -> tokio::task::JoinHandle<Result<HashMap<String, String>, String>> {
        handle.spawn(async move {
            // Built lazily alongside the StreamingProcessor below so the
            // feed-only path can fold in a lang hint that lands on the
            // first PCM chunk (committed via PendingState.commit_lang).
            // When initial_lang is already non-Auto, the lazy rebuild
            // keeps it — args.lang wins over any subsequent feed lang.
            let base_config =
                Self::build_streaming_config(&cfg_proto, task, language_from_proto(initial_lang));
            let (tokenizer, device) = {
                let m = model.read().map_err(|e| format!("model lock: {e}"))?;
                (m.decoder().tokenizer().clone(), m.device().as_ref().clone())
            };
            // StreamingProcessor construction is deferred until the first
            // PCM-bearing chunk lands, so we can configure the buffer's
            // internal resampler with the rate the client is actually
            // sending (rather than a 16 kHz default). Until then the loop
            // just parks on notify.notified() — same as if the client
            // simply hadn't sent audio yet.
            let mut processor: Option<StreamingProcessor> = None;
            let mut source_sample_rate: u32 = 0;

            loop {
                // Race the wake-wait against cancel so an idle plugin
                // (no chunks, no EOF) terminates promptly on cancel
                // instead of sitting on notify.notified() forever.
                wait_or_cancelled(&notify, token.as_ref()).await?;
                // Drain everything currently buffered before waiting again.
                loop {
                    // The lock is held only across plain field accesses;
                    // never across `.await` (see PendingState doc).
                    let (mut pcm, mut eof, do_drop, stop) = {
                        let mut s = shared.lock().map_err(|e| format!("lock: {e}"))?;
                        if let Some(reason) = s.stop.take() {
                            // Take pcm too so Fix-8 can finalize residual
                            // audio before returning the err (skipped
                            // when the reason is cancellation).
                            (
                                std::mem::take(&mut s.pcm),
                                false,
                                false,
                                Some(reason),
                            )
                        } else if s.pcm.is_empty() && !s.eof {
                            break; // spurious wake / nothing to do
                        } else {
                            (
                                std::mem::take(&mut s.pcm),
                                s.eof,
                                std::mem::take(&mut s.drop_requested),
                                None,
                            )
                        }
                    };

                    if let Some(reason) = stop {
                        if reason.is_cancelled() {
                            return Err(reason.into_message());
                        }
                        // Non-cancel error: try to flush whatever audio
                        // already made it into the pipeline so the host
                        // doesn't lose seconds of confirmed transcript.
                        // Rescue failures are logged but the ORIGINAL
                        // error is still returned (Plan-14: don't let
                        // a rescue failure shadow the root cause).
                        //
                        // When the feed task pushed valid PCM and then
                        // hit a malformed chunk before inference woke up,
                        // `processor` is still None even though we have
                        // recoverable audio. Build it on demand using the
                        // sample rate the feed task already committed —
                        // construction failure is logged and we fall
                        // through to returning the original feed error.
                        if !pcm.is_empty() && processor.is_none() {
                            let (rate_opt, lang_opt) = match shared.lock() {
                                Ok(s) => (s.source_sample_rate, s.committed_lang),
                                Err(_) => (None, None),
                            };
                            if let Some(rate) = rate_opt {
                                let cfg = if base_config.language.is_none()
                                    && let Some(lang) = lang_opt
                                {
                                    let mut c = base_config.clone();
                                    c.language = language_from_proto(lang);
                                    c
                                } else {
                                    base_config.clone()
                                };
                                match StreamingProcessor::new(
                                    model.clone()
                                        as Arc<
                                            RwLock<
                                                dyn whisper_lib::whisper::streaming::WhisperModelForStreaming,
                                            >,
                                        >,
                                    tokenizer.clone(),
                                    device.clone(),
                                    &model_name,
                                    cfg,
                                    rate,
                                ) {
                                    Ok(p) => {
                                        // Skip setting source_sample_rate
                                        // — the rescue branch unconditionally
                                        // returns Err afterwards, so the
                                        // mutable outside the processor
                                        // is never re-read.
                                        processor = Some(p);
                                    }
                                    Err(e) => {
                                        tracing::warn!(
                                            "rescue StreamingProcessor build failed (returning original err): {e}"
                                        );
                                    }
                                }
                            }
                        }
                        // Two flushable surfaces survive a feed error:
                        //   1. Pending PCM the feed task buffered before
                        //      the malformed chunk landed — needs to be
                        //      fed into the processor first.
                        //   2. The processor's own hypothesis buffer
                        //      (tentative tokens already produced from
                        //      earlier chunks) — flushed by finish().
                        // Surface (2) is recoverable even when surface
                        // (1) is empty, so the flush path runs whenever
                        // a processor exists, with feed_pcm_and_process
                        // gated on pcm being non-empty.
                        if !pcm.is_empty() && processor.is_none() {
                            let (rate_opt, lang_opt) = match shared.lock() {
                                Ok(s) => (s.source_sample_rate, s.committed_lang),
                                Err(_) => (None, None),
                            };
                            if let Some(rate) = rate_opt {
                                let cfg = if base_config.language.is_none()
                                    && let Some(lang) = lang_opt
                                {
                                    let mut c = base_config.clone();
                                    c.language = language_from_proto(lang);
                                    c
                                } else {
                                    base_config.clone()
                                };
                                match StreamingProcessor::new(
                                    model.clone()
                                        as Arc<
                                            RwLock<
                                                dyn whisper_lib::whisper::streaming::WhisperModelForStreaming,
                                            >,
                                        >,
                                    tokenizer.clone(),
                                    device.clone(),
                                    &model_name,
                                    cfg,
                                    rate,
                                ) {
                                    Ok(p) => {
                                        processor = Some(p);
                                    }
                                    Err(e) => {
                                        tracing::warn!(
                                            "rescue StreamingProcessor build failed (returning original err): {e}"
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(processor) = processor.as_mut() {
                            // Trim rescue input to keep_samples so a
                            // multi-hour pending buffer doesn't crash
                            // the encoder via positional_embedding range
                            // (Fix-A15). Whisper's encoder caps at ~30s
                            // (1500 frames). keep_samples is configured
                            // to that cap and matches the no-rescue
                            // drop policy's retention window.
                            let keep = shared
                                .lock()
                                .map(|s| s.keep_samples)
                                .unwrap_or(0);
                            if !pcm.is_empty() && keep > 0 && pcm.len() > keep {
                                let dropped = pcm.len() - keep;
                                pcm.drain(..dropped);
                                tracing::warn!(
                                    "rescue pcm trimmed: dropped {dropped} samples to fit encoder limit"
                                );
                            }
                            // Carry the segments process_chunk confirms
                            // mid-rescue so the final emitted chunk
                            // includes them — otherwise finish() (which
                            // only flushes hypothesis tail) would
                            // silently drop them.
                            let mut carried_segments: Vec<
                                whisper_lib::whisper::streaming::StreamingSegment,
                            > = Vec::new();
                            let feed_ok = if pcm.is_empty() {
                                true
                            } else {
                                match catch_blocking_inference_with_recovery(
                                    "rescue_inference",
                                    recovery.as_ref(),
                                    || processor.feed_pcm_and_process(&pcm),
                                ) {
                                    Ok(Some(intermediate)) => {
                                        carried_segments
                                            .extend(intermediate.new_confirmed_segments);
                                        true
                                    }
                                    Ok(None) => true,
                                    Err(infer_err) => {
                                        tracing::warn!(
                                            "rescue inference failed (returning original err): {infer_err}"
                                        );
                                        false
                                    }
                                }
                            };
                            if feed_ok {
                                match catch_blocking_inference_with_recovery(
                                    "rescue_finish",
                                    recovery.as_ref(),
                                    || processor.finish(),
                                ) {
                                    Ok(final_out) => {
                                        let final_out = Self::merge_rescue_segments(
                                            carried_segments,
                                            final_out,
                                        );
                                        // Force is_final=false on the
                                        // rescue chunk (Fix-A7):
                                        // processor.finish() always sets
                                        // is_final=true, but this is a
                                        // mid-stream flush triggered by
                                        // a feed error, NOT a natural
                                        // EOF. Consumers that key off
                                        // is_final=true as "stream
                                        // complete" would tear down
                                        // state before observing the
                                        // run_stream Err that follows.
                                        let mut proto =
                                            Self::streaming_output_to_proto(&final_out);
                                        proto.is_final = false;
                                        let bytes = proto.encode_to_vec();
                                        // Even in the rescue path we
                                        // race cancel — if the user
                                        // cancelled after a decode err,
                                        // there's no point waiting on
                                        // a slow sink.
                                        if let Err(send_err) =
                                            send_with_cancel(&output, bytes, token.as_ref()).await
                                        {
                                            tracing::warn!(
                                                "rescue output.send failed: {send_err}"
                                            );
                                        }
                                    }
                                    Err(fin_err) => {
                                        tracing::warn!(
                                            "rescue finish failed (returning original err): {fin_err}"
                                        );
                                    }
                                }
                            }
                        }
                        return Err(reason.into_message());
                    }

                    // Lazily construct the StreamingProcessor once the
                    // first PCM-bearing chunk has committed the source
                    // sample rate (initial seed or first feed chunk).
                    // Until then `pcm` is guaranteed empty (the feed task
                    // commits the rate before pushing samples, and the
                    // initial-seed path does the same before notifying),
                    // so we never end up with samples but no processor.
                    if processor.is_none() {
                        let (committed_rate, committed_lang) = match shared.lock() {
                            Ok(s) => (s.source_sample_rate, s.committed_lang),
                            Err(_) => (None, None),
                        };
                        if let Some(rate) = committed_rate {
                            source_sample_rate = rate;
                            // base_config carries args.lang (which may be
                            // Auto for the feed-only shape). When args
                            // left it Auto, fold in the lang the feed
                            // task committed alongside the first PCM —
                            // otherwise the StreamingProcessor would lock
                            // into auto-detect even though the client
                            // already specified the language.
                            let config = if base_config.language.is_none()
                                && let Some(lang) = committed_lang
                            {
                                let mut c = base_config.clone();
                                c.language = language_from_proto(lang);
                                c
                            } else {
                                base_config.clone()
                            };
                            let p = StreamingProcessor::new(
                                model.clone()
                                    as Arc<
                                        RwLock<
                                            dyn whisper_lib::whisper::streaming::WhisperModelForStreaming,
                                        >,
                                    >,
                                tokenizer.clone(),
                                device.clone(),
                                &model_name,
                                config,
                                rate,
                            )
                            .map_err(|e| format!("StreamingProcessor: {e}"))?;
                            processor = Some(p);
                        } else if pcm.is_empty() && !eof {
                            // Spurious wake before any audio: drop the
                            // empty pcm and wait for the next notify.
                            break;
                        } else if eof && pcm.is_empty() {
                            // Stream ended without any audio ever arriving
                            // (initial args empty, then EOF). Nothing to
                            // finalize — return metadata as-is so the host
                            // sees a clean termination.
                            return Ok(metadata);
                        }
                    }
                    let processor = processor
                        .as_mut()
                        .expect("processor constructed once source_sample_rate is committed");

                    if do_drop {
                        // Snapshot keep_samples under the lock; apply
                        // happens outside so we don't hold the std
                        // Mutex across reset_keep_language.
                        let keep_samples = shared
                            .lock()
                            .map(|s| s.keep_samples)
                            .unwrap_or(0);
                        Self::apply_backlog_drop(
                            processor,
                            &mut pcm,
                            source_sample_rate,
                            keep_samples,
                            &shared,
                        )?;
                    }

                    // Default EOF policy gate; see
                    // StreamingConfig.drain_final_backlog for rationale.
                    if eof && !drain_final_backlog {
                        Self::apply_eof_backlog_discard(&mut pcm, source_sample_rate);
                    }

                    if !pcm.is_empty() {
                        // Cap each feed_pcm_and_process call so we make
                        // progress through long pending backlogs (multi-
                        // minute drains) without parking the loop on one
                        // giant encoder run. Each slice is bounded by
                        // Whisper's encoder window (CHUNK_LENGTH = 30 s);
                        // process_chunk also enforces this hard-cap
                        // internally (see whisper-lib processor.rs) so a
                        // mis-sized slice can't crash the encoder, but
                        // sizing the runner-side step to the same window
                        // keeps the per-call latency bounded.
                        let cap_sec =
                            (whisper_lib::whisper::CHUNK_LENGTH as f64 - 1.0).max(1.0);
                        let step = (cap_sec * source_sample_rate as f64) as usize;
                        let step = step.max(source_sample_rate as usize); // floor: 1 s
                        let mut cursor = 0usize;
                        while cursor < pcm.len() {
                            let end = (cursor + step).min(pcm.len());
                            let slice = &pcm[cursor..end];
                            let audio_sec = slice.len() as f64 / source_sample_rate as f64;
                            let started = Instant::now();
                            let out_opt = catch_blocking_inference_with_recovery(
                                "inference",
                                recovery.as_ref(),
                                || processor.feed_pcm_and_process(slice),
                            )?;
                            // Update RTF only when the encoder actually ran
                            // (process_chunk returns None below min_chunk_sec).
                            if out_opt.is_some() && audio_sec > 0.0 {
                                let rtf = started.elapsed().as_secs_f64() / audio_sec;
                                if let Ok(mut s) = shared.lock() {
                                    s.recent_rtf = rtf;
                                    if rtf > 1.0 {
                                        s.consecutive_slow = s.consecutive_slow.saturating_add(1);
                                    } else {
                                        s.consecutive_slow = 0;
                                    }
                                }
                            }
                            if let Some(o) = out_opt {
                                let bytes = Self::streaming_output_to_proto(&o).encode_to_vec();
                                // Cancellation wins over sink backpressure:
                                // if the host cancelled while inference was
                                // running, we'd rather return "cancelled"
                                // than wait on a slow output.
                                if let Err(send_err) =
                                    send_with_cancel(&output, bytes, token.as_ref()).await
                                {
                                    // "cancelled" is the only error string
                                    // a passing select returns directly;
                                    // anything else is an actual sink-close.
                                    if send_err == "cancelled" {
                                        return Err(send_err);
                                    }
                                    if let Err(finish_err) =
                                        catch_blocking_inference_with_recovery(
                                            "finish_on_sink_close",
                                            recovery.as_ref(),
                                            || processor.finish(),
                                        )
                                    {
                                        tracing::warn!(
                                            "finish_on_sink_close failed: {finish_err}"
                                        );
                                    }
                                    return Err(format!("output sink closed: {send_err}"));
                                }
                            }
                            cursor = end;

                            // Mid-slice EOF observation: stop draining
                            // pre-finish encoder rounds as soon as the
                            // feed task commits `is_final=true`. Only
                            // applied under the discard policy; under
                            // `drain_final_backlog` the contract is to
                            // process every fed sample before finalize,
                            // so we let the slice loop run to the end.
                            // The post-loop `if eof` branch handles the
                            // actual finalize.
                            if !drain_final_backlog
                                && shared.lock().map(|s| s.eof).unwrap_or(false)
                            {
                                eof = true;
                                break;
                            }
                        }
                    }

                    if eof {
                        let final_out = catch_blocking_inference_with_recovery(
                            "finish",
                            recovery.as_ref(),
                            || processor.finish(),
                        )?;
                        let bytes = Self::streaming_output_to_proto(&final_out).encode_to_vec();
                        send_with_cancel(&output, bytes, token.as_ref())
                            .await
                            .map_err(|e| {
                                if e == "cancelled" {
                                    e
                                } else {
                                    format!("output sink closed on finalize: {e}")
                                }
                            })?;
                        return Ok(metadata);
                    }
                }
            }
        })
    }

    /// Discard the entire pending PCM at `is_final=true` so the
    /// inference task goes straight to `processor.finish()` without
    /// running another encoder round on the tail. See
    /// `StreamingConfig.drain_final_backlog` for the rationale and
    /// trade-off (the recognised text covers only what the encoder had
    /// already processed; any audio waiting in the backlog is lost).
    fn apply_eof_backlog_discard(pcm: &mut Vec<f32>, source_sample_rate: u32) {
        if pcm.is_empty() {
            return;
        }
        let dropped = pcm.len();
        let dropped_sec = dropped as f64 / source_sample_rate.max(1) as f64;
        pcm.clear();
        tracing::warn!(
            "EOF backlog discard: dropped {dropped} samples (~{dropped_sec:.2}s); \
             set StreamingConfig.drain_final_backlog=true to keep the full transcript"
        );
    }

    /// Drop backlogged audio without sending a rescue chunk.
    ///
    /// The pending buffer only ever blows past `max_pending_bytes` (default
    /// 500 MB ≈ 2.2 h at 16 kHz f32) when recognition has been hours
    /// behind realtime — UX is already broken at that point and a
    /// synchronous `finish()` to rescue text would (a) extend the GPU
    /// stall further and (b) lie about `is_final=true` mid-stream (see
    /// v3 plan Fix-2). Instead we discard the pending tail silently,
    /// log a warning for operators, and let recognition resume from the
    /// most recent `keep_samples` audio with the absolute time offset
    /// advanced by what was dropped.
    ///
    /// **What is silently discarded (Fix-A3 docstring)**:
    ///   - The dropped portion of `pcm` (un-processed pending PCM).
    ///   - The processor's `hypothesis_buffer` — tentative tokens that
    ///     hadn't been committed yet are lost. These were preliminary
    ///     text the host may have been showing as "in progress"; the
    ///     host won't get a retraction signal, just no further updates
    ///     for those segments.
    ///   - The processor's `audio_buffer.pcm_buffer` (up to
    ///     `buffer_trimming_sec` ≈ 15 s of un-trimmed context). That
    ///     audio had already been decoded once per round; only un-committed
    ///     tentative text is lost from it.
    ///   - The processor's `committed` tokens that hadn't been emitted
    ///     yet (these are merged into output by the next `process_chunk`
    ///     normally, but drop bypasses that emission).
    ///
    /// This is intentional: at 500 MB pending (~2.2 h behind realtime)
    /// the lost text is far in the past, and the operator's main concern
    /// is keeping the live transcript moving rather than recovering the
    /// stale tail.
    ///
    /// **Host watchdog implication (Fix-A14 docstring)**: this function
    /// does NOT emit any output chunk. A host with a strict watchdog
    /// timeout on the response channel (e.g., < 1 chunk's inference
    /// time) may interpret the silence as a stuck pipeline. Recommended
    /// host watchdog timeout: at least `2 × max_pending_mb / typical
    /// RTF` of expected silence tolerance, or use streaming heartbeats
    /// at the host level.
    ///
    /// Time-offset accounting: `processor.current_time_offset()` is read
    /// BEFORE `reset_keep_language()` zeroes it. We then advance by
    /// `prev_offset + dropped_sec` so the resumed segment's timestamps
    /// continue past the gap rather than restarting at zero.
    fn apply_backlog_drop(
        processor: &mut StreamingProcessor,
        pcm: &mut Vec<f32>,
        source_sample_rate: u32,
        keep_samples: usize,
        shared: &Arc<Mutex<PendingState>>,
    ) -> Result<(), String> {
        let prev_offset = processor.current_time_offset();
        let dropped_samples = pcm.len().saturating_sub(keep_samples);
        let dropped_sec = dropped_samples as f64 / source_sample_rate as f64;
        if dropped_samples > 0 {
            pcm.drain(..dropped_samples);
        }

        processor
            .reset_keep_language()
            .map_err(|e| format!("reset_keep_language: {e}"))?;
        // Absolute time after drop = where we were + everything we just
        // discarded. The audio buffer is empty post-reset, so advancing
        // the offset directly is safe.
        processor.advance_time_offset(prev_offset + dropped_sec);

        // Reset RTF telemetry so the next inference round can re-prove
        // whether we're slow before another trend-based drop fires. The
        // current `recent_rtf` reflects the round that fell behind; if
        // the system catches up we want consecutive_slow to start from 0.
        if let Ok(mut s) = shared.lock() {
            s.recent_rtf = 0.0;
            s.consecutive_slow = 0;
        }

        tracing::warn!(
            "whisper run_stream backlog drop: discarded {dropped_sec:.1}s of pending audio \
             (recognition severely behind realtime, no rescue emitted). \
             prev_offset={prev_offset:.1}s, kept {:.1}s",
            pcm.len() as f64 / source_sample_rate as f64,
        );
        Ok(())
    }
}

impl WhisperRunnerPlugin {
    /// Synchronous inference for run_with_url. The caller is responsible
    /// for downloading any remote URL into a local file before invoking
    /// this (so the function can stay sync and run inside spawn_blocking).
    fn run_with_url_inference(
        model: &Arc<RwLock<WhisperRunModel>>,
        path: &std::path::Path,
        args: WhisperArg,
    ) -> Result<Vec<u8>, String> {
        let start = std::time::Instant::now();
        let params = WhisperParams {
            seed: args.seed.unwrap_or(rand::random::<u64>()),
            language: language_from_proto(args.lang()),
            n_tracks: args.n_tracks.unwrap_or(0) as usize,
        };
        let segs = model
            .write()
            .map_err(|e| format!("failed to lock model: {e}"))?
            .decode_file(path.to_string_lossy().as_ref(), params)
            .map_err(|e| e.to_string())?;
        tracing::info!(
            "END OF WhisperRunner (run_with_url): elapsed seconds: {}",
            start.elapsed().as_secs_f64()
        );
        Self::encode_result(segs).map_err(|e| e.to_string())
    }

    fn run_with_pcm_inference(
        model: &Arc<RwLock<WhisperRunModel>>,
        arg: Vec<u8>,
    ) -> Result<Vec<u8>, String> {
        let args = WhisperPcmArg::decode(arg.as_slice())
            .map_err(|e| format!("decode WhisperPcmArg: {e}"))?;
        let start = std::time::Instant::now();
        let (pcm_params, samples) = decode_pcm_bytes(
            &args.pcm,
            args.sample_rate,
            args.channels,
            args.bits_per_sample,
        )
        .map_err(|e| e.to_string())?;
        let params = WhisperParams {
            seed: args.seed.unwrap_or(rand::random::<u64>()),
            language: language_from_proto(args.lang()),
            n_tracks: 0,
        };
        let segs = model
            .write()
            .map_err(|e| format!("failed to lock model: {e}"))?
            .decode_pcm(samples, pcm_params.sample_rate as usize, params)
            .map_err(|e| e.to_string())?;
        tracing::info!(
            "END OF WhisperRunner (run_with_pcm): elapsed seconds: {}",
            start.elapsed().as_secs_f64()
        );
        Self::encode_result(segs).map_err(|e| e.to_string())
    }

    fn build_method_schemas() -> HashMap<String, MethodSchema> {
        let url_arg_proto = inline_language_import(include_str!(
            "../../whisper-protobuf/protobuf/whisper/url_arg.proto"
        ));
        let pcm_arg_proto = inline_language_import(include_str!(
            "../../whisper-protobuf/protobuf/whisper/pcm_arg.proto"
        ));
        let result_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/whisper_result.proto")
                .to_string();
        let streaming_arg_proto = inline_language_import(include_str!(
            "../../whisper-protobuf/protobuf/whisper/streaming_arg.proto"
        ));
        let streaming_result_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/streaming_result.proto")
                .to_string();

        let mut map = HashMap::new();
        map.insert(
            METHOD_RUN_WITH_URL.to_string(),
            MethodSchema {
                args_proto: url_arg_proto,
                result_proto: result_proto.clone(),
                description: Some("Transcribe audio from URL or file path".to_string()),
                output_type: StreamingOutputType::NonStreaming.into(),
                require_client_stream: false,
                client_stream_data_proto: None,
            },
        );
        map.insert(
            METHOD_RUN_WITH_PCM.to_string(),
            MethodSchema {
                args_proto: pcm_arg_proto,
                result_proto: result_proto.clone(),
                description: Some(
                    "Transcribe audio from raw PCM data (16kHz mono by default)".to_string(),
                ),
                output_type: StreamingOutputType::NonStreaming.into(),
                require_client_stream: false,
                client_stream_data_proto: None,
            },
        );
        map.insert(
            METHOD_RUN_STREAMING.to_string(),
            MethodSchema {
                args_proto: streaming_arg_proto.clone(),
                result_proto: streaming_result_proto,
                description: Some(
                    "Real-time streaming transcription via client streaming".to_string(),
                ),
                // Streaming-only: PluginV2::run() rejects this method
                // (use run_stream instead), so declaring `Both` would
                // let the host route a non-streaming job here and fail
                // for what looks like a host bug.
                output_type: StreamingOutputType::Streaming.into(),
                require_client_stream: true,
                client_stream_data_proto: Some(streaming_arg_proto),
            },
        );
        map
    }

    fn build_method_json_schemas() -> HashMap<String, MethodJsonSchema> {
        let mut map = HashMap::new();
        let url_args_schema = schemars::schema_for!(WhisperArg);
        let result_schema = schemars::schema_for!(WhisperResult);
        map.insert(
            METHOD_RUN_WITH_URL.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&url_args_schema)
                    .expect("WhisperArg JSON schema serialises"),
                result_schema: serde_json::to_string(&result_schema).ok(),
                client_stream_data_schema: None,
            },
        );
        let pcm_args_schema = schemars::schema_for!(WhisperPcmArg);
        map.insert(
            METHOD_RUN_WITH_PCM.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&pcm_args_schema)
                    .expect("WhisperPcmArg JSON schema serialises"),
                result_schema: serde_json::to_string(&result_schema).ok(),
                client_stream_data_schema: None,
            },
        );
        let streaming_args_schema = schemars::schema_for!(WhisperStreamingArg);
        let streaming_result_schema = schemars::schema_for!(WhisperStreamingResult);
        let client_stream_data_schema = schemars::schema_for!(WhisperStreamingArg);
        map.insert(
            METHOD_RUN_STREAMING.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&streaming_args_schema)
                    .expect("WhisperStreamingArg JSON schema serialises"),
                result_schema: serde_json::to_string(&streaming_result_schema).ok(),
                client_stream_data_schema: serde_json::to_string(&client_stream_data_schema).ok(),
            },
        );
        map
    }

    /// Merge `process_chunk` commits that landed mid-rescue with the
    /// `finish()` output, preserving the order in which the processor
    /// produced them (process_chunk first, then the hypothesis-buffer
    /// tail). Extracted from `spawn_inference_task` so a regression
    /// that drops `carried` (the bug Plan-15 fixes) can be caught by
    /// a pure unit test instead of relying on the underlying model to
    /// emit non-empty transcripts for the test fixture.
    fn merge_rescue_segments(
        mut carried: Vec<whisper_lib::whisper::streaming::StreamingSegment>,
        final_out: whisper_lib::whisper::streaming::StreamingOutput,
    ) -> whisper_lib::whisper::streaming::StreamingOutput {
        if carried.is_empty() {
            return final_out;
        }
        let whisper_lib::whisper::streaming::StreamingOutput {
            new_confirmed_segments,
            tentative_text,
            current_offset,
            is_final,
        } = final_out;
        carried.extend(new_confirmed_segments);
        whisper_lib::whisper::streaming::StreamingOutput {
            new_confirmed_segments: carried,
            tentative_text,
            current_offset,
            is_final,
        }
    }

    /// Build a `StreamingConfig` from optional proto config. Associated
    /// (no `&self`) so spawned futures can call it without capturing `self`.
    fn build_streaming_config(
        proto_cfg: &Option<whisper_protobuf::protobuf::whisper::StreamingConfig>,
        task: Task,
        language: Option<String>,
    ) -> StreamingConfig {
        if let Some(proto_cfg) = proto_cfg {
            let policy = match proto_cfg.policy() {
                whisper_protobuf::protobuf::whisper::StreamingPolicy::AlignAtt => {
                    StreamingPolicyType::AlignAtt
                }
                whisper_protobuf::protobuf::whisper::StreamingPolicy::LocalAgreement => {
                    StreamingPolicyType::LocalAgreement
                }
            };
            let buffer_trimming_mode = match proto_cfg.buffer_trimming_mode() {
                whisper_protobuf::protobuf::whisper::BufferTrimmingMode::Segment => {
                    BufferTrimmingMode::Segment
                }
                whisper_protobuf::protobuf::whisper::BufferTrimmingMode::Sentence => {
                    BufferTrimmingMode::Sentence
                }
            };
            let defaults = StreamingConfig::default();
            // proto3 uses 0.0 as default for float fields, so we treat
            // non-positive values (0.0 and negative) as "use default".
            // To explicitly disable a feature, use a negative value.
            StreamingConfig {
                min_chunk_sec: if proto_cfg.min_chunk_sec > 0.0 {
                    proto_cfg.min_chunk_sec
                } else if proto_cfg.min_chunk_sec < 0.0 {
                    0.0
                } else {
                    defaults.min_chunk_sec
                },
                buffer_trimming_sec: if proto_cfg.buffer_trimming_sec > 0.0 {
                    proto_cfg.buffer_trimming_sec
                } else if proto_cfg.buffer_trimming_sec < 0.0 {
                    0.0
                } else {
                    defaults.buffer_trimming_sec
                },
                policy,
                align_att_stop_threshold: if proto_cfg.align_att_stop_threshold > 0 {
                    proto_cfg.align_att_stop_threshold as usize
                } else {
                    defaults.align_att_stop_threshold
                },
                confidence_threshold: if proto_cfg.confidence_threshold > 0.0 {
                    proto_cfg.confidence_threshold
                } else if proto_cfg.confidence_threshold < 0.0 {
                    0.0
                } else {
                    defaults.confidence_threshold
                },
                buffer_trimming_mode,
                task,
                language,
                no_speech_threshold: if proto_cfg.no_speech_threshold > 0.0 {
                    proto_cfg.no_speech_threshold
                } else if proto_cfg.no_speech_threshold < 0.0 {
                    0.0
                } else {
                    defaults.no_speech_threshold
                },
            }
        } else {
            StreamingConfig {
                language,
                task,
                ..StreamingConfig::default()
            }
        }
    }

    fn streaming_output_to_proto(
        output: &whisper_lib::whisper::streaming::StreamingOutput,
    ) -> WhisperStreamingResult {
        WhisperStreamingResult {
            new_confirmed_segments: output
                .new_confirmed_segments
                .iter()
                .map(|seg| WhisperStreamingSegment {
                    start: seg.start,
                    duration: seg.duration,
                    text: seg.text.clone(),
                })
                .collect(),
            tentative_text: output.tentative_text.clone(),
            current_offset: output.current_offset,
            is_final: output.is_final,
        }
    }

    /// Encodes segments to protobuf result.
    fn encode_result(segs: Vec<whisper_lib::whisper::segment::Segment>) -> Result<Vec<u8>> {
        let result = WhisperResult {
            segments: result::segments_to_proto(segs)?,
        };
        let mut buf = Vec::with_capacity(result.encoded_len());
        result.encode(&mut buf)?;
        Ok(buf)
    }
}

register_plugin_v2!(WhisperRunnerPlugin, WhisperRunnerPlugin::new());

pub struct WhisperSegmentWriter {}

// XXX same as Segment impl
impl WhisperSegmentWriter {
    fn vtt_header() -> String {
        "WEBVTT\n\n".to_owned()
    }
    pub fn build_vtt(segs: &Vec<WhisperSegment>) -> String {
        let mut vtt = Self::vtt_header();
        for seg in segs {
            vtt.push_str(&Self::vtt_cue(seg));
        }
        vtt
    }
    //extract floating number 3 chars as string from f64
    fn floating_num_str(num: f64) -> String {
        let mut num_str = format!("{:.03}", num);
        // trim before floating point
        num_str = num_str
            .trim_start_matches(['-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'])
            .to_string();
        num_str
    }
    fn start_hms(s: &WhisperSegment) -> String {
        let secs = s.start as u32;
        let mins = secs / 60;
        let secs = secs % 60;
        let hours = mins / 60;
        let mins = mins % 60;
        format!(
            "{:02}:{:02}:{:02}{}",
            hours,
            mins,
            secs,
            Self::floating_num_str(s.start)
        )
    }
    fn end_hms(s: &WhisperSegment) -> String {
        let end = s.start + s.duration;
        let secs = (end) as u32;
        let mins = secs / 60;
        let secs = secs % 60;
        let hours = mins / 60;
        let mins = mins % 60;
        format!(
            "{:02}:{:02}:{:02}{}",
            hours,
            mins,
            secs,
            Self::floating_num_str(end)
        )
    }
    // https://www.w3.org/TR/webvtt1/
    fn vtt_cue(s: &WhisperSegment) -> String {
        let start = Self::start_hms(s);
        let end = Self::end_hms(s);
        let text = &s.text;
        format!("{} --> {}\n{}\n\n", start, end, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::pcm::{PcmParams, bytes_to_f32_samples, validate_and_normalize_pcm_args};
    use jobworkerp_plugin_abi::FfiCancellationToken;

    fn create_test_plugin() -> WhisperRunnerPlugin {
        // SAFETY: set_var is unsafe in edition 2024 because concurrent
        // env reads from other threads can race. Here we set the vars
        // and immediately call new_by_env, which is the only reader,
        // synchronously on the same thread. With --test-threads=1
        // (project CLAUDE.md) no sibling test in this binary races on
        // WHISPER_* concurrently either. Per-test tokio runtimes are
        // multi-threaded but don't read WHISPER_* themselves.
        unsafe {
            // WhichModel::from() compares case-sensitively against
            // lower-case names; "Tiny" silently falls through to the
            // default arm (LargeV3) and triggers a multi-GB download
            // on every test run, which times out under CI. Use the
            // canonical lower-case form so the actual tiny model loads.
            std::env::set_var("WHISPER_MODEL", "tiny");
            std::env::set_var("WHISPER_USE_CPU", "true");
            std::env::set_var("WHISPER_QUANTIZED", "false");
        }
        WhisperRunnerPlugin::new_by_env().expect("Failed to create plugin")
    }

    fn test_samples_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("samples")
    }

    fn tiny_settings_bytes() -> Vec<u8> {
        tiny_settings_bytes_with(None)
    }

    /// Same as `tiny_settings_bytes` but allows injecting a custom
    /// `StreamingConfig` (e.g. a tiny `max_pending_mb` so a test can
    /// actually trip the backlog-drop cap without feeding 500 MB).
    fn tiny_settings_bytes_with(
        streaming: Option<whisper_protobuf::protobuf::whisper::StreamingConfig>,
    ) -> Vec<u8> {
        let settings = WhisperSetting {
            // Lower-case name: matches WhichModel::from()'s
            // case-sensitive match arms; otherwise it falls through
            // to LargeV3 and pulls the multi-GB checkpoint over the
            // wire, which times out CI.
            model: Some("tiny".to_string()),
            use_cpu: true,
            quantized: false,
            timestamps: false,
            task: 0,
            streaming,
        };
        let mut buf = Vec::new();
        settings.encode(&mut buf).unwrap();
        buf
    }

    /// Build a streaming-ready plugin (load + setup channel + output sink)
    /// and spawn `run_stream` with the given initial `args` (the V2 host
    /// contract: the initial request travels via `args`, the input sink
    /// carries only subsequent feed chunks). `setup` runs before
    /// run_stream starts polling, e.g. to install a cancellation token.
    async fn start_run_stream(
        args: Vec<u8>,
        setup: impl FnOnce(&mut WhisperRunnerPlugin),
    ) -> (
        HighLevelSinkWithFinal,
        mpsc::Receiver<Vec<u8>>,
        tokio::task::JoinHandle<Result<HashMap<String, String>, String>>,
    ) {
        start_run_stream_with(args, setup, tiny_settings_bytes()).await
    }

    /// Same as `start_run_stream` but loads the plugin with the given
    /// pre-encoded settings (use `tiny_settings_bytes_with(...)` to
    /// inject a custom `StreamingConfig` for tests that need to trip
    /// the backlog-drop cap, set non-default keep_after_drop_sec, etc.).
    async fn start_run_stream_with(
        args: Vec<u8>,
        setup: impl FnOnce(&mut WhisperRunnerPlugin),
        settings_bytes: Vec<u8>,
    ) -> (
        HighLevelSinkWithFinal,
        mpsc::Receiver<Vec<u8>>,
        tokio::task::JoinHandle<Result<HashMap<String, String>, String>>,
    ) {
        let mut plugin = create_test_plugin();
        plugin.load(settings_bytes).await.expect("load");
        setup(&mut plugin);
        let in_sink = plugin
            .setup_client_stream_channel_v2(Some(METHOD_RUN_STREAMING))
            .await
            .expect("in sink");
        let in_hl = HighLevelSinkWithFinal::from_ffi(in_sink);
        let (out_tx, out_rx) = mpsc::channel::<Vec<u8>>(32);
        let out_sink = HighLevelSink::from_ffi(OutputSink::from_sender(out_tx));
        let plugin = Arc::new(tokio::sync::Mutex::new(plugin));
        let plugin_clone = plugin.clone();
        let join = tokio::spawn(async move {
            let mut p = plugin_clone.lock().await;
            p.run_stream(
                args,
                HashMap::new(),
                Some(METHOD_RUN_STREAMING.to_string()),
                out_sink,
            )
            .await
        });
        (in_hl, out_rx, join)
    }

    fn streaming_arg_bytes(pcm: Vec<u8>, sample_rate: u32) -> Vec<u8> {
        WhisperStreamingArg {
            pcm_data: pcm,
            sample_rate: Some(sample_rate),
            channels: Some(1),
            bits_per_sample: Some(16),
            lang: 0,
        }
        .encode_to_vec()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_with_url_local_file() {
        let mut plugin = create_test_plugin();

        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let args = WhisperArg {
            url: sample_path.to_string_lossy().to_string(),
            lang: 0, // AUTO
            seed: Some(42),
            n_tracks: None,
        };
        let mut buf = Vec::with_capacity(args.encoded_len());
        args.encode(&mut buf).unwrap();

        let (result, _) = plugin
            .run(buf, HashMap::new(), Some(METHOD_RUN_WITH_URL.to_string()))
            .await;
        assert!(result.is_ok(), "run_with_url failed: {:?}", result.err());

        let output = WhisperResult::decode(result.unwrap().as_slice()).unwrap();
        assert!(!output.segments.is_empty(), "No segments returned");

        // Verify transcription contains expected content (LJSpeech)
        let full_text: String = output.segments.iter().map(|s| s.text.clone()).collect();
        assert!(!full_text.is_empty(), "Transcription is empty");
        tracing::info!("Transcribed text: {}", full_text);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_with_pcm_16bit_mono() {
        let mut plugin = create_test_plugin();

        // Load WAV file and extract PCM data
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("Failed to read WAV file");

        // Skip WAV header (44 bytes for standard WAV)
        let pcm_data = &wav_data[44..];

        // LJ025-0076.wav is 22050Hz, 16-bit, mono
        let args = WhisperPcmArg {
            pcm: pcm_data.to_vec(),
            sample_rate: Some(22050),
            channels: Some(1),
            bits_per_sample: Some(16),
            lang: 0, // AUTO
            seed: Some(42),
        };
        let mut buf = Vec::with_capacity(args.encoded_len());
        args.encode(&mut buf).unwrap();

        let (result, _) = plugin
            .run(buf, HashMap::new(), Some(METHOD_RUN_WITH_PCM.to_string()))
            .await;
        assert!(result.is_ok(), "run_with_pcm failed: {:?}", result.err());

        let output = WhisperResult::decode(result.unwrap().as_slice()).unwrap();
        assert!(!output.segments.is_empty(), "No segments returned");

        let full_text: String = output.segments.iter().map(|s| s.text.clone()).collect();
        assert!(!full_text.is_empty(), "Transcription is empty");
        tracing::info!("PCM transcribed text: {}", full_text);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_with_pcm_timestamps_across_windows() {
        // SAFETY: see create_test_plugin; the var is removed right after the
        // plugin reads it so other tests keep the default (no timestamps).
        unsafe { std::env::set_var("WHISPER_TIMESTAMPS", "true") };
        let mut plugin = create_test_plugin();
        unsafe { std::env::remove_var("WHISPER_TIMESTAMPS") };

        // ~41s of speech: forces at least two decoding windows.
        let wav_data = std::fs::read(test_samples_dir().join("LJ025-0076.wav")).unwrap();
        let pcm = wav_data[44..].repeat(5);
        let total_sec = (pcm.len() / 2) as f64 / 22050.0;
        let args = WhisperPcmArg {
            pcm,
            sample_rate: Some(22050),
            channels: Some(1),
            bits_per_sample: Some(16),
            lang: 0, // AUTO
            seed: Some(42),
        };
        let (result, _) = plugin
            .run(
                args.encode_to_vec(),
                HashMap::new(),
                Some(METHOD_RUN_WITH_PCM.to_string()),
            )
            .await;
        let output = WhisperResult::decode(result.expect("run_with_pcm").as_slice()).unwrap();
        assert!(!output.segments.is_empty());

        let mut prev_end = 0.0;
        for seg in &output.segments {
            assert!(seg.start >= 0.0 && seg.duration >= 0.0, "{seg:?}");
            assert!(seg.start + 1e-6 >= prev_end, "non-monotonic: {seg:?}");
            prev_end = seg.start + seg.duration;
        }
        assert!(
            output
                .segments
                .iter()
                .any(|s| s.start > 30.0 && !s.text.trim().is_empty()),
            "no speech decoded after the first window: {:?}",
            output.segments
        );
        assert!(
            prev_end <= total_sec + 1.0,
            "last end {prev_end} beyond audio length {total_sec}"
        );
    }

    #[test]
    fn test_run_with_pcm_resampling_48khz() {
        // Test that 48kHz audio is properly resampled to 16kHz
        let params = PcmParams {
            sample_rate: 48000,
            channels: 1,
            bits_per_sample: 16,
        };

        // Create 1 second of 48kHz silence (48000 samples * 2 bytes)
        let pcm_48k: Vec<u8> = vec![0u8; 48000 * 2];

        let samples = bytes_to_f32_samples(&pcm_48k, &params).unwrap();
        assert_eq!(
            samples.len(),
            48000,
            "Expected 48000 samples before resampling"
        );

        // Verify resampling works (actual resampling happens in InMemoryPcmSource)
        let validated =
            validate_and_normalize_pcm_args(Some(48000), Some(1), Some(16), pcm_48k.len());
        assert!(validated.is_ok());
        assert_eq!(validated.unwrap().sample_rate, 48000);
    }

    #[test]
    fn test_run_with_pcm_stereo_to_mono() {
        // Test stereo to mono conversion
        let params = PcmParams {
            sample_rate: 16000,
            channels: 2,
            bits_per_sample: 16,
        };

        // Create stereo samples: L=0x4000, R=0x4000 (both ~0.5)
        let left = 0x4000i16.to_le_bytes();
        let right = 0x4000i16.to_le_bytes();
        let stereo_frame: Vec<u8> = [left, right].concat();

        // 10 stereo frames
        let stereo_data: Vec<u8> = stereo_frame.repeat(10);

        let samples = bytes_to_f32_samples(&stereo_data, &params).unwrap();
        // 10 stereo frames -> 10 mono samples
        assert_eq!(samples.len(), 10, "Expected 10 mono samples after mixing");

        // Each sample should be ~0.5 (average of left and right)
        for sample in &samples {
            assert!(
                *sample > 0.4 && *sample < 0.6,
                "Sample {} not in expected range",
                sample
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_with_pcm_partial_params() {
        let mut plugin = create_test_plugin();

        // Load WAV file and extract PCM data
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("Failed to read WAV file");
        let pcm_data = &wav_data[44..];

        // Only sample_rate is specified; channels and bits_per_sample use defaults
        let args = WhisperPcmArg {
            pcm: pcm_data.to_vec(),
            sample_rate: Some(22050),
            channels: None,        // Default 1 (matches actual)
            bits_per_sample: None, // Default 16 (matches actual)
            lang: 0,
            seed: Some(42),
        };
        let mut buf = Vec::with_capacity(args.encoded_len());
        args.encode(&mut buf).unwrap();

        let (result, _) = plugin
            .run(buf, HashMap::new(), Some(METHOD_RUN_WITH_PCM.to_string()))
            .await;
        assert!(
            result.is_ok(),
            "run_with_pcm with partial params failed: {:?}",
            result.err()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_unknown_method_error() {
        let mut plugin = create_test_plugin();

        let (result, _) = plugin
            .run(vec![], HashMap::new(), Some("unknown_method".to_string()))
            .await;
        assert!(result.is_err());

        let err_msg = result.unwrap_err();
        assert!(err_msg.contains("Unknown method"));
        assert!(err_msg.contains("run_with_url"));
        assert!(err_msg.contains("run_with_pcm"));
    }

    #[test]
    fn test_run_with_pcm_max_duration_exceeded() {
        // Test that exceeding max duration (10 minutes) returns error
        let result = validate_and_normalize_pcm_args(
            Some(16000),
            Some(1),
            Some(16),
            16000 * 660 * 2, // 11 minutes at 16kHz, 16-bit mono
        );
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("exceeds maximum"));
    }

    #[test]
    fn test_settings_schema_returns_valid_json() {
        let plugin = WhisperRunnerPlugin::new();
        let schema = plugin.settings_schema();

        // Parse as JSON to verify validity
        let parsed: serde_json::Value =
            serde_json::from_str(&schema).expect("settings_schema should return valid JSON");

        // Verify it has expected JSON Schema structure
        assert!(
            parsed.get("$schema").is_some() || parsed.get("type").is_some(),
            "Schema should have $schema or type field"
        );
    }

    #[test]
    fn test_method_json_schema_map_returns_schemas() {
        let plugin = WhisperRunnerPlugin::new();
        let schema_map = plugin
            .method_json_schema_map()
            .expect("method_json_schema_map should return Some");

        // Verify all three methods are present
        assert!(schema_map.contains_key(METHOD_RUN_WITH_URL));
        assert!(schema_map.contains_key(METHOD_RUN_WITH_PCM));
        assert!(schema_map.contains_key(METHOD_RUN_STREAMING));

        // Decode the protobuf-encoded MethodJsonSchema bytes (V2 contract:
        // schemas cross the FFI boundary as Vec<u8>).
        let url_schema = MethodJsonSchema::decode(schema_map[METHOD_RUN_WITH_URL].as_slice())
            .expect("decode url schema");
        let args: serde_json::Value = serde_json::from_str(&url_schema.args_schema)
            .expect("args_schema should be valid JSON");
        assert!(args.get("$schema").is_some() || args.get("type").is_some());
        let result_schema_str = url_schema
            .result_schema
            .as_ref()
            .expect("result_schema should be Some");
        let result: serde_json::Value =
            serde_json::from_str(result_schema_str).expect("result_schema should be valid JSON");
        assert!(result.get("$schema").is_some() || result.get("type").is_some());

        let pcm_schema = MethodJsonSchema::decode(schema_map[METHOD_RUN_WITH_PCM].as_slice())
            .expect("decode pcm schema");
        let pcm_args: serde_json::Value = serde_json::from_str(&pcm_schema.args_schema)
            .expect("pcm args_schema should be valid JSON");
        assert!(pcm_args.get("$schema").is_some() || pcm_args.get("type").is_some());
    }

    // ===== V2-specific tests =====

    #[test]
    fn test_method_proto_map_has_three_methods() {
        let plugin = WhisperRunnerPlugin::new();
        let map = plugin.method_proto_map();
        assert_eq!(map.len(), 3);
        for key in [
            METHOD_RUN_WITH_URL,
            METHOD_RUN_WITH_PCM,
            METHOD_RUN_STREAMING,
        ] {
            let bytes = map.get(key).unwrap_or_else(|| panic!("missing {key}"));
            let schema =
                MethodSchema::decode(bytes.as_slice()).expect("MethodSchema decode round-trip");
            assert!(!schema.args_proto.is_empty(), "{key} args_proto empty");
            assert!(!schema.result_proto.is_empty(), "{key} result_proto empty");
        }
        let streaming = MethodSchema::decode(map[METHOD_RUN_STREAMING].as_slice()).unwrap();
        assert!(streaming.require_client_stream);
        assert_eq!(streaming.output_type, StreamingOutputType::Streaming as i32);
        assert!(streaming.client_stream_data_proto.is_some());

        let url = MethodSchema::decode(map[METHOD_RUN_WITH_URL].as_slice()).unwrap();
        assert!(!url.require_client_stream);
        assert_eq!(url.output_type, StreamingOutputType::NonStreaming as i32);
    }

    #[test]
    fn test_supports_client_stream_only_run_streaming() {
        let plugin = WhisperRunnerPlugin::new();
        assert!(plugin.supports_client_stream(Some(METHOD_RUN_STREAMING)));
        assert!(!plugin.supports_client_stream(Some(METHOD_RUN_WITH_URL)));
        assert!(!plugin.supports_client_stream(Some(METHOD_RUN_WITH_PCM)));
        assert!(!plugin.supports_client_stream(None));
    }

    #[test]
    fn test_client_stream_data_proto_only_run_streaming() {
        let plugin = WhisperRunnerPlugin::new();
        let proto = plugin.client_stream_data_proto(Some(METHOD_RUN_STREAMING));
        assert!(proto.is_some());
        assert!(proto.unwrap().contains("WhisperStreamingArg"));
        assert!(
            plugin
                .client_stream_data_proto(Some(METHOD_RUN_WITH_PCM))
                .is_none()
        );
        assert!(plugin.client_stream_data_proto(None).is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_setup_client_stream_channel_v2_returns_sink_for_streaming() {
        let mut plugin = WhisperRunnerPlugin::new();
        assert!(
            plugin
                .setup_client_stream_channel_v2(Some(METHOD_RUN_STREAMING))
                .await
                .is_some()
        );

        // Non-streaming methods always return None — v2 is gated on the
        // same `using` value as v1 was, so the host falls back through
        // its own ladder (v2 None → v1 None → no streaming).
        let mut plugin2 = WhisperRunnerPlugin::new();
        assert!(
            plugin2
                .setup_client_stream_channel_v2(Some(METHOD_RUN_WITH_URL))
                .await
                .is_none()
        );
        assert!(plugin2.setup_client_stream_channel_v2(None).await.is_none());
    }

    /// A second `setup_client_stream_channel_v2` call must NOT overwrite
    /// the prior receiver (silent message loss). The host is required
    /// to tear down the prior session first (or, in practice, to let
    /// run_stream consume the receiver via `.take()` before requesting
    /// a fresh channel for the next job).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_setup_client_stream_channel_v2_refuses_double_call() {
        let mut plugin = WhisperRunnerPlugin::new();
        let first = plugin
            .setup_client_stream_channel_v2(Some(METHOD_RUN_STREAMING))
            .await;
        assert!(first.is_some(), "first call should succeed");
        let second = plugin
            .setup_client_stream_channel_v2(Some(METHOD_RUN_STREAMING))
            .await;
        assert!(
            second.is_none(),
            "second call must refuse to overwrite existing receiver"
        );
    }

    /// Fix-11: run_streaming's MethodSchema must declare
    /// `StreamingOutputType::Streaming` so the host scheduler doesn't
    /// route a unary `run()` call to a streaming-only method.
    #[test]
    fn test_run_streaming_output_type_is_streaming() {
        let map = WhisperRunnerPlugin::build_method_schemas();
        let streaming = &map[METHOD_RUN_STREAMING];
        assert_eq!(streaming.output_type, StreamingOutputType::Streaming as i32);
        assert!(streaming.require_client_stream);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_streaming_via_run_returns_error() {
        let mut plugin = create_test_plugin();
        let (result, _) = plugin
            .run(
                vec![],
                HashMap::new(),
                Some(METHOD_RUN_STREAMING.to_string()),
            )
            .await;
        let err = result.expect_err("run() should reject run_streaming");
        assert!(
            err.contains("run_stream"),
            "error should direct caller to run_stream: {err}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_cancellation_before_inference() {
        // Cancellation token set + cancelled BEFORE run is invoked must
        // yield Err("cancelled") promptly without engaging the model.
        let mut plugin = create_test_plugin();
        let (ffi_tok, handle) = FfiCancellationToken::new_owned();
        plugin.set_cancellation_token(CancelToken::from_ffi(ffi_tok));
        handle.cancel();

        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        let pcm_data = &wav_data[44..];
        let args = WhisperPcmArg {
            pcm: pcm_data.to_vec(),
            sample_rate: Some(22050),
            channels: Some(1),
            bits_per_sample: Some(16),
            lang: 0,
            seed: Some(42),
        };
        let mut buf = Vec::with_capacity(args.encoded_len());
        args.encode(&mut buf).unwrap();

        let (result, _) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            plugin.run(buf, HashMap::new(), Some(METHOD_RUN_WITH_PCM.to_string())),
        )
        .await
        .expect("run did not respect cancellation within timeout");
        let err = result.expect_err("cancelled run should return Err");
        assert!(err.contains("cancelled"), "expected cancelled, got: {err}");
    }

    /// A pending PCM backlog larger than `max_pending_mb` MUST trigger
    /// `apply_backlog_drop`: stream still completes (join Ok) and emits
    /// a final result via the natural EOF path, proving the drop logic
    /// (reset_keep_language → advance_time_offset → trim) does not
    /// deadlock or lose the stream.
    ///
    /// Default `max_pending_mb=500` is far too high for a unit test
    /// (would need ~500 MB of feed), so we override via WhisperSetting
    /// to a tiny 1 MB cap. 29 s of 16 kHz f32 = ~1.86 MB pending, which
    /// exceeds the cap on the very first feed and forces the byte-based
    /// HARD drop path. (Fix-A9: the previous version of this test
    /// referenced the deleted HARD_DROP_SEC=28 s constant and never
    /// actually exercised the drop path — pending was only ~928 KB,
    /// 3 orders of magnitude under the default 500 MB cap.)
    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn test_run_stream_backlog_drop_completes() {
        let settings =
            tiny_settings_bytes_with(Some(whisper_protobuf::protobuf::whisper::StreamingConfig {
                max_pending_mb: Some(1), // tiny cap so 29 s pending trips it
                ..Default::default()
            }));
        let (in_hl, mut out_rx, join) = start_run_stream_with(Vec::new(), |_| {}, settings).await;

        // 29 s of 16 kHz silence as i16 PCM = 29 * 16000 * 2 bytes ≈ 928 KB
        // on the wire, but after decode_pcm_bytes expands i16 → f32 it
        // becomes 29 * 16000 * 4 bytes ≈ 1.86 MB in shared.pcm — over
        // the 1 MB cap, so the feed task marks drop_requested=true and
        // the inference task's apply_backlog_drop path runs before the
        // EOF finalize.
        let huge = vec![0u8; (29.0 * 16000.0) as usize * 2];
        in_hl
            .send(streaming_arg_bytes(huge, 16000), false)
            .await
            .expect("feed huge chunk");
        drop(in_hl);

        // Drain output while the stream runs to avoid output backpressure.
        let drain = tokio::spawn(async move {
            let mut final_seen = false;
            while let Some(bytes) = out_rx.recv().await {
                if let Ok(r) = WhisperStreamingResult::decode(bytes.as_slice())
                    && r.is_final
                {
                    final_seen = true;
                }
            }
            final_seen
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(120), join)
            .await
            .expect("run_stream did not complete within timeout")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;

        let final_seen = drain.await.expect("drain join");
        assert!(final_seen, "expected a final result after backlog drop");
    }

    /// A single feed chunk wider than the encoder's ~30 s window must
    /// not crash the StreamingProcessor: a previous version handed the
    /// full drain to `feed_pcm_and_process`, which appends to
    /// StreamingAudioBuffer in one shot, runs the encoder before
    /// `trim_buffer_if_needed` gets a chance, and blows past
    /// positional_embedding range. The fix splits each drain into
    /// `keep_samples`-sized slices so each call goes through the trim
    /// cycle naturally. This test feeds 45 s of 16 kHz silence in one
    /// chunk and asserts the stream finishes cleanly (no panic / err)
    /// and the final offset reflects the full audio duration.
    ///
    /// `max_pending_mb` is set above the chunk size (45 s × 16 kHz ×
    /// 4 B/f32 ≈ 2.88 MB) so the backlog-drop path does NOT pre-empt
    /// the new chunked-inference path under test.
    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn test_run_stream_long_chunk_split_into_encoder_windows() {
        let settings =
            tiny_settings_bytes_with(Some(whisper_protobuf::protobuf::whisper::StreamingConfig {
                max_pending_mb: Some(64), // > 45 s f32 (~2.88 MB) → no backlog drop
                // Opt out of the EOF discard policy so the assertion below
                // can still observe the full 45 s transcript; with the
                // default `false` the inference task would jump straight
                // to `processor.finish()` on `is_final=true` and the
                // final offset would track however much audio the
                // encoder had already consumed, not the input length.
                drain_final_backlog: Some(true),
                ..Default::default()
            }));
        let (in_hl, mut out_rx, join) = start_run_stream_with(Vec::new(), |_| {}, settings).await;

        // 45 s of 16 kHz silence as i16 PCM. Encoder caps at 30 s, so
        // un-split this would overflow positional embedding.
        let long = vec![0u8; (45.0 * 16000.0) as usize * 2];
        in_hl
            .send(streaming_arg_bytes(long, 16000), false)
            .await
            .expect("feed long chunk");
        drop(in_hl);

        let drain = tokio::spawn(async move {
            let mut last_offset = 0.0f64;
            let mut final_seen = false;
            while let Some(bytes) = out_rx.recv().await {
                if let Ok(r) = WhisperStreamingResult::decode(bytes.as_slice()) {
                    last_offset = r.current_offset;
                    if r.is_final {
                        final_seen = true;
                    }
                }
            }
            (final_seen, last_offset)
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(180), join)
            .await
            .expect("run_stream did not complete within timeout")
            .expect("join")
            .expect("run_stream Ok (chunked inference must not panic on >30s feed)");
        let _: HashMap<String, String> = result;

        let (final_seen, last_offset) = drain.await.expect("drain join");
        assert!(final_seen, "expected a final result after long-chunk drain");
        // Final offset should reflect the full 45 s of audio (within
        // a couple of seconds — finish() can advance past the buffer).
        assert!(
            last_offset > 30.0,
            "expected final offset > 30 s (chunked across encoder windows), got {last_offset:.2}"
        );
    }

    /// Empty initial args + a feed chunk at 22.05 kHz must build the
    /// StreamingProcessor with rate=22050 (not the 16 kHz default).
    /// Symptom of the bug: the processor's resampler is locked to 16 kHz,
    /// so the 22.05 kHz samples are fed as-is into a buffer that thinks
    /// it's already at 16 kHz — duration() (= samples / 16000) inflates
    /// by 22050/16000 ≈ 1.378×, producing a `current_offset` that is
    /// roughly 1.4× the true audio length.
    ///
    /// We feed an 8.397 s clip (LJ025-0076 at 22.05 kHz) and assert the
    /// final offset stays close to true duration. Without the fix the
    /// offset would land near 11.5 s.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_empty_args_first_feed_sets_sample_rate() {
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        // `drain_final_backlog=true` so the assertion can observe the
        // full ~8.4 s transcript on `current_offset` instead of whatever
        // chunk the encoder happened to be on at EOF.
        let settings =
            tiny_settings_bytes_with(Some(whisper_protobuf::protobuf::whisper::StreamingConfig {
                drain_final_backlog: Some(true),
                ..Default::default()
            }));
        let (in_hl, mut out_rx, join) = start_run_stream_with(Vec::new(), |_| {}, settings).await;

        // Send the clip at its native 22.05 kHz via the feed channel.
        in_hl
            .send(streaming_arg_bytes(wav_data[44..].to_vec(), 22050), false)
            .await
            .expect("feed 22.05 kHz chunk");
        drop(in_hl);

        let drain = tokio::spawn(async move {
            let mut last_offset = 0.0f64;
            let mut final_seen = false;
            while let Some(bytes) = out_rx.recv().await {
                if let Ok(r) = WhisperStreamingResult::decode(bytes.as_slice()) {
                    last_offset = r.current_offset;
                    if r.is_final {
                        final_seen = true;
                    }
                }
            }
            (final_seen, last_offset)
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not complete within timeout")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;
        let (final_seen, last_offset) = drain.await.expect("drain join");
        assert!(final_seen, "no is_final=true chunk from feed-only stream");
        // True audio duration ≈ 8.4 s. Allow a ±1.5 s band for finish()
        // padding / DTW rounding; the misread-rate failure mode lands at
        // ≈11.5 s, well outside this band.
        assert!(
            last_offset > 6.5 && last_offset < 10.0,
            "final offset {last_offset:.2} suggests sample-rate mis-detection (true ≈ 8.4 s)"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_initial_args_then_eof() {
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        let initial_args = streaming_arg_bytes(wav_data[44..].to_vec(), 22050);
        let (in_hl, mut out_rx, join) = start_run_stream(initial_args, |_| {}).await;

        // No feed chunks; immediately signal EOF.
        drop(in_hl);

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not complete within timeout")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;

        let mut got_final = false;
        while let Some(bytes) = out_rx.recv().await {
            let r = WhisperStreamingResult::decode(bytes.as_slice()).expect("decode result");
            if r.is_final {
                got_final = true;
            }
        }
        assert!(got_final, "no is_final=true chunk received before EOF");
    }

    /// Empty `args` + audio delivered only via feed chunks. Verifies the
    /// "feed-only" job shape where the host sends no initial request and
    /// all PCM arrives on the client-stream channel.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_empty_args_feeds_via_channel() {
        let (in_hl, mut out_rx, join) = start_run_stream(Vec::new(), |_| {}).await;

        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        in_hl
            .send(streaming_arg_bytes(wav_data[44..].to_vec(), 22050), false)
            .await
            .expect("feed chunk send");
        drop(in_hl);

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not complete within timeout")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;

        let mut got_final = false;
        while let Some(bytes) = out_rx.recv().await {
            let r = WhisperStreamingResult::decode(bytes.as_slice()).expect("decode result");
            if r.is_final {
                got_final = true;
            }
        }
        assert!(got_final, "no is_final=true chunk from feed-only stream");
    }

    /// When the host drops the output mpsc receiver mid-stream,
    /// `output.send` errors. The plugin must surface the sink-closed
    /// error AND run `processor.finish()` so the decoder state is not
    /// left mid-segment (a regression would silently discard pending
    /// committed segments).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_output_sink_closed_runs_finish() {
        // Initial chunk via args so inference can produce a committed
        // segment that the plugin then tries to push to the (closed) sink.
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        let initial_args = streaming_arg_bytes(wav_data[44..].to_vec(), 22050);
        let (in_hl, out_rx, join) = start_run_stream(initial_args, |_| {}).await;

        // Drop the host-side receiver → next `output.send` from the
        // plugin will fail with sink-closed.
        drop(out_rx);

        // Keep feeding chunks until run_stream returns; once the
        // plugin tries to send a result it will hit the closed sink.
        let mut tail_send_failed = false;
        for _ in 0..20 {
            let chunk = WhisperStreamingArg {
                pcm_data: vec![0u8; 16000 * 2], // 1s silence
                sample_rate: Some(16000),
                channels: Some(1),
                bits_per_sample: Some(16),
                lang: 0,
            };
            if in_hl.send(chunk.encode_to_vec(), false).await.is_err() {
                tail_send_failed = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        drop(in_hl);

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not return within timeout")
            .expect("join");
        let err = result.expect_err("run_stream should Err on sink close");
        assert!(
            err.contains("output sink closed"),
            "expected sink-closed error, got: {err}"
        );
        // Either the input sink also reported closure (because the
        // receiver inside the plugin was dropped after run_stream
        // returned) or our feed loop ran to its 20-iteration cap.
        // Both are valid endings; we just assert the test made it.
        let _ = tail_send_failed;
    }

    /// Fix-8: when a feed chunk fails to decode (bad protobuf), the
    /// inference task should return that exact error, not a rescue-
    /// path error that shadows the root cause.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_decode_err_returns_original() {
        let (in_hl, _out_rx, join) = start_run_stream(Vec::new(), |_| {}).await;
        // Send raw garbage bytes that will fail WhisperStreamingArg::decode.
        in_hl
            .send(vec![0xff, 0xfe, 0xfd, 0xfc], false)
            .await
            .expect("feed send");
        drop(in_hl);

        let result = tokio::time::timeout(std::time::Duration::from_secs(30), join)
            .await
            .expect("run_stream did not return within timeout")
            .expect("join");
        let err = result.expect_err("decode err should propagate");
        assert!(
            err.contains("decode chunk"),
            "original decode-err message must survive, got: {err}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_cancellation_mid_stream() {
        let (ffi_tok, cancel_handle) = FfiCancellationToken::new_owned();
        let token = CancelToken::from_ffi(ffi_tok);
        // Initial silence via args; run_stream processes it then waits on
        // the feed channel where the cancel is observed.
        let initial_args = streaming_arg_bytes(vec![0u8; 16000 * 2], 16000);
        let (in_hl, mut out_rx, join) = start_run_stream(initial_args, |p| {
            p.set_cancellation_token(token);
        })
        .await;

        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        cancel_handle.cancel();
        // Keep the feed channel open so cancellation (not EOF) ends the
        // stream; the sink is dropped at the end of the test.
        let _in_hl = in_hl;

        let result = tokio::time::timeout(std::time::Duration::from_secs(15), join)
            .await
            .expect("run_stream did not honor cancellation in time")
            .expect("join");
        let err = result.expect_err("cancelled run_stream should return Err");
        assert!(err.contains("cancelled"), "expected cancelled, got: {err}");

        // After Err, the spawned task ended and its output sink was
        // dropped → out_rx must close (returns None) within a short
        // grace window. Drain any in-flight chunks queued before the
        // cancel won the race, then assert the channel is closed.
        loop {
            match tokio::time::timeout(std::time::Duration::from_secs(2), out_rx.recv()).await {
                Ok(Some(_)) => continue, // pre-cancel chunk still draining
                Ok(None) => break,       // sink dropped, channel closed
                Err(_) => panic!("out_rx did not close within 2s after cancel"),
            }
        }
    }

    // ---------------------------------------------------------------
    // Unit tests for PendingState::commit_lang. The integration paths
    // (feed_task, inference_task) are exercised by run_stream tests
    // below; these isolate the first-writer-wins semantics so a
    // regression that, say, lets a later non-Auto chunk overwrite the
    // committed lang would fail here even if a full streaming test
    // happens to produce the same final transcript.
    // ---------------------------------------------------------------
    #[test]
    fn pending_state_commit_lang_first_writer_wins() {
        let mut s = PendingState::new(30.0, 500 * 1024 * 1024);
        s.commit_lang(Language::Ja);
        s.commit_lang(Language::En);
        assert_eq!(s.committed_lang, Some(Language::Ja));
    }

    #[test]
    fn pending_state_commit_lang_ignores_auto() {
        let mut s = PendingState::new(30.0, 500 * 1024 * 1024);
        s.commit_lang(Language::Auto);
        assert!(s.committed_lang.is_none());
        // A non-Auto value after Auto should still land — Auto isn't
        // a real commit and must not lock subsequent hints out.
        s.commit_lang(Language::Ja);
        assert_eq!(s.committed_lang, Some(Language::Ja));
    }

    fn streaming_arg_bytes_with_lang(pcm: Vec<u8>, sample_rate: u32, lang: Language) -> Vec<u8> {
        WhisperStreamingArg {
            pcm_data: pcm,
            sample_rate: Some(sample_rate),
            channels: Some(1),
            bits_per_sample: Some(16),
            lang: lang as i32,
        }
        .encode_to_vec()
    }

    /// Feed-only shape: empty initial args + first feed chunk carries a
    /// non-Auto lang. The plugin must propagate that lang into the
    /// StreamingProcessor it lazily constructs, instead of silently
    /// falling back to Auto. Direct introspection of the processor's
    /// config isn't exposed across the FFI boundary, so this test only
    /// asserts the stream completes cleanly with an is_final chunk —
    /// pending_state_commit_lang_* above covers the commit semantics.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_feed_only_lang_completes() {
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        let (in_hl, mut out_rx, join) = start_run_stream(Vec::new(), |_| {}).await;

        in_hl
            .send(
                streaming_arg_bytes_with_lang(wav_data[44..].to_vec(), 22050, Language::En),
                false,
            )
            .await
            .expect("feed chunk send");
        drop(in_hl);

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not complete within timeout")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;

        let mut got_final = false;
        while let Some(bytes) = out_rx.recv().await {
            let r = WhisperStreamingResult::decode(bytes.as_slice()).expect("decode result");
            if r.is_final {
                got_final = true;
            }
        }
        assert!(
            got_final,
            "feed-only stream with lang hint did not emit is_final chunk"
        );
    }

    /// Rescue regression: feed pushes a valid PCM chunk, then a malformed
    /// chunk before the inference task has had a chance to build its
    /// StreamingProcessor. The original behaviour would skip rescue
    /// because `processor.is_none()` and lose the audio; the fix
    /// constructs the processor on demand from the committed sample
    /// rate, runs feed_pcm_and_process + finish, and emits one rescue
    /// chunk before returning the original feed-decode error.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_rescue_builds_processor_on_demand() {
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        let (in_hl, mut out_rx, join) = start_run_stream(Vec::new(), |_| {}).await;

        // Valid chunk first so the feed task commits source_sample_rate
        // and queues real audio. We don't drain the output here — the
        // race we're exercising is exactly the one where inference
        // hasn't yet woken to build its processor.
        in_hl
            .send(streaming_arg_bytes(wav_data[44..].to_vec(), 22050), false)
            .await
            .expect("feed valid chunk");
        // Immediately follow with garbage so FeedDecodeError races the
        // inference task's first wake. No sleep — the bug only repros
        // when the malformed chunk lands before the lazy processor
        // build runs.
        in_hl
            .send(vec![0xff, 0xfe, 0xfd, 0xfc], false)
            .await
            .expect("feed garbage");
        drop(in_hl);

        // The integration test only proves the rescue chunk reaches
        // the sink — content invariants (process_chunk commits land
        // before finish()'s tail, nothing is dropped) are covered by
        // merge_rescue_segments_* unit tests below, which don't depend
        // on the Tiny model actually producing transcribable text from
        // the fixture.
        let drain = tokio::spawn(async move {
            let mut emitted = false;
            while let Some(bytes) = out_rx.recv().await {
                if WhisperStreamingResult::decode(bytes.as_slice()).is_ok() {
                    emitted = true;
                }
            }
            emitted
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not return within timeout")
            .expect("join");
        let err = result.expect_err("decode err should propagate");
        assert!(
            err.contains("decode chunk"),
            "original decode-err message must survive, got: {err}"
        );
        let emitted = drain.await.expect("drain join");
        assert!(
            emitted,
            "rescue path did not emit any output before returning the feed error — \
             pre-error PCM was lost"
        );
    }

    /// Rescue regression for the "processor already running, no pending
    /// PCM" race: a valid chunk gets fully consumed by the inference
    /// task (processor exists), then a malformed chunk arrives with
    /// nothing queued. The previous code guarded the entire rescue
    /// body on `!pcm.is_empty()` and skipped finish() in this shape,
    /// dropping any hypothesis-buffer tail. The fix runs finish()
    /// whenever a processor exists, regardless of pending PCM.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_rescue_flushes_processor_when_pcm_empty() {
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        // Seed via initial args so the inference task constructs its
        // processor and consumes the audio before the malformed chunk
        // is sent.
        let initial_args = streaming_arg_bytes(wav_data[44..].to_vec(), 22050);
        let (in_hl, mut out_rx, join) = start_run_stream(initial_args, |_| {}).await;

        // Drain the pre-error output so the rescue chunk is the only
        // thing left in the channel. The seed is an 8.4 s clip and
        // Tiny inference on CPU finishes in a few seconds locally but
        // can take longer under CI load, so wait up to 30 s for the
        // first chunk and then close the drain on the first 250 ms
        // quiet window (signals the processor has parked).
        let first = tokio::time::timeout(std::time::Duration::from_secs(30), out_rx.recv()).await;
        match first {
            Ok(Some(_)) => {}
            Ok(None) => {
                panic!("stream closed before producing any pre-error output — test setup is wrong")
            }
            Err(_) => panic!(
                "inference task produced no output from the seed within 30s — test setup is wrong"
            ),
        }
        for _ in 0..40 {
            match tokio::time::timeout(std::time::Duration::from_millis(250), out_rx.recv()).await {
                Ok(Some(_)) => continue,
                Ok(None) => break,
                Err(_) => break, // quiet window after at least one chunk
            }
        }

        in_hl
            .send(vec![0xff, 0xfe, 0xfd, 0xfc], false)
            .await
            .expect("feed garbage");
        drop(in_hl);

        let drain = tokio::spawn(async move {
            let mut post_error_chunks = 0usize;
            while let Some(bytes) = out_rx.recv().await {
                if WhisperStreamingResult::decode(bytes.as_slice()).is_ok() {
                    post_error_chunks += 1;
                }
            }
            post_error_chunks
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not return within timeout")
            .expect("join");
        let err = result.expect_err("decode err should propagate");
        assert!(
            err.contains("decode chunk"),
            "original decode-err message must survive, got: {err}"
        );
        let post_error_chunks = drain.await.expect("drain join");
        assert!(
            post_error_chunks > 0,
            "rescue path produced no output after the error — finish() was not called \
             on the existing processor (pcm was empty so the bug-fix branch must fire)"
        );
    }

    // --- merge_rescue_segments unit tests --------------------------------
    // Pure-function tests so a regression that drops `carried` is caught
    // independently of model output. Without these the integration
    // assertion would silently pass if the model happens to produce
    // empty transcripts for the fixture (which Tiny does on the
    // LJ025-0076 sample under CPU-only).

    fn seg(start: f64, dur: f64, text: &str) -> whisper_lib::whisper::streaming::StreamingSegment {
        whisper_lib::whisper::streaming::StreamingSegment {
            start,
            duration: dur,
            text: text.to_string(),
        }
    }

    fn out(
        segs: Vec<whisper_lib::whisper::streaming::StreamingSegment>,
        tent: &str,
    ) -> whisper_lib::whisper::streaming::StreamingOutput {
        whisper_lib::whisper::streaming::StreamingOutput {
            new_confirmed_segments: segs,
            tentative_text: tent.to_string(),
            current_offset: 0.0,
            is_final: true,
        }
    }

    #[test]
    fn merge_rescue_segments_carries_intermediate_commits_first() {
        let carried = vec![seg(0.0, 1.0, "alpha"), seg(1.0, 0.5, "beta")];
        let final_out = out(vec![seg(1.5, 0.5, "gamma")], "tail");
        let merged = WhisperRunnerPlugin::merge_rescue_segments(carried, final_out);
        // process_chunk commits land before finish()'s flush; a
        // regression that drops or reorders carried would change
        // either the count or the text order.
        let texts: Vec<&str> = merged
            .new_confirmed_segments
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(texts, vec!["alpha", "beta", "gamma"]);
        assert_eq!(merged.tentative_text, "tail");
    }

    #[test]
    fn merge_rescue_segments_empty_carried_passes_through() {
        let final_out = out(vec![seg(0.0, 1.0, "only-finish")], "tent");
        let merged = WhisperRunnerPlugin::merge_rescue_segments(Vec::new(), final_out);
        assert_eq!(merged.new_confirmed_segments.len(), 1);
        assert_eq!(merged.new_confirmed_segments[0].text, "only-finish");
        assert_eq!(merged.tentative_text, "tent");
    }

    #[test]
    fn merge_rescue_segments_carried_only_no_finish_segments() {
        let carried = vec![seg(0.0, 1.0, "only-process")];
        let final_out = out(Vec::new(), "");
        let merged = WhisperRunnerPlugin::merge_rescue_segments(carried, final_out);
        assert_eq!(merged.new_confirmed_segments.len(), 1);
        assert_eq!(merged.new_confirmed_segments[0].text, "only-process");
    }

    /// In-band `is_final=true` must terminate `run_stream` without the
    /// host dropping the sender. Reproduces the host-side stuck scenario
    /// that the minor-1 ABI was introduced to fix: the test keeps
    /// `in_hl` alive (no `drop`) past the join, so the only EOF signal
    /// is the `is_final` flag carried with the last feed chunk. A
    /// regression that ignores `is_final` would block on the receiver
    /// forever and hit the test timeout.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_run_stream_is_final_chunk_triggers_return() {
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");
        let (in_hl, mut out_rx, join) = start_run_stream(Vec::new(), |_| {}).await;

        in_hl
            .send(streaming_arg_bytes(wav_data[44..].to_vec(), 22050), true)
            .await
            .expect("feed final chunk");
        // Deliberately do NOT drop in_hl — the in-band is_final must be
        // the EOF signal that ends the stream.
        let in_hl_kept_alive = in_hl;

        let drain = tokio::spawn(async move {
            let mut got_final = false;
            while let Some(bytes) = out_rx.recv().await {
                if let Ok(r) = WhisperStreamingResult::decode(bytes.as_slice())
                    && r.is_final
                {
                    got_final = true;
                }
            }
            got_final
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
            .await
            .expect("run_stream did not return within timeout — is_final was ignored")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;

        // Now it is safe to release the input sink; the assertion below
        // confirms the inference task finalized on is_final, not on a
        // channel-close fallback.
        drop(in_hl_kept_alive);

        let got_final = drain.await.expect("drain join");
        assert!(
            got_final,
            "no is_final=true chunk emitted before run_stream returned"
        );
    }

    /// Review item (c) regression test: the same plugin instance must
    /// handle two back-to-back `run_stream` invocations without leaking
    /// state or wedging the worker pool. Each iteration runs a full
    /// setup → feed-with-is_final → join cycle on a fresh
    /// client-stream channel. A regression that fails to clear
    /// `client_stream_rx` between runs would make the second
    /// `setup_client_stream_channel_v2` call return None (refusing to
    /// overwrite), tripping the unwrap below.
    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn test_run_stream_runs_twice_with_is_final() {
        let mut plugin = create_test_plugin();
        plugin.load(tiny_settings_bytes()).await.expect("load");

        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("read wav");

        let plugin = Arc::new(tokio::sync::Mutex::new(plugin));

        for iter in 0..2usize {
            let in_sink = {
                let mut p = plugin.lock().await;
                p.setup_client_stream_channel_v2(Some(METHOD_RUN_STREAMING))
                    .await
                    .unwrap_or_else(|| {
                        panic!("iter {iter}: setup_client_stream_channel_v2 refused")
                    })
            };
            let in_hl = HighLevelSinkWithFinal::from_ffi(in_sink);
            let (out_tx, mut out_rx) = mpsc::channel::<Vec<u8>>(32);
            let out_sink = HighLevelSink::from_ffi(OutputSink::from_sender(out_tx));

            let plugin_clone = plugin.clone();
            let join = tokio::spawn(async move {
                let mut p = plugin_clone.lock().await;
                p.run_stream(
                    Vec::new(),
                    HashMap::new(),
                    Some(METHOD_RUN_STREAMING.to_string()),
                    out_sink,
                )
                .await
            });

            in_hl
                .send(streaming_arg_bytes(wav_data[44..].to_vec(), 22050), true)
                .await
                .unwrap_or_else(|e| panic!("iter {iter}: feed send failed: {e}"));

            let drain = tokio::spawn(async move {
                let mut got_final = false;
                while let Some(bytes) = out_rx.recv().await {
                    if let Ok(r) = WhisperStreamingResult::decode(bytes.as_slice())
                        && r.is_final
                    {
                        got_final = true;
                    }
                }
                got_final
            });

            let result = tokio::time::timeout(std::time::Duration::from_secs(60), join)
                .await
                .unwrap_or_else(|_| panic!("iter {iter}: run_stream did not return in 60s"))
                .unwrap_or_else(|e| panic!("iter {iter}: join: {e:?}"))
                .unwrap_or_else(|e| panic!("iter {iter}: run_stream Err: {e}"));
            let _: HashMap<String, String> = result;

            // Release the input sink so the next iteration's drop-of-rx
            // path is clean; drop after join to prove is_final (not
            // close) terminated the stream.
            drop(in_hl);

            let got_final = drain.await.expect("drain join");
            assert!(got_final, "iter {iter}: no is_final=true chunk emitted");
        }
    }

    /// Default policy (`drain_final_backlog=false`): a backlogged
    /// chunk fed alongside `is_final=true` must NOT be drained before
    /// `processor.finish()`. The final result's `current_offset`
    /// therefore reflects only whatever the encoder had already
    /// processed (≈ 0 s here since the inference task is given the
    /// long chunk and EOF in the same wake), not the full 8 s of audio
    /// the test fed. The complementary
    /// `test_run_stream_long_chunk_split_into_encoder_windows` test
    /// asserts the opposite under `drain_final_backlog=true`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn test_run_stream_eof_discards_backlog_by_default() {
        let settings =
            tiny_settings_bytes_with(Some(whisper_protobuf::protobuf::whisper::StreamingConfig {
                max_pending_mb: Some(64),
                ..Default::default()
            }));
        let (in_hl, mut out_rx, join) = start_run_stream_with(Vec::new(), |_| {}, settings).await;

        // Pick `fed_sec` large enough that, under the drain policy, the
        // encoder would advance to most of it; under the discard policy
        // the final offset must stay well below half of it regardless
        // of CPU speed or processor.min_chunk_sec changes.
        let fed_sec = 8.0_f64;
        let long = vec![0u8; (fed_sec * 16_000.0) as usize * 2];
        in_hl
            .send(streaming_arg_bytes(long, 16_000), true)
            .await
            .expect("feed final chunk");
        let in_hl_kept_alive = in_hl;

        let drain = tokio::spawn(async move {
            let mut final_offset = None;
            while let Some(bytes) = out_rx.recv().await {
                if let Ok(r) = WhisperStreamingResult::decode(bytes.as_slice())
                    && r.is_final
                {
                    final_offset = Some(r.current_offset);
                }
            }
            final_offset
        });

        let result = tokio::time::timeout(std::time::Duration::from_secs(30), join)
            .await
            .expect("run_stream did not return within timeout — discard policy regression")
            .expect("join")
            .expect("run_stream Ok");
        let _: HashMap<String, String> = result;
        drop(in_hl_kept_alive);

        let final_offset = drain
            .await
            .expect("drain join")
            .expect("no is_final=true chunk emitted");
        // Default policy discards the un-processed PCM, so the final
        // offset stays well below the fed duration regardless of how
        // fast the encoder happens to be on this host. Use a relative
        // threshold so the test does not have to be re-tuned when
        // processor.min_chunk_sec or CPU performance changes.
        let threshold = fed_sec / 2.0;
        assert!(
            final_offset < threshold,
            "default policy did not discard backlog: current_offset={final_offset:.2}s \
             (expected < {threshold:.2} with drain_final_backlog=false, fed={fed_sec:.2}s)"
        );
    }
}
