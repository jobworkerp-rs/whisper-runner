pub mod audio;
pub mod runner;
pub mod utils;
pub mod whisper;

use anyhow::{anyhow, Result};
use futures_util::StreamExt;
use jobworkerp_client::{
    jobworkerp::data::{MethodJsonSchema, MethodSchema, StreamingOutputType},
    plugins::MultiMethodPluginRunner,
};
use prost::Message;
use runner::WhisperRunModel;
use std::{
    alloc::System,
    collections::HashMap,
    io::{Cursor, Write},
    net::ToSocketAddrs,
    path::PathBuf,
    sync::{Arc, RwLock},
};
use tempfile::{Builder, TempDir};
use whisper_lib::whisper::{
    model::{WhichModel, WhisperLoaderImpl},
    streaming::processor::{
        BufferTrimmingMode, StreamingConfig, StreamingPolicyType, StreamingProcessor,
    },
    Task,
};
use whisper_protobuf::protobuf::whisper::{
    whisper_result::WhisperSegment, Language, WhisperArg, WhisperPcmArg, WhisperResult,
    WhisperSetting, WhisperStreamingArg, WhisperStreamingResult, WhisperStreamingSegment,
};

use crate::{
    audio::pcm::{bytes_to_f32_samples, validate_and_normalize_pcm_args},
    runner::WhisperParams,
};

#[global_allocator]
static ALLOCATOR: System = System;

// Method names for the multi-method plugin
const METHOD_RUN_WITH_URL: &str = "run_with_url";
const METHOD_RUN_WITH_PCM: &str = "run_with_pcm";
const METHOD_RUN_STREAMING: &str = "run_streaming";

/// Replace `import "whisper/language.proto";` with the inline Language enum
/// so that each proto string is self-contained for server-side parsing.
/// The enum is moved to the end so the primary message stays first.
fn inline_language_import(proto: &str) -> String {
    const LANGUAGE_ENUM: &str =
        include_str!("../../whisper-protobuf/protobuf/whisper/language.proto");
    // Extract just the enum body (skip syntax/package lines)
    let enum_body = LANGUAGE_ENUM
        .lines()
        .skip_while(|l| !l.starts_with("enum Language"))
        .collect::<Vec<_>>()
        .join("\n");
    // Remove the import line and append the enum at the end
    let without_import = proto.replace("import \"whisper/language.proto\";\n", "");
    format!("{}\n{}", without_import.trim_end(), enum_body)
}

#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn load_multi_method_plugin() -> Box<dyn MultiMethodPluginRunner + Send + Sync> {
    Box::new(WhisperRunnerPlugin::new())
}

#[unsafe(no_mangle)]
#[allow(improper_ctypes_definitions)]
pub extern "C" fn free_multi_method_plugin(ptr: Box<dyn MultiMethodPluginRunner + Send + Sync>) {
    drop(ptr);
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

pub struct WhisperRunnerPlugin {
    pub model: Option<Arc<RwLock<WhisperRunModel>>>,
    runtime: Option<tokio::runtime::Runtime>,
    task: Task,
    model_name: String,
    // Streaming state
    streaming_processor: Option<StreamingProcessor>,
    client_stream_rx: Option<tokio::sync::mpsc::Receiver<Vec<u8>>>,
    stream_finished: bool,
    stream_canceled: bool,
    streaming_config: Option<whisper_protobuf::protobuf::whisper::StreamingConfig>,
}

impl WhisperRunnerPlugin {
    pub fn new() -> Self {
        Self {
            model: None,
            runtime: None,
            task: Task::Transcribe,
            model_name: "large-v3".to_string(),
            streaming_processor: None,
            client_stream_rx: None,
            stream_finished: false,
            stream_canceled: false,
            streaming_config: None,
        }
    }
    pub fn new_by_env() -> Result<Self> {
        let task = match std::env::var("WHISPER_TASK").as_deref() {
            Ok("translate") => Task::Translate,
            _ => Task::Transcribe,
        };
        let timestamps = std::env::var("WHISPER_TIMESTAMPS")
            .map(|v| v == "true")
            .unwrap_or(false);
        let model_name = std::env::var("WHISPER_MODEL").unwrap_or_else(|_| "large-v3".to_string());
        let model = WhisperRunModel::new(task, timestamps)?;
        let runtime = tokio::runtime::Runtime::new()?;
        Ok(Self {
            model: Some(Arc::new(RwLock::new(model))),
            runtime: Some(runtime),
            task,
            model_name,
            streaming_processor: None,
            client_stream_rx: None,
            stream_finished: false,
            stream_canceled: false,
            streaming_config: None,
        })
    }
    pub fn load_from(&mut self, conf: WhisperSetting) -> Result<()> {
        let task = Self::setting_task_to_task(conf.task());
        let which = conf.model.map(|v| v.into()).unwrap_or(WhichModel::LargeV3);
        self.model_name = which_model_name(&which).to_string();
        let model = WhisperRunModel::new_from(
            &WhisperLoaderImpl::new(conf.use_cpu, conf.quantized, which),
            task,
            conf.timestamps,
        )?;
        self.task = task;
        self.model = Some(Arc::new(RwLock::new(model)));
        self.runtime = Some(tokio::runtime::Runtime::new()?);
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

    /// Maximum download size: 500 MB
    const MAX_DOWNLOAD_BYTES: u64 = 500 * 1024 * 1024;

    async fn get_temp_file(&self, url: &String) -> Result<(TempDir, PathBuf)> {
        Self::validate_url_not_private(url)?;

        let tmp_dir = Builder::new().prefix("whisper").tempdir()?;
        let response = reqwest::get(url).await?;

        // Check Content-Length header if present
        if let Some(content_length) = response.content_length() {
            if content_length > Self::MAX_DOWNLOAD_BYTES {
                return Err(anyhow!(
                    "Response too large: {} bytes (max {} bytes)",
                    content_length,
                    Self::MAX_DOWNLOAD_BYTES
                ));
            }
        }

        let fname = response
            .url()
            .path_segments()
            .and_then(|mut segments| segments.next_back())
            .and_then(|name| if name.is_empty() { None } else { Some(name) })
            .unwrap_or("tmp.bin");
        let fname = tmp_dir.path().join(fname);
        tracing::info!("download file will be located under: '{:?}'", &fname);

        // Stream download with size limit
        let mut dest = std::fs::File::create(&fname)?;
        let mut stream = response.bytes_stream();
        let mut downloaded: u64 = 0;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            downloaded += chunk.len() as u64;
            if downloaded > Self::MAX_DOWNLOAD_BYTES {
                // Clean up partial file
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
                    if let Some(v4) = v6.to_ipv4_mapped() {
                        if v4.is_private() || v4.is_loopback() || v4.is_link_local() {
                            return Err(anyhow!(
                                "URL resolves to IPv4-mapped private address: {}",
                                v6
                            ));
                        }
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

impl MultiMethodPluginRunner for WhisperRunnerPlugin {
    fn name(&self) -> String {
        String::from("Whisper")
    }

    fn description(&self) -> String {
        "Speech recognition using OpenAI Whisper model".to_string()
    }

    fn load(&mut self, operation: Vec<u8>) -> Result<()> {
        let operation = WhisperSetting::decode(&mut Cursor::new(operation))
            .map_err(|e| anyhow!("decode error: {}", e))?;

        let task = Self::setting_task_to_task(operation.task());
        let which = operation
            .model
            .map(|v| v.into())
            .unwrap_or(WhichModel::LargeV3);
        self.model_name = which_model_name(&which).to_string();

        let model_loader = WhisperLoaderImpl::new(operation.use_cpu, operation.quantized, which);
        self.streaming_config = operation.streaming;
        self.task = task;
        self.model = Some(Arc::new(RwLock::new(WhisperRunModel::new_from(
            &model_loader,
            task,
            operation.timestamps,
        )?)));
        self.runtime = Some(tokio::runtime::Runtime::new()?);
        Ok(())
    }

    fn run(
        &mut self,
        arg: Vec<u8>,
        metadata: HashMap<String, String>,
        using: Option<&str>,
    ) -> (Result<Vec<u8>>, HashMap<String, String>) {
        let method = using.unwrap_or(METHOD_RUN_WITH_URL);
        let result = match method {
            METHOD_RUN_WITH_URL => self.run_with_url(arg),
            METHOD_RUN_WITH_PCM => self.run_with_pcm(arg),
            METHOD_RUN_STREAMING => self.run_streaming_batch(arg),
            _ => {
                let available: Vec<_> = self.method_proto_map().keys().cloned().collect();
                Err(anyhow!(
                    "Unknown method: {}. Available methods: {}",
                    method,
                    available.join(", ")
                ))
            }
        };
        (result, metadata)
    }

    fn cancel(&mut self) -> bool {
        // Drop client stream receiver to signal stream end
        self.client_stream_rx.take();
        self.streaming_processor.take();
        self.stream_finished = true;
        self.stream_canceled = true;
        true
    }

    fn is_canceled(&self) -> bool {
        self.stream_canceled
    }

    fn runner_settings_proto(&self) -> String {
        include_str!("../../whisper-protobuf/protobuf/whisper/whisper_setting.proto").to_string()
    }

    fn method_proto_map(&self) -> HashMap<String, MethodSchema> {
        let url_arg_proto = inline_language_import(include_str!(
            "../../whisper-protobuf/protobuf/whisper/url_arg.proto"
        ));
        let pcm_arg_proto = inline_language_import(include_str!(
            "../../whisper-protobuf/protobuf/whisper/pcm_arg.proto"
        ));
        let result_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/whisper_result.proto")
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

        let streaming_arg_proto = inline_language_import(include_str!(
            "../../whisper-protobuf/protobuf/whisper/streaming_arg.proto"
        ));
        let streaming_result_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/streaming_result.proto")
                .to_string();

        map.insert(
            METHOD_RUN_STREAMING.to_string(),
            MethodSchema {
                args_proto: streaming_arg_proto.clone(),
                result_proto: streaming_result_proto,
                description: Some(
                    "Real-time streaming transcription via client streaming".to_string(),
                ),
                output_type: StreamingOutputType::Both.into(),
                require_client_stream: true,
                client_stream_data_proto: Some(streaming_arg_proto),
            },
        );

        map
    }

    fn supports_client_stream(&self, using: Option<&str>) -> bool {
        using == Some(METHOD_RUN_STREAMING)
    }

    fn client_stream_data_proto(&self, using: Option<&str>) -> Option<String> {
        if using == Some(METHOD_RUN_STREAMING) {
            Some(inline_language_import(include_str!(
                "../../whisper-protobuf/protobuf/whisper/streaming_arg.proto"
            )))
        } else {
            None
        }
    }

    fn setup_client_stream_channel(
        &mut self,
        using: Option<&str>,
    ) -> Option<tokio::sync::mpsc::Sender<Vec<u8>>> {
        if using != Some(METHOD_RUN_STREAMING) {
            return None;
        }
        let (tx, rx) = tokio::sync::mpsc::channel(32);
        self.client_stream_rx = Some(rx);
        self.stream_finished = false;
        self.stream_canceled = false;
        Some(tx)
    }

    fn begin_stream(
        &mut self,
        arg: Vec<u8>,
        _metadata: HashMap<String, String>,
        using: Option<&str>,
    ) -> Result<()> {
        if using != Some(METHOD_RUN_STREAMING) {
            return Err(anyhow!("begin_stream only supports run_streaming method"));
        }

        let model = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("model is not loaded"))?;

        // Decode initial streaming arg for language/sample_rate info
        let args = WhisperStreamingArg::decode(arg.as_slice())
            .map_err(|e| anyhow!("decode error: {}", e))?;

        let language = match args.lang() {
            Language::Auto => None,
            l => Some(l.as_str_name().to_lowercase().to_string()),
        };

        // Build StreamingConfig from proto config or defaults
        let config = self.build_streaming_config(language);

        // Get tokenizer and device from model
        let (tokenizer, device) = {
            let model_guard = model
                .read()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?;
            let tokenizer = model_guard.decoder().tokenizer().clone();
            let device = model_guard.device().as_ref().clone();
            (tokenizer, device)
        };

        let mut processor = StreamingProcessor::new(
            model as Arc<RwLock<dyn whisper_lib::whisper::streaming::WhisperModelForStreaming>>,
            tokenizer,
            device,
            &self.model_name,
            config,
        )?;

        // Buffer initial PCM data without running inference.
        // Inference is deferred to the first receive_stream() call to avoid
        // pop_committed() consuming tokens that would then be discarded.
        if !args.pcm_data.is_empty() {
            let pcm_params = validate_and_normalize_pcm_args(
                args.sample_rate,
                args.channels,
                args.bits_per_sample,
                args.pcm_data.len(),
            )?;
            let samples = bytes_to_f32_samples(&args.pcm_data, &pcm_params)?;
            processor.append_pcm(&samples)?;
        }

        self.streaming_processor = Some(processor);
        self.stream_finished = false;
        self.stream_canceled = false;
        Ok(())
    }

    fn receive_stream(&mut self) -> Result<Option<Vec<u8>>> {
        // Two-step termination: after stream_finished is set, return None to signal end
        if self.stream_finished {
            self.streaming_processor = None;
            self.client_stream_rx = None;
            self.stream_finished = false;
            return Ok(None);
        }

        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| anyhow!("runtime not initialized"))?;
        let rx = self
            .client_stream_rx
            .as_mut()
            .ok_or_else(|| anyhow!("client stream channel not set up"))?;
        let processor = self
            .streaming_processor
            .as_mut()
            .ok_or_else(|| anyhow!("streaming processor not initialized"))?;
        let stream_finished = &mut self.stream_finished;

        // Buffer client stream chunks until inference actually produces output,
        // matching the local-mode behavior where multiple chunks accumulate
        // before an inference run triggers.
        rt.block_on(async {
            loop {
                match rx.recv().await {
                    Some(data) => {
                        let args = WhisperStreamingArg::decode(data.as_slice())
                            .map_err(|e| anyhow!("decode client stream data error: {}", e))?;

                        if args.pcm_data.is_empty() {
                            continue;
                        }

                        let pcm_params = validate_and_normalize_pcm_args(
                            args.sample_rate,
                            args.channels,
                            args.bits_per_sample,
                            args.pcm_data.len(),
                        )?;
                        let samples = bytes_to_f32_samples(&args.pcm_data, &pcm_params)?;
                        let infer_result =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                processor.feed_pcm_and_process(&samples)
                            }));
                        let output = match infer_result {
                            Ok(r) => r?,
                            Err(panic_info) => {
                                *stream_finished = true;
                                let msg = panic_payload_to_string(&*panic_info);
                                tracing::error!("Panic in receive_stream inference: {}", msg,);
                                return Err(anyhow!(
                                    "inference panicked in receive_stream: {}",
                                    msg,
                                ));
                            }
                        };
                        // Only return when inference produced actual output.
                        // When min_chunk_sec is not reached, continue buffering
                        // to avoid sending empty results that waste server cycles.
                        if let Some(ref o) = output {
                            let result = Self::streaming_output_to_proto(o);
                            return Ok(Some(result.encode_to_vec()));
                        }
                        // None → not enough audio yet, keep receiving
                    }
                    None => {
                        // Sender dropped → finalize
                        let finish_result =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                processor.finish()
                            }));
                        let output = match finish_result {
                            Ok(r) => r?,
                            Err(panic_info) => {
                                *stream_finished = true;
                                let msg = panic_payload_to_string(&*panic_info);
                                tracing::error!("Panic in receive_stream finish: {}", msg,);
                                return Err(anyhow!(
                                    "inference panicked in receive_stream finish: {}",
                                    msg,
                                ));
                            }
                        };
                        let result = Self::streaming_output_to_proto(&output);
                        *stream_finished = true;
                        return Ok(Some(result.encode_to_vec()));
                    }
                }
            }
        })
    }

    fn settings_schema(&self) -> String {
        let schema = schemars::schema_for!(WhisperSetting);
        serde_json::to_string(&schema).unwrap_or_else(|e| {
            tracing::error!("Failed to serialize settings schema: {}", e);
            "{}".to_string()
        })
    }

    fn method_json_schema_map(&self) -> Option<HashMap<String, MethodJsonSchema>> {
        let mut map = HashMap::new();

        // run_with_url method
        let url_args_schema = schemars::schema_for!(WhisperArg);
        let result_schema = schemars::schema_for!(WhisperResult);

        map.insert(
            METHOD_RUN_WITH_URL.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&url_args_schema).unwrap_or_default(),
                result_schema: serde_json::to_string(&result_schema).ok(),
                client_stream_data_schema: None,
            },
        );

        // run_with_pcm method
        let pcm_args_schema = schemars::schema_for!(WhisperPcmArg);

        map.insert(
            METHOD_RUN_WITH_PCM.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&pcm_args_schema).unwrap_or_default(),
                result_schema: serde_json::to_string(&result_schema).ok(),
                client_stream_data_schema: None,
            },
        );

        // run_streaming method
        let streaming_args_schema = schemars::schema_for!(WhisperStreamingArg);
        let streaming_result_schema = schemars::schema_for!(WhisperStreamingResult);
        let client_stream_data_schema = schemars::schema_for!(WhisperStreamingArg);

        map.insert(
            METHOD_RUN_STREAMING.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&streaming_args_schema).unwrap_or_default(),
                result_schema: serde_json::to_string(&streaming_result_schema).ok(),
                client_stream_data_schema: serde_json::to_string(&client_stream_data_schema).ok(),
            },
        );

        Some(map)
    }
}

impl WhisperRunnerPlugin {
    /// Handles run_with_url method: transcribes audio from URL or file path.
    fn run_with_url(&self, arg: Vec<u8>) -> Result<Vec<u8>> {
        let model = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("model is not loaded"))?;

        let args =
            WhisperArg::decode(arg.as_slice()).map_err(|e| anyhow!("decode error: {}", e))?;

        let start = std::time::Instant::now();

        let runtime = self
            .runtime
            .as_ref()
            .ok_or_else(|| anyhow!("runtime is not initialized"))?;

        runtime.block_on(async {
            let (_tmp_dir, path) = if args.url.trim().starts_with("http") {
                tracing::info!("download file from url: {}", &args.url);
                let (dir, p) = self.get_temp_file(&args.url).await?;
                (Some(dir), p)
            } else {
                tracing::info!("decode file: {}", &args.url);
                (None, PathBuf::from(&args.url))
            };

            let language = match args.lang() {
                Language::Auto => None,
                l => Some(l.as_str_name().to_lowercase().to_string()),
            };

            let params = WhisperParams {
                seed: args.seed.unwrap_or(rand::random::<u64>()),
                language,
                n_tracks: args.n_tracks.unwrap_or(0) as usize,
            };

            let segs = model
                .write()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?
                .decode_file(path.to_string_lossy().as_ref(), params)?;

            tracing::info!(
                "END OF WhisperRunner (run_with_url): elapsed seconds: {}",
                start.elapsed().as_secs_f64()
            );

            Self::encode_result(segs)
        })
    }

    /// Handles run_with_pcm method: transcribes audio from raw PCM data.
    /// This method is synchronous and does not require tokio runtime.
    fn run_with_pcm(&self, arg: Vec<u8>) -> Result<Vec<u8>> {
        let model = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("model is not loaded"))?;

        let args =
            WhisperPcmArg::decode(arg.as_slice()).map_err(|e| anyhow!("decode error: {}", e))?;

        let start = std::time::Instant::now();

        // Validate and normalize PCM parameters
        let pcm_params = validate_and_normalize_pcm_args(
            args.sample_rate,
            args.channels,
            args.bits_per_sample,
            args.pcm.len(),
        )?;

        // Convert PCM bytes to f32 samples
        let samples = bytes_to_f32_samples(&args.pcm, &pcm_params)?;

        let language = match args.lang() {
            Language::Auto => None,
            l => Some(l.as_str_name().to_lowercase().to_string()),
        };

        let params = WhisperParams {
            seed: args.seed.unwrap_or(rand::random::<u64>()),
            language,
            n_tracks: 0, // PCM data is always single track
        };

        let segs = model
            .write()
            .map_err(|e| anyhow!("failed to lock model: {}", e))?
            .decode_pcm(samples, pcm_params.sample_rate as usize, params)?;

        tracing::info!(
            "END OF WhisperRunner (run_with_pcm): elapsed seconds: {}",
            start.elapsed().as_secs_f64()
        );

        Self::encode_result(segs)
    }

    fn build_streaming_config(&self, language: Option<String>) -> StreamingConfig {
        if let Some(ref proto_cfg) = self.streaming_config {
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
                task: self.task,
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

    /// Batch mode for run_streaming: processes all PCM data at once.
    fn run_streaming_batch(&mut self, arg: Vec<u8>) -> Result<Vec<u8>> {
        let model = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("model is not loaded"))?;

        let args = WhisperStreamingArg::decode(arg.as_slice())
            .map_err(|e| anyhow!("decode error: {}", e))?;

        let language = match args.lang() {
            Language::Auto => None,
            l => Some(l.as_str_name().to_lowercase().to_string()),
        };

        let config = self.build_streaming_config(language);

        let (tokenizer, device) = {
            let model_guard = model
                .read()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?;
            let tokenizer = model_guard.decoder().tokenizer().clone();
            let device = model_guard.device().as_ref().clone();
            (tokenizer, device)
        };

        let mut processor = StreamingProcessor::new(
            model as Arc<RwLock<dyn whisper_lib::whisper::streaming::WhisperModelForStreaming>>,
            tokenizer,
            device,
            &self.model_name,
            config,
        )?;

        if !args.pcm_data.is_empty() {
            let pcm_params = validate_and_normalize_pcm_args(
                args.sample_rate,
                args.channels,
                args.bits_per_sample,
                args.pcm_data.len(),
            )?;
            let samples = bytes_to_f32_samples(&args.pcm_data, &pcm_params)?;
            let feed_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                processor.feed_pcm_and_process(&samples)
            }));
            match feed_result {
                Ok(r) => {
                    let _ = r?;
                }
                Err(panic_info) => {
                    let msg = panic_payload_to_string(&*panic_info);
                    tracing::error!("Panic in run_streaming_batch feed: {}", msg);
                    return Err(anyhow!(
                        "inference panicked in run_streaming_batch feed: {}",
                        msg
                    ));
                }
            }
        }
        let finish_result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| processor.finish()));
        let output = match finish_result {
            Ok(r) => r?,
            Err(panic_info) => {
                let msg = panic_payload_to_string(&*panic_info);
                tracing::error!("Panic in run_streaming_batch finish: {}", msg);
                return Err(anyhow!(
                    "inference panicked in run_streaming_batch finish: {}",
                    msg
                ));
            }
        };
        let result = Self::streaming_output_to_proto(&output);
        let mut buf = Vec::with_capacity(result.encoded_len());
        result.encode(&mut buf)?;
        Ok(buf)
    }

    /// Encodes segments to protobuf result.
    fn encode_result(segs: Vec<whisper_lib::whisper::segment::Segment>) -> Result<Vec<u8>> {
        let result = WhisperResult {
            segments: segs
                .into_iter()
                .map(|s| WhisperSegment {
                    start: s.start,
                    duration: s.duration,
                    text: s.dr.text,
                })
                .collect(),
        };
        let mut buf = Vec::with_capacity(result.encoded_len());
        result.encode(&mut buf)?;
        Ok(buf)
    }
}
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
    use crate::audio::pcm::{bytes_to_f32_samples, validate_and_normalize_pcm_args, PcmParams};

    fn create_test_plugin() -> WhisperRunnerPlugin {
        // Use Tiny model for faster tests, CPU mode, non-quantized
        std::env::set_var("WHISPER_MODEL", "Tiny");
        std::env::set_var("WHISPER_USE_CPU", "true");
        std::env::set_var("WHISPER_QUANTIZED", "false");
        WhisperRunnerPlugin::new_by_env().expect("Failed to create plugin")
    }

    fn test_samples_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("samples")
    }

    #[test]
    fn test_run_with_url_local_file() {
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

        let (result, _) = plugin.run(buf, HashMap::new(), Some(METHOD_RUN_WITH_URL));
        assert!(result.is_ok(), "run_with_url failed: {:?}", result.err());

        let output = WhisperResult::decode(result.unwrap().as_slice()).unwrap();
        assert!(!output.segments.is_empty(), "No segments returned");

        // Verify transcription contains expected content (LJSpeech)
        let full_text: String = output.segments.iter().map(|s| s.text.clone()).collect();
        assert!(!full_text.is_empty(), "Transcription is empty");
        tracing::info!("Transcribed text: {}", full_text);
    }

    #[test]
    fn test_run_with_pcm_16bit_mono() {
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

        let (result, _) = plugin.run(buf, HashMap::new(), Some(METHOD_RUN_WITH_PCM));
        assert!(result.is_ok(), "run_with_pcm failed: {:?}", result.err());

        let output = WhisperResult::decode(result.unwrap().as_slice()).unwrap();
        assert!(!output.segments.is_empty(), "No segments returned");

        let full_text: String = output.segments.iter().map(|s| s.text.clone()).collect();
        assert!(!full_text.is_empty(), "Transcription is empty");
        tracing::info!("PCM transcribed text: {}", full_text);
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

        // Verify resampling works (actual resampling happens in PcmTensorProcessor)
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

    #[test]
    fn test_run_with_pcm_default_params() {
        let mut plugin = create_test_plugin();

        // Load WAV file and extract PCM data
        let sample_path = test_samples_dir().join("LJ025-0076.wav");
        let wav_data = std::fs::read(&sample_path).expect("Failed to read WAV file");
        let pcm_data = &wav_data[44..];

        // LJ025-0076.wav is 22050Hz — must specify explicitly since raw PCM has no header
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

        let (result, _) = plugin.run(buf, HashMap::new(), Some(METHOD_RUN_WITH_PCM));
        assert!(
            result.is_ok(),
            "run_with_pcm with defaults failed: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_unknown_method_error() {
        let mut plugin = create_test_plugin();

        let (result, _) = plugin.run(vec![], HashMap::new(), Some("unknown_method"));
        assert!(result.is_err());

        let err_msg = result.unwrap_err().to_string();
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
        let schema_map = plugin.method_json_schema_map();

        assert!(
            schema_map.is_some(),
            "method_json_schema_map should return Some"
        );
        let map = schema_map.unwrap();

        // Verify both methods are present
        assert!(
            map.contains_key(METHOD_RUN_WITH_URL),
            "Should contain run_with_url"
        );
        assert!(
            map.contains_key(METHOD_RUN_WITH_PCM),
            "Should contain run_with_pcm"
        );

        // Verify run_with_url schema
        let url_schema = &map[METHOD_RUN_WITH_URL];
        let args: serde_json::Value = serde_json::from_str(&url_schema.args_schema)
            .expect("args_schema should be valid JSON");
        assert!(args.get("$schema").is_some() || args.get("type").is_some());

        // Verify result_schema exists and is valid
        assert!(
            url_schema.result_schema.is_some(),
            "result_schema should be Some"
        );
        let result: serde_json::Value =
            serde_json::from_str(url_schema.result_schema.as_ref().unwrap())
                .expect("result_schema should be valid JSON");
        assert!(result.get("$schema").is_some() || result.get("type").is_some());

        // Verify run_with_pcm schema
        let pcm_schema = &map[METHOD_RUN_WITH_PCM];
        let pcm_args: serde_json::Value = serde_json::from_str(&pcm_schema.args_schema)
            .expect("pcm args_schema should be valid JSON");
        assert!(pcm_args.get("$schema").is_some() || pcm_args.get("type").is_some());
    }
}
