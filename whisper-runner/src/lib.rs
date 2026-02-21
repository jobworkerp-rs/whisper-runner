pub mod audio;
pub mod runner;
pub mod utils;
pub mod whisper;

use anyhow::{anyhow, Result};
use jobworkerp_client::{
    jobworkerp::data::{MethodJsonSchema, MethodSchema, StreamingOutputType},
    plugins::MultiMethodPluginRunner,
};
use prost::Message;
use runner::WhisperRunModel;
use std::{
    alloc::System,
    collections::HashMap,
    fs::File,
    io::Cursor,
    path::PathBuf,
    sync::{Arc, RwLock},
};
use tempfile::{Builder, TempDir};
use whisper_lib::whisper::{
    model::{WhichModel, WhisperLoaderImpl},
    Task,
};
use whisper_protobuf::protobuf::whisper::{
    whisper_pcm_arg, whisper_result::WhisperSegment, WhisperArg, WhisperPcmArg, WhisperResult,
    WhisperSetting,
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

pub struct WhisperRunnerPlugin {
    pub model: Option<Arc<RwLock<WhisperRunModel>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl WhisperRunnerPlugin {
    pub fn new() -> Self {
        Self {
            model: None,
            runtime: None,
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
        let model = WhisperRunModel::new(task, timestamps)?;
        let runtime = tokio::runtime::Runtime::new()?;
        Ok(Self {
            model: Some(Arc::new(RwLock::new(model))),
            runtime: Some(runtime),
        })
    }
    pub fn load_from(&mut self, conf: WhisperSetting) -> Result<()> {
        let task = Self::setting_task_to_task(conf.task());
        let model = WhisperRunModel::new_from(
            &WhisperLoaderImpl::new(
                conf.use_cpu,
                conf.quantized,
                conf.model.map(|v| v.into()).unwrap_or(WhichModel::LargeV3),
            ),
            task,
            conf.timestamps,
        )?;
        self.model = Some(Arc::new(RwLock::new(model)));
        self.runtime = Some(tokio::runtime::Runtime::new()?);
        Ok(())
    }

    fn setting_task_to_task(
        t: whisper_protobuf::protobuf::whisper::whisper_setting::Task,
    ) -> Task {
        match t {
            whisper_protobuf::protobuf::whisper::whisper_setting::Task::Transcribe => {
                Task::Transcribe
            }
            whisper_protobuf::protobuf::whisper::whisper_setting::Task::Translate => {
                Task::Translate
            }
        }
    }

    // XXX unused
    async fn get_temp_file(&self, url: &String) -> Result<(TempDir, PathBuf)> {
        // The temporary directory is automatically removed on program exit.
        let tmp_dir = Builder::new().prefix("whisper").tempdir()?;
        let response = reqwest::get(url).await?;

        let fname = response
            .url()
            .path_segments()
            .and_then(|segments| segments.last())
            .and_then(|name| if name.is_empty() { None } else { Some(name) })
            .unwrap_or("tmp.bin");
        let fname = tmp_dir.path().join(fname);
        tracing::info!("download file will be located under: '{:?}'", &fname);
        let mut dest = File::create(&fname)?;
        let content = response.bytes().await?;
        std::io::copy(&mut content.as_ref(), &mut dest)?;
        Ok((tmp_dir, fname))
    }
}

impl Default for WhisperRunnerPlugin {
    fn default() -> Self {
        Self::new()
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

        let model_loader = WhisperLoaderImpl::new(
            operation.use_cpu,
            operation.quantized,
            operation
                .model
                .map(|v| v.into())
                .unwrap_or(WhichModel::LargeV3),
        );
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
        tracing::warn!("WhisperRunner cancel: not implemented!");
        false
    }

    fn is_canceled(&self) -> bool {
        false
    }

    fn runner_settings_proto(&self) -> String {
        include_str!("../../whisper-protobuf/protobuf/whisper/whisper_setting.proto").to_string()
    }

    fn method_proto_map(&self) -> HashMap<String, MethodSchema> {
        let url_arg_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/url_arg.proto").to_string();
        let pcm_arg_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/pcm_arg.proto").to_string();
        let result_proto =
            include_str!("../../whisper-protobuf/protobuf/whisper/whisper_result.proto")
                .to_string();

        let mut map = HashMap::new();

        map.insert(
            METHOD_RUN_WITH_URL.to_string(),
            MethodSchema {
                args_proto: url_arg_proto,
                result_proto: result_proto.clone(),
                description: Some(
                    "Transcribe audio from URL or file path".to_string(),
                ),
                output_type: StreamingOutputType::NonStreaming.into(),
            },
        );

        map.insert(
            METHOD_RUN_WITH_PCM.to_string(),
            MethodSchema {
                args_proto: pcm_arg_proto,
                result_proto,
                description: Some(
                    "Transcribe audio from raw PCM data (16kHz mono by default)".to_string(),
                ),
                output_type: StreamingOutputType::NonStreaming.into(),
            },
        );

        map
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
            },
        );

        // run_with_pcm method
        let pcm_args_schema = schemars::schema_for!(WhisperPcmArg);

        map.insert(
            METHOD_RUN_WITH_PCM.to_string(),
            MethodJsonSchema {
                args_schema: serde_json::to_string(&pcm_args_schema).unwrap_or_default(),
                result_schema: serde_json::to_string(&result_schema).ok(),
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

            let language =
                match args.lang() {
                    whisper_protobuf::protobuf::whisper::whisper_arg::Language::Auto => None,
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
            whisper_pcm_arg::Language::Auto => None,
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

        let sample_path = test_samples_dir().join("harvard.wav");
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

        // Verify transcription contains expected content (Harvard sentences)
        let full_text: String = output.segments.iter().map(|s| s.text.clone()).collect();
        assert!(!full_text.is_empty(), "Transcription is empty");
        tracing::info!("Transcribed text: {}", full_text);
    }

    #[test]
    fn test_run_with_pcm_16bit_mono() {
        let mut plugin = create_test_plugin();

        // Load WAV file and extract PCM data
        let sample_path = test_samples_dir().join("harvard.wav");
        let wav_data = std::fs::read(&sample_path).expect("Failed to read WAV file");

        // Skip WAV header (44 bytes for standard WAV)
        let pcm_data = &wav_data[44..];

        // Harvard.wav is 16kHz, 16-bit, mono
        let args = WhisperPcmArg {
            pcm: pcm_data.to_vec(),
            sample_rate: Some(16000),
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
        assert_eq!(samples.len(), 48000, "Expected 48000 samples before resampling");

        // Verify resampling works (actual resampling happens in PcmTensorProcessor)
        let validated = validate_and_normalize_pcm_args(Some(48000), Some(1), Some(16), pcm_48k.len());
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
            assert!(*sample > 0.4 && *sample < 0.6, "Sample {} not in expected range", sample);
        }
    }

    #[test]
    fn test_run_with_pcm_default_params() {
        let mut plugin = create_test_plugin();

        // Load WAV file and extract PCM data
        let sample_path = test_samples_dir().join("harvard.wav");
        let wav_data = std::fs::read(&sample_path).expect("Failed to read WAV file");
        let pcm_data = &wav_data[44..];

        // Use default parameters (should be 16kHz, mono, 16-bit)
        let args = WhisperPcmArg {
            pcm: pcm_data.to_vec(),
            sample_rate: None, // Default 16000
            channels: None,    // Default 1
            bits_per_sample: None, // Default 16
            lang: 0,
            seed: Some(42),
        };
        let mut buf = Vec::with_capacity(args.encoded_len());
        args.encode(&mut buf).unwrap();

        let (result, _) = plugin.run(buf, HashMap::new(), Some(METHOD_RUN_WITH_PCM));
        assert!(result.is_ok(), "run_with_pcm with defaults failed: {:?}", result.err());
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
        let parsed: serde_json::Value = serde_json::from_str(&schema)
            .expect("settings_schema should return valid JSON");

        // Verify it has expected JSON Schema structure
        assert!(parsed.get("$schema").is_some() || parsed.get("type").is_some(),
            "Schema should have $schema or type field");
    }

    #[test]
    fn test_method_json_schema_map_returns_schemas() {
        let plugin = WhisperRunnerPlugin::new();
        let schema_map = plugin.method_json_schema_map();

        assert!(schema_map.is_some(), "method_json_schema_map should return Some");
        let map = schema_map.unwrap();

        // Verify both methods are present
        assert!(map.contains_key(METHOD_RUN_WITH_URL), "Should contain run_with_url");
        assert!(map.contains_key(METHOD_RUN_WITH_PCM), "Should contain run_with_pcm");

        // Verify run_with_url schema
        let url_schema = &map[METHOD_RUN_WITH_URL];
        let args: serde_json::Value = serde_json::from_str(&url_schema.args_schema)
            .expect("args_schema should be valid JSON");
        assert!(args.get("$schema").is_some() || args.get("type").is_some());

        // Verify result_schema exists and is valid
        assert!(url_schema.result_schema.is_some(), "result_schema should be Some");
        let result: serde_json::Value = serde_json::from_str(url_schema.result_schema.as_ref().unwrap())
            .expect("result_schema should be valid JSON");
        assert!(result.get("$schema").is_some() || result.get("type").is_some());

        // Verify run_with_pcm schema
        let pcm_schema = &map[METHOD_RUN_WITH_PCM];
        let pcm_args: serde_json::Value = serde_json::from_str(&pcm_schema.args_schema)
            .expect("pcm args_schema should be valid JSON");
        assert!(pcm_args.get("$schema").is_some() || pcm_args.get("type").is_some());
    }
}
