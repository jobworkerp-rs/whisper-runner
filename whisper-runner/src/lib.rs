pub mod audio;
pub mod runner;
pub mod utils;
pub mod whisper;

use anyhow::{anyhow, Result};
use jobworkerp_client::plugins::PluginRunner;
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
    whisper_result::WhisperSegment, WhisperArg, WhisperResult, WhisperSetting,
};

use crate::runner::WhisperParams;
// impl From<whisper_protobuf::protobuf::whisper::WhisperOperation> for WhisperLoaderImpl {
//     fn from(op: WhisperOperation) -> Self {
//         Self {
//             use_cpu: op.use_cpu,
//             quantized: op.quantized,
//             model: op.model.map(|v| v.into()).unwrap_or(WhichModel::LargeV3),
//         }
//     }
// }

#[global_allocator]
static ALLOCATOR: System = System;

// suppress warn improper_ctypes_definitions
#[allow(improper_ctypes_definitions)]
#[no_mangle]
pub extern "C" fn load_plugin() -> Box<dyn PluginRunner + Send + Sync> {
    Box::new(WhisperRunnerPlugin::new())
}

#[no_mangle]
#[allow(improper_ctypes_definitions)]
pub extern "C" fn free_plugin(ptr: Box<dyn PluginRunner + Send + Sync>) {
    drop(ptr);
}

pub struct WhisperRunnerPlugin {
    pub model: Option<Arc<RwLock<WhisperRunModel>>>,
}
// static DATA: OnceCell<Bytes> = OnceCell::new();

impl WhisperRunnerPlugin {
    pub fn new() -> Self {
        Self { model: None }
    }
    pub fn new_by_env() -> Result<Self> {
        let model = WhisperRunModel::new()?;
        Ok(Self {
            model: Some(Arc::new(RwLock::new(model))),
        })
    }
    pub fn load_from(&mut self, conf: WhisperSetting) -> Result<Self> {
        let model = WhisperRunModel::new_from(&WhisperLoaderImpl::new(
            conf.use_cpu,
            conf.quantized,
            conf.model.map(|v| v.into()).unwrap_or(WhichModel::LargeV3),
        ))?;
        Ok(Self {
            model: Some(Arc::new(RwLock::new(model))),
        })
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

impl PluginRunner for WhisperRunnerPlugin {
    fn name(&self) -> String {
        // specify as same string as worker.operation
        String::from("Whisper")
    }
    fn load(&mut self, operation: Vec<u8>) -> Result<()> {
        let operation = whisper_protobuf::protobuf::whisper::WhisperSetting::decode(
            &mut Cursor::new(operation),
        )
        .map_err(|e| anyhow!("decode error: {}", e))?;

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
        )?)));
        Ok(())
    }
    fn runner_settings_proto(&self) -> String {
        include_str!("../../whisper-protobuf/protobuf/whisper/whisper_setting.proto").to_string()
    }
    fn job_args_proto(&self) -> String {
        include_str!("../../whisper-protobuf/protobuf/whisper/url_arg.proto").to_string()
    }
    fn result_output_proto(&self) -> Option<String> {
        Some(
            include_str!("../../whisper-protobuf/protobuf/whisper/whisper_result.proto")
                .to_string(),
        )
    }
    fn run(
        &mut self,
        arg: Vec<u8>,
        metadata: HashMap<String, String>,
    ) -> (Result<Vec<u8>>, HashMap<String, String>) {
        let res =
            || {
                if let Some(m) = self.model.clone() {
                    // let args = serde_json::from_slice::<WhisperArgs>(&arg)?;
                    let args = WhisperArg::decode(arg.as_slice())
                        .map_err(|e| anyhow!("decode error: {}", e))?;

                    let start = std::time::Instant::now();
                    // for async function
                    let model = m.clone();
                    tokio::runtime::Runtime::new()
                        .unwrap()
                        .block_on(async move {
                            let (_tmp_dir, path) = if args.url.trim().starts_with("http") {
                                tracing::info!("download file from url: {}", &args.url);
                                self.get_temp_file(&args.url).await?
                            } else {
                                tracing::info!("decode file: {}", &args.url);
                                (TempDir::new()?, PathBuf::from(&args.url))
                            };
                            let language = match args.lang() {
                        whisper_protobuf::protobuf::whisper::whisper_arg::Language::Auto => None,
                        l => Some(l.as_str_name().to_uppercase().to_string()),
                    };

                            let task = match args.task() {
                        whisper_protobuf::protobuf::whisper::whisper_arg::Task::Transcribe => {
                            Task::Transcribe
                        } // default
                        whisper_protobuf::protobuf::whisper::whisper_arg::Task::Translate => {
                            Task::Translate
                        }
                    };

                            let params = WhisperParams {
                                seed: args.seed.unwrap_or(rand::random::<u64>()),
                                language,
                                task,
                                timestamps: args.timestamps,
                                n_tracks: args.n_tracks.unwrap_or(0) as usize,
                            };
                            let segs = model
                                .write()
                                .map_err(|e| anyhow!("failed to lock model: {}", e))?
                                .decode_file(path.to_string_lossy().as_ref(), params)?;
                            tracing::info!(
                                "END OF WhisperRunner: elapsed seconds: {}",
                                start.elapsed().as_secs_f64()
                            );
                            let bin = WhisperResult {
                                segments: segs
                                    .into_iter()
                                    .map(|s| WhisperSegment {
                                        start: s.start,
                                        duration: s.duration,
                                        text: s.dr.text,
                                    })
                                    .collect(),
                            };
                            let mut buf = Vec::with_capacity(bin.encoded_len());
                            bin.encode(&mut buf).unwrap();
                            Ok(buf)
                        })
                } else {
                    Err(anyhow!("model is not loaded"))
                }
            };
        (res(), metadata)
    }
    fn cancel(&mut self) -> bool {
        tracing::warn!("WhisperRunner cancel: not implemented!");
        false
    }

    fn description(&self) -> String {
        "speech recognition".to_string()
    }

    fn is_canceled(&self) -> bool {
        false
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
