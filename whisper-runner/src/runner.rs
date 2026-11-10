use std::sync::Arc;

use crate::{
    audio::{
        CHUNK_LENGTH,
        mel::MelConverter,
        source::{DecodedAudioSource, InMemoryPcmSource, PcmChunkProvider},
        window::PcmWindow,
    },
    whisper::Decoder,
};
use anyhow::{Result, anyhow};
use candle_core::{Device, Tensor};
use candle_transformers::models::whisper::Config;
use candle_wrapper::models::token_id;
use serde::Deserialize;
use symphonia::core::io::MediaSource;
use whisper_lib::whisper::{
    Task, device::bind_device_to_current_thread, model::WhisperLoaderImpl, segment::Segment,
    streaming::WhisperModelForStreaming,
};

#[derive(Debug, Deserialize, Clone)]
pub struct WhisperParams {
    /// The seed to use when generating random samples.
    pub seed: u64,

    /// Language.
    pub language: Option<String>,

    /// the track number for decode (for multiple audio track: default 0)
    pub n_tracks: usize,
}

pub struct WhisperRunModel {
    decoder: Decoder,
    device: Arc<Device>,
    /// multilingual model or not
    pub is_multilingual: bool,
}

impl WhisperRunModel {
    pub fn new(task: Task, timestamps: bool) -> Result<Self> {
        let model_loader = WhisperLoaderImpl::from_env()?;
        Self::new_from(&model_loader, task, timestamps)
    }
    pub fn new_from(
        model_loader: &WhisperLoaderImpl,
        task: Task,
        timestamps: bool,
    ) -> Result<Self> {
        let models = model_loader.load()?;
        let model = match models.model {
            candle_wrapper::models::ModelWrapper::Whisper(ww) => Ok(ww),
            m => Err(anyhow!("cannot apply this method to model: {:?}", m)),
        }?;
        let tokenizer = models.tokenizer;
        let device = Arc::new(models.device);
        let is_multilingual = model_loader.model.is_multilingual();

        // Build Decoder at load time to avoid repeated clone
        let decoder = Decoder::new(
            model,
            tokenizer,
            0, // seed will be reset before each run
            device.clone(),
            None, // language_token will be set before each run
            task,
            timestamps,
        )?;

        Ok(Self {
            decoder,
            device,
            is_multilingual,
        })
    }

    pub fn decode_input(
        &mut self,
        data: Box<dyn MediaSource>,
        ext: Option<&String>,
        params: WhisperParams,
    ) -> Result<Vec<Segment>> {
        let mut source =
            DecodedAudioSource::new_by_data(data, ext, CHUNK_LENGTH as f64, params.n_tracks)?;
        self.decode_with_provider(&mut source, params)
    }

    pub fn decode_file(&mut self, input_file: &str, params: WhisperParams) -> Result<Vec<Segment>> {
        let mut source = DecodedAudioSource::new_by_input(
            input_file.to_owned(),
            CHUNK_LENGTH as f64,
            params.n_tracks,
        )?;
        self.decode_with_provider(&mut source, params)
    }

    /// Decodes PCM audio data directly.
    ///
    /// # Arguments
    /// * `pcm_data` - Mono f32 samples normalized to [-1.0, 1.0]
    /// * `sample_rate` - Sample rate of the input PCM data
    /// * `params` - Whisper decoding parameters
    pub fn decode_pcm(
        &mut self,
        pcm_data: Vec<f32>,
        sample_rate: usize,
        params: WhisperParams,
    ) -> Result<Vec<Segment>> {
        let mut source = InMemoryPcmSource::new(pcm_data, sample_rate, CHUNK_LENGTH)?;
        self.decode_with_provider(&mut source, params)
    }

    /// Internal method for decoding with any PcmChunkProvider.
    /// Reuses the Decoder instead of cloning model/tokenizer each time.
    fn decode_with_provider(
        &mut self,
        source: &mut dyn PcmChunkProvider,
        params: WhisperParams,
    ) -> Result<Vec<Segment>> {
        // `decoder.reset` drops the previous run's KV cache, which may have
        // been allocated on another (tokio blocking) thread.
        self.bind_device()?;
        let mel = MelConverter::new(self.device.clone(), self.decoder.config().num_mel_bins);
        let mut window = PcmWindow::new(source);
        let Some(first) = window.next_window()? else {
            return Ok(vec![]);
        };
        // Reset KV cache, RNG seed, and language_token before detection/decoding
        self.decoder.reset(params.seed, None);
        let language_token = match (self.is_multilingual, params.language.as_ref()) {
            (true, None) => Some(self.decoder.detect_language(&mel.to_tensor(first)?)?),
            (false, None) => None,
            (true, Some(language)) => {
                match token_id(self.decoder.tokenizer(), &format!("<|{language}|>")) {
                    Ok(token_id) => Some(token_id),
                    Err(_) => anyhow::bail!("language {language} is not supported"),
                }
            }
            (false, Some(_)) => {
                anyhow::bail!("a language cannot be set for non-multilingual models")
            }
        };
        self.decoder.set_language_token(language_token);
        let segs = self.decoder.run(&mut window, &mel)?;
        Ok(Self::split_segs_by_ts(segs))
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    pub fn decoder_mut(&mut self) -> &mut Decoder {
        &mut self.decoder
    }

    /// Make the model's CUDA context current on this thread. Required before
    /// dropping device tensors allocated on another thread.
    fn bind_device(&self) -> Result<()> {
        bind_device_to_current_thread(&self.device)
    }

    /// Splits each window result at its timestamp tags. Windows already start
    /// at segment boundaries (see `Decoder::run`), so no cross-window merge is needed.
    fn split_segs_by_ts(segs: Vec<Segment>) -> Vec<Segment> {
        segs.into_iter()
            .flat_map(Segment::divide_by_ts_str)
            .collect()
    }
}

impl Drop for WhisperRunModel {
    fn drop(&mut self) {
        // Runs before the fields (model weights) are dropped; see
        // `bind_device_to_current_thread` for why this prevents a VRAM leak.
        if let Err(e) = self.bind_device() {
            tracing::warn!("failed to bind CUDA context before dropping whisper model: {e}");
        }
    }
}

impl WhisperModelForStreaming for WhisperRunModel {
    fn encoder_forward(&mut self, mel: &Tensor, flush: bool) -> candle_core::Result<Tensor> {
        self.decoder.model().encoder_forward(mel, flush)
    }

    fn decoder_forward(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: bool,
    ) -> candle_core::Result<Tensor> {
        self.decoder.model().decoder_forward(x, xa, flush)
    }

    fn decoder_forward_with_cross_attn(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: bool,
        alignment_layer_indices: &[usize],
    ) -> candle_core::Result<(Tensor, Vec<(usize, Tensor)>)> {
        self.decoder
            .model()
            .decoder_forward_with_cross_attn(x, xa, flush, alignment_layer_indices)
    }

    fn decoder_final_linear(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.decoder.model_ref().decoder_final_linear(x)
    }

    fn reset_kv_cache(&mut self) {
        // Drops device tensors, possibly as the first CUDA action on this thread.
        if let Err(e) = self.bind_device() {
            tracing::warn!("failed to bind CUDA context before resetting KV cache: {e}");
        }
        self.decoder.model().reset_kv_cache();
    }

    fn config(&self) -> &Config {
        self.decoder.config()
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_thread_tests {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::result;
    use whisper_lib::whisper::model::WhichModel;

    // tiny f32 weights occupy ~170 MiB; a leak frees close to nothing.
    const MIN_FREED_MIB: u64 = 100;

    /// `nvidia-smi --query-compute-apps` CSV; `None` when nvidia-smi is unavailable.
    fn query_compute_apps() -> Option<String> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// `None` distinguishes "not measurable" from "0 MiB": inside some
    /// containers nvidia-smi lists host PIDs or no processes at all, or
    /// reports usage as `[N/A]`.
    fn vram_mib_for_pid(csv: &str, pid: &str) -> Option<u64> {
        csv.lines()
            .filter_map(|l| {
                let mut it = l.split(',').map(str::trim);
                if it.next()? != pid {
                    return None;
                }
                it.next()?.parse::<u64>().ok()
            })
            .reduce(|a, b| a + b)
    }

    /// Per-process VRAM usage; `None` when it cannot be observed.
    fn process_vram_mib() -> Option<u64> {
        vram_mib_for_pid(&query_compute_apps()?, &std::process::id().to_string())
    }

    /// Usage after drop. The row disappears once the CUDA context itself is
    /// released, which means everything was freed.
    fn process_vram_mib_after_drop() -> u64 {
        process_vram_mib().unwrap_or(0)
    }

    fn gpu_ready() -> bool {
        candle_core::utils::cuda_is_available() && query_compute_apps().is_some()
    }

    fn skip_unmeasurable_vram() {
        eprintln!("skip: this process's VRAM usage is not visible to nvidia-smi");
    }

    fn load_tiny_on_gpu() -> WhisperRunModel {
        let loader = WhisperLoaderImpl::new(false, false, WhichModel::Tiny);
        WhisperRunModel::new_from(&loader, Task::Transcribe, false).expect("load tiny")
    }

    fn assert_freed(loaded: u64, dropped: u64) {
        let freed = loaded.saturating_sub(dropped);
        assert!(
            freed >= MIN_FREED_MIB,
            "VRAM not released: loaded={loaded} MiB, after drop={dropped} MiB"
        );
    }

    /// Reproduces issue #17: model built on one thread (as the plugin does
    /// via spawn_blocking) and dropped on a thread that never bound the
    /// CUDA context (as the host does).
    #[test]
    fn drop_on_thread_without_cuda_context_releases_vram() {
        if !gpu_ready() {
            eprintln!("skip: CUDA or nvidia-smi unavailable");
            return;
        }
        let model = std::thread::spawn(load_tiny_on_gpu).join().unwrap();
        let Some(loaded) = process_vram_mib() else {
            return skip_unmeasurable_vram();
        };
        run_on_fresh_thread(move || drop(model));
        assert_freed(loaded, process_vram_mib_after_drop());
    }

    /// Run `f` on a new thread that has no current CUDA context, as a tokio
    /// blocking thread or host thread would.
    fn run_on_fresh_thread<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        std::thread::spawn(move || {
            assert!(
                result::ctx::get_current().unwrap().is_none(),
                "precondition: thread must start without a current CUDA context"
            );
            f()
        })
        .join()
        .unwrap()
    }

    fn decode_sample(model: &mut WhisperRunModel) -> Result<Vec<Segment>> {
        let wav = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../samples/LJ025-0076.wav")
            .to_string_lossy()
            .into_owned();
        let params = WhisperParams {
            seed: 0,
            language: None,
            n_tracks: 0,
        };
        model.decode_file(&wav, params)
    }

    /// Model whose KV cache was populated on another thread.
    fn decoded_model_from_other_thread() -> WhisperRunModel {
        std::thread::spawn(|| {
            let mut model = load_tiny_on_gpu();
            decode_sample(&mut model).expect("first decode");
            model
        })
        .join()
        .unwrap()
    }

    /// The plugin runs each decode on a tokio blocking thread, and idle
    /// blocking threads are replaced. Decoding on a fresh thread first
    /// drops the previous run's KV cache there; that must not poison the
    /// context with CUDA_ERROR_INVALID_CONTEXT.
    #[test]
    fn decode_on_fresh_thread_after_previous_run_succeeds() {
        if !gpu_ready() {
            eprintln!("skip: CUDA or nvidia-smi unavailable");
            return;
        }
        let mut model = decoded_model_from_other_thread();
        let second = run_on_fresh_thread(move || decode_sample(&mut model).map(|segs| segs.len()));
        assert!(second.is_ok(), "second decode failed: {second:?}");
    }

    /// `reset_kv_cache` drops device tensors, so it must be safe as the first
    /// CUDA action on a thread. `StreamingProcessor::process_chunk` currently
    /// uploads the mel first, which binds incidentally; this guards against
    /// that order changing.
    #[test]
    fn streaming_reset_on_fresh_thread_then_encode_succeeds() {
        if !gpu_ready() {
            eprintln!("skip: CUDA or nvidia-smi unavailable");
            return;
        }
        let mut model = decoded_model_from_other_thread();
        let second = run_on_fresh_thread(move || {
            WhisperModelForStreaming::reset_kv_cache(&mut model);
            // Bypass decode_with_provider, which binds on its own.
            let n_mels = model.decoder.config().num_mel_bins;
            let mel = Tensor::zeros((1, n_mels, 3000), candle_core::DType::F32, &model.device)?;
            model.encoder_forward(&mel, true).map(|_| ())
        });
        assert!(second.is_ok(), "encoder after reset failed: {second:?}");
    }

    #[test]
    fn vram_mib_for_pid_returns_usage_of_matching_row() {
        let csv = "111, 50\n4242, 170\n";
        assert_eq!(vram_mib_for_pid(csv, "4242"), Some(170));
    }

    #[test]
    fn vram_mib_for_pid_sums_rows_across_gpus() {
        let csv = "4242, 170\n111, 50\n4242, 30\n";
        assert_eq!(vram_mib_for_pid(csv, "4242"), Some(200));
    }

    #[test]
    fn vram_mib_for_pid_is_none_when_process_not_listed() {
        assert_eq!(vram_mib_for_pid("111, 50\n", "4242"), None);
        assert_eq!(vram_mib_for_pid("", "4242"), None);
    }

    #[test]
    fn vram_mib_for_pid_does_not_match_pid_prefix() {
        assert_eq!(vram_mib_for_pid("42420, 170\n", "4242"), None);
    }

    #[test]
    fn vram_mib_for_pid_is_none_when_usage_unavailable() {
        assert_eq!(vram_mib_for_pid("4242, [N/A]\n", "4242"), None);
    }

    #[test]
    fn drop_on_loading_thread_releases_vram() {
        if !gpu_ready() {
            eprintln!("skip: CUDA or nvidia-smi unavailable");
            return;
        }
        let measured = std::thread::spawn(|| {
            let model = load_tiny_on_gpu();
            let loaded = process_vram_mib()?;
            drop(model);
            Some((loaded, process_vram_mib_after_drop()))
        })
        .join()
        .unwrap();
        let Some((loaded, dropped)) = measured else {
            return skip_unmeasurable_vram();
        };
        assert_freed(loaded, dropped);
    }
}
