use std::sync::Arc;

use crate::{
    audio::trans::{AudioTensorProcessor, MelTensorProvider, PcmTensorProcessor},
    whisper::Decoder,
};
use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};
use candle_transformers::models::whisper::Config;
use candle_wrapper::models::token_id;
use serde::Deserialize;
use symphonia::core::io::MediaSource;
use whisper_lib::whisper::{
    model::WhisperLoaderImpl,
    segment::Segment,
    streaming::WhisperModelForStreaming,
    Task,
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
        let buf_sec = crate::whisper::CHUNK_LENGTH as f64;
        let n_mels = self.decoder.config().num_mel_bins;
        let processor = AudioTensorProcessor::new_by_data(
            self.device.clone(),
            data,
            ext,
            buf_sec,
            n_mels,
            params.n_tracks,
        )?;
        self.decode(processor, params)
    }

    pub fn decode_file(&mut self, input_file: &str, params: WhisperParams) -> Result<Vec<Segment>> {
        let n_mels = self.decoder.config().num_mel_bins;
        let buf_sec = crate::whisper::CHUNK_LENGTH as f64;
        let mut processor = AudioTensorProcessor::new_by_input(
            self.device.clone(),
            input_file.to_owned(),
            buf_sec,
            n_mels,
            params.n_tracks,
        )?;
        self.decode_with_provider(&mut processor, params)
    }

    pub fn decode(
        &mut self,
        mut processor: AudioTensorProcessor,
        params: WhisperParams,
    ) -> Result<Vec<Segment>> {
        self.decode_with_provider(&mut processor, params)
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
        let n_mels = self.decoder.config().num_mel_bins;
        let chunk_length = crate::whisper::CHUNK_LENGTH;
        let mut processor = PcmTensorProcessor::new(
            self.device.clone(),
            pcm_data,
            sample_rate,
            chunk_length,
            n_mels,
        )?;
        self.decode_with_provider(&mut processor, params)
    }

    /// Internal method for decoding with any MelTensorProvider.
    /// Reuses the Decoder instead of cloning model/tokenizer each time.
    fn decode_with_provider(
        &mut self,
        processor: &mut dyn MelTensorProvider,
        params: WhisperParams,
    ) -> Result<Vec<Segment>> {
        let mel = processor.get_current_mel_tensor()?;
        // Reset KV cache, RNG seed, and language_token before detection/decoding
        self.decoder.reset(params.seed, None);
        let language_token = match (self.is_multilingual, params.language.as_ref()) {
            (true, None) => Some(self.decoder.detect_language(&mel)?),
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
        let segs = self.decoder.run(processor)?;
        Ok(Self::merge_segs_with_ts(segs))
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

    fn merge_segs_with_ts(segs: Vec<Segment>) -> Vec<Segment> {
        if let Some(last) = segs.last() {
            if !last.has_timestamp_tokens() {
                return segs;
            }
        }
        // use seg.divide_and_merge to divide and merge segments
        segs.into_iter().fold(Vec::<Segment>::new(), |acc, seg| {
            let mut acc = acc;
            if let Some(last) = acc.pop() {
                let mut ls = last.divide_and_merge(&seg);
                if !ls.is_empty() {
                    acc.append(&mut ls);
                }
                acc
            } else {
                acc.append(&mut seg.divide_by_ts_str());
                acc
            }
        })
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
        self.decoder.model().reset_kv_cache();
    }

    fn config(&self) -> &Config {
        self.decoder.config()
    }
}
