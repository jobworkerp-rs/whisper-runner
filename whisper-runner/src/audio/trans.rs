use std::sync::Arc;

use crate::audio::input::AudioNormalizedDecoder;
use crate::audio::resample::MyResampler;
use crate::audio::{HOP_LENGTH, N_FFT, SAMPLE_RATE};
use anyhow::Result;
use candle_core::{Device, Tensor};
use symphonia::core::io::MediaSource;
use whisper_lib::whisper::audio::{self, Float};

// Audio parameters.
static MEL_FILTERS80: once_cell::sync::Lazy<Vec<f32>> = once_cell::sync::Lazy::new(|| {
    let mel_bytes = include_bytes!("../../resources/melfilters.bytes");
    let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
    <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(mel_bytes, &mut mel_filters);
    mel_filters
});

static MEL_FILTERS128: once_cell::sync::Lazy<Vec<f32>> = once_cell::sync::Lazy::new(|| {
    let mel_bytes = include_bytes!("../../resources/melfilters128.bytes");
    let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
    <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(mel_bytes, &mut mel_filters);
    mel_filters
});

/// Common trait for mel tensor providers.
/// This allows the Decoder to work with different audio input sources.
///
/// # Implementation Notes
///
/// - `AudioTensorProcessor`: Reads from audio files/streams. `get_current_mel_tensor()`
///   initializes the decoder and returns the first chunk.
/// - `PcmTensorProcessor`: Processes in-memory PCM data. `get_current_mel_tensor()`
///   resets position and returns the first chunk (allows re-processing the same data).
pub trait MelTensorProvider {
    /// Gets the first mel spectrogram tensor and initializes processing state.
    ///
    /// # Behavior Differences
    ///
    /// - `AudioTensorProcessor`: Initializes the audio decoder and resampler.
    /// - `PcmTensorProcessor`: Resets position to 0, allowing re-processing of the same data.
    fn get_current_mel_tensor(&mut self) -> Result<Tensor>;

    /// Loads the next chunk of audio and returns its mel tensor.
    /// Returns None when all audio has been processed.
    fn load_next_mel_tensor(&mut self) -> Result<Option<Tensor>>;
}

pub struct AudioTensorProcessor {
    pub audio_normalized_decoder: AudioNormalizedDecoder,
    pub device: Arc<Device>,
    pub original_sample_rate: usize,
    pub n_mels: usize,
    mel_filters: &'static [f32],
    pub resampler: Option<MyResampler>,
    pub chunk_length: usize,
}
impl AudioTensorProcessor {

    pub fn new_by_data(
        device: Arc<Device>,
        data: Box<dyn MediaSource>,
        ext: Option<&String>,
        buf_sec: f64,
        n_mels: usize,
        n_tracks: usize,
    ) -> Result<Self> {
        let audio = AudioNormalizedDecoder::new_by_data(data, ext, buf_sec, n_tracks)?;
        Self::new(device, audio, buf_sec as usize, n_mels)
    }

    pub fn new_by_input(
        device: Arc<Device>,
        input: String,
        buf_sec: f64,
        n_mels: usize,
        n_tracks: usize,
    ) -> Result<Self> {
        let audio = AudioNormalizedDecoder::new(input, buf_sec, n_tracks)?;
        Self::new(device, audio, buf_sec as usize, n_mels)
    }
    pub fn new(
        device: Arc<Device>,
        audio: AudioNormalizedDecoder,
        chunk_length: usize,
        n_mels: usize,
    ) -> Result<Self> {
        let sample_rate = audio.spec.rate as usize; // 0 if not decoded yet
        let mel_filters = if n_mels == 128 {
            MEL_FILTERS128.as_slice() // v3
        } else {
            MEL_FILTERS80.as_slice()
        };
        Ok(Self {
            audio_normalized_decoder: audio,
            device,
            original_sample_rate: sample_rate,
            n_mels,
            mel_filters,
            resampler: None,
            chunk_length,
        })
    }
    fn get_resampled_buf(&mut self) -> Result<Option<Vec<f32>>> {
        let resampler = self.resampler.as_mut().unwrap();
        if let Some(sbuf) = self
            .audio_normalized_decoder
            .decode_buffered_fill_next(Some(self.chunk_length))?
        {
            let out = resampler.resample(sbuf.planes().planes()[0])?;
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }
    fn pcm_to_mel<T: Float + std::fmt::Display>(
        samples: &[T],
        filters: &[T],
        chunk_length: usize,
        n_mels: usize,
    ) -> anyhow::Result<Vec<T>> {
        let mel = audio::log_mel_spectrogram_(
            samples,
            filters,
            N_FFT,
            HOP_LENGTH,
            n_mels,
            false,
            chunk_length,
        );
        Ok(mel)
    }
}

impl MelTensorProvider for AudioTensorProcessor {
    fn get_current_mel_tensor(&mut self) -> Result<Tensor> {
        let sbuf = self.audio_normalized_decoder.get_buffer()?;
        let mut resmpl = MyResampler::new(sbuf.spec().rate as usize, SAMPLE_RATE);
        let buf = resmpl.resample(sbuf.planes().planes()[0])?;
        let mel = Self::pcm_to_mel(&buf, self.mel_filters, self.chunk_length, self.n_mels)?;
        let mel_len = mel.len();
        let mel = Tensor::from_vec(mel, (1, self.n_mels, mel_len / self.n_mels), &self.device)?;
        self.original_sample_rate = self.audio_normalized_decoder.spec.rate as usize;
        self.resampler = Some(resmpl);

        tracing::debug!("loaded mel: {:?}", mel.dims());
        Ok(mel)
    }

    fn load_next_mel_tensor(&mut self) -> Result<Option<Tensor>> {
        if let Some(sbuf) = self.get_resampled_buf()? {
            let mel = Self::pcm_to_mel(&sbuf, self.mel_filters, self.chunk_length, self.n_mels)?;
            let mel_len = mel.len();
            let mel = Tensor::from_vec(mel, (1, self.n_mels, mel_len / self.n_mels), &self.device)?;
            tracing::debug!("loaded mel: {:?}", mel.dims());
            Ok(Some(mel))
        } else {
            Ok(None)
        }
    }
}

/// PCM data processor for pre-loaded audio samples.
/// Unlike AudioTensorProcessor, this works with already-loaded PCM data in memory.
pub struct PcmTensorProcessor {
    device: Arc<Device>,
    n_mels: usize,
    mel_filters: &'static [f32],
    chunk_length: usize,
    /// Resampled 16kHz mono PCM data
    pcm_data: Vec<f32>,
    /// Current position in samples
    position: usize,
}

impl PcmTensorProcessor {
    /// Creates a new PcmTensorProcessor from raw PCM samples.
    ///
    /// # Arguments
    /// * `device` - Compute device for tensor operations
    /// * `pcm_data` - Mono f32 samples (will be resampled to 16kHz if needed)
    /// * `sample_rate` - Sample rate of input PCM data
    /// * `chunk_length` - Chunk length in seconds for processing
    /// * `n_mels` - Number of mel bands (80 for v1/v2, 128 for v3)
    pub fn new(
        device: Arc<Device>,
        pcm_data: Vec<f32>,
        sample_rate: usize,
        chunk_length: usize,
        n_mels: usize,
    ) -> Result<Self> {
        let mel_filters = if n_mels == 128 {
            MEL_FILTERS128.as_slice()
        } else {
            MEL_FILTERS80.as_slice()
        };

        // Resample to 16kHz if necessary
        let pcm_data = if sample_rate != SAMPLE_RATE {
            let mut resampler = MyResampler::new(sample_rate, SAMPLE_RATE);
            resampler.resample(&pcm_data)?
        } else {
            pcm_data
        };

        Ok(Self {
            device,
            n_mels,
            mel_filters,
            chunk_length,
            pcm_data,
            position: 0,
        })
    }

    /// Returns the number of samples per chunk at 16kHz.
    fn samples_per_chunk(&self) -> usize {
        self.chunk_length * SAMPLE_RATE
    }

    /// Converts PCM samples to mel spectrogram tensor.
    fn pcm_to_mel_tensor(&self, samples: &[f32]) -> Result<Tensor> {
        let mel = audio::log_mel_spectrogram_(
            samples,
            self.mel_filters,
            N_FFT,
            HOP_LENGTH,
            self.n_mels,
            false,
            self.chunk_length,
        );
        let mel_len = mel.len();
        let tensor = Tensor::from_vec(mel, (1, self.n_mels, mel_len / self.n_mels), &self.device)?;
        tracing::debug!("loaded mel: {:?}", tensor.dims());
        Ok(tensor)
    }
}

impl MelTensorProvider for PcmTensorProcessor {
    fn get_current_mel_tensor(&mut self) -> Result<Tensor> {
        // Reset position to start from the beginning (allows re-initialization)
        self.position = 0;

        let chunk_samples = self.samples_per_chunk();
        let end = std::cmp::min(self.position + chunk_samples, self.pcm_data.len());
        let samples = &self.pcm_data[self.position..end];
        self.position = end;

        self.pcm_to_mel_tensor(samples)
    }

    fn load_next_mel_tensor(&mut self) -> Result<Option<Tensor>> {
        if self.position >= self.pcm_data.len() {
            return Ok(None);
        }

        let chunk_samples = self.samples_per_chunk();
        let end = std::cmp::min(self.position + chunk_samples, self.pcm_data.len());
        let samples = &self.pcm_data[self.position..end];
        self.position = end;

        Ok(Some(self.pcm_to_mel_tensor(samples)?))
    }
}
