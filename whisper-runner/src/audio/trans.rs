use std::sync::Arc;

use crate::audio::input::AudioNormalizedDecoder;
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use symphonia::core::io::MediaSource;
use whisper_lib::whisper::audio::{self, Float};

use super::resample::MyResampler;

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
    const N_FFT: usize = 400;
    // const N_MELS: usize = 80;
    pub const SAMPLE_RATE: usize = 16000;
    pub const HOP_LENGTH: usize = 160;

    pub fn new_by_data(
        device: Arc<Device>,
        data: Box<dyn MediaSource>,
        ext: Option<&String>,
        buf_sec: u64,
        n_mels: usize,
        n_tracks: usize,
    ) -> Result<Self> {
        let audio = AudioNormalizedDecoder::new_by_data(data, ext, buf_sec, n_tracks)?;
        Self::new(device, audio, buf_sec as usize, n_mels)
    }

    pub fn new_by_input(
        device: Arc<Device>,
        input: String,
        buf_sec: u64,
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
    // initialize buffer and resampler
    pub fn get_current_mel_tensor(&mut self) -> Result<Tensor> {
        let sbuf = self.audio_normalized_decoder.get_buffer()?;
        // let mel = Self::pcm_to_mel(&sbuf.planes().planes()[0].to_vec(), MEL_FILTERS.as_slice())?;
        let mut resmpl = MyResampler::new(sbuf.spec().rate as usize, Self::SAMPLE_RATE);
        let buf = resmpl.resample(sbuf.planes().planes()[0])?;
        // for test to hear the resampled audio
        // self.write_wav(&"test.wav".to_string(), &buf.to_vec())?;
        let mel = Self::pcm_to_mel(&buf, self.mel_filters, self.chunk_length, self.n_mels)?;
        let mel_len = mel.len();
        let mel = Tensor::from_vec(mel, (1, self.n_mels, mel_len / self.n_mels), &self.device)?;
        self.original_sample_rate = self.audio_normalized_decoder.spec.rate as usize;
        self.resampler = Some(resmpl);

        tracing::debug!("loaded mel: {:?}", mel.dims());
        Ok(mel)
    }
    pub fn load_next_mel_tensor(&mut self) -> Result<Option<Tensor>> {
        if let Some(sbuf) = self.get_resampled_buf()? {
            // let mel =
            //     self.load_mel_tensor_from(sbuf.planes().planes()[0].to_vec(), &self.device)?;
            // resample to 16k
            let mel = Self::pcm_to_mel(&sbuf, self.mel_filters, self.chunk_length, self.n_mels)?;
            let mel_len = mel.len();
            let mel = Tensor::from_vec(mel, (1, self.n_mels, mel_len / self.n_mels), &self.device)?;
            tracing::debug!("loaded mel: {:?}", mel.dims());

            Ok(Some(mel))
        } else {
            Ok(None)
        }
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
            Self::N_FFT,
            Self::HOP_LENGTH,
            n_mels,
            false,
            chunk_length,
        );
        Ok(mel)
    }
}
