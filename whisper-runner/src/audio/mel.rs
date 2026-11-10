use std::sync::Arc;

use crate::audio::{CHUNK_LENGTH, HOP_LENGTH, N_FFT};
use anyhow::Result;
use candle_core::{Device, Tensor};
use whisper_lib::whisper::audio;

// Mel filter banks (80 bins for v1/v2, 128 for v3).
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

/// Converts 16kHz mono PCM to the log-mel tensor `(1, n_mels, frames)` the
/// model expects.
pub struct MelConverter {
    device: Arc<Device>,
    n_mels: usize,
    filters: &'static [f32],
}

impl MelConverter {
    pub fn new(device: Arc<Device>, n_mels: usize) -> Self {
        let filters = if n_mels == 128 {
            MEL_FILTERS128.as_slice() // v3
        } else {
            MEL_FILTERS80.as_slice()
        };
        Self {
            device,
            n_mels,
            filters,
        }
    }

    pub fn to_tensor(&self, samples: &[f32]) -> Result<Tensor> {
        let mel = audio::log_mel_spectrogram_(
            samples,
            self.filters,
            N_FFT,
            HOP_LENGTH,
            self.n_mels,
            false,
            CHUNK_LENGTH,
        );
        let mel_len = mel.len();
        let tensor = Tensor::from_vec(mel, (1, self.n_mels, mel_len / self.n_mels), &self.device)?;
        tracing::debug!("loaded mel: {:?}", tensor.dims());
        Ok(tensor)
    }
}
