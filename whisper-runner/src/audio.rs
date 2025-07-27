pub mod input;
pub mod pcm;
pub mod resample;
pub mod trans;

/// Whisper model's native sample rate (16kHz)
pub const SAMPLE_RATE: usize = 16000;

/// FFT window size for mel spectrogram computation
pub const N_FFT: usize = 400;

/// Hop length between FFT windows
pub const HOP_LENGTH: usize = 160;
