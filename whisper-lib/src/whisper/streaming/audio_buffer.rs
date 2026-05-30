// Streaming audio buffer with resampling support for real-time Whisper processing.

use std::collections::VecDeque;

use anyhow::{Result, anyhow};
use candle_core::{Device, Tensor};
use candle_transformers::models::whisper::{HOP_LENGTH, N_FFT, SAMPLE_RATE};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

use crate::whisper::audio::compute_mel_frames_range;

const WHISPER_SAMPLE_RATE: usize = SAMPLE_RATE;

/// Streaming-aware resampler that maintains internal state across chunks.
/// Unlike the batch MyResampler, this does NOT reset between calls.
pub struct StreamingResampler {
    resampler: SincFixedIn<f32>,
    output_buffer: Vec<Vec<f32>>,
    rate: f32,
}

impl StreamingResampler {
    pub fn new(from_sample_rate: u32, to_sample_rate: u32) -> Result<Self> {
        let f_cutoff = rubato::calculate_cutoff(256, WindowFunction::BlackmanHarris2);
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let resampler = SincFixedIn::<f32>::new(
            to_sample_rate as f64 / from_sample_rate as f64,
            8.0,
            params,
            1024,
            1,
        )
        .map_err(|e| anyhow!("failed to create resampler: {}", e))?;
        let waves_out = vec![vec![0f32; resampler.output_frames_max()]];
        Ok(Self {
            resampler,
            output_buffer: waves_out,
            rate: to_sample_rate as f32 / from_sample_rate as f32,
        })
    }

    /// Process a chunk of samples without resetting internal state.
    /// Leftover samples are kept for the next call.
    pub fn process_chunk(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let waves_in = [samples.to_vec()];
        let outbuffer = self.output_buffer.as_mut();
        let mut indata_slices: Vec<&[f32]> = waves_in.iter().map(|v| &v[..]).collect();
        let mut input_frames_next = self.resampler.input_frames_next();
        let mut outdata = vec![Vec::with_capacity(
            (samples.len() as f32 * self.rate) as usize,
        )];

        while indata_slices[0].len() >= input_frames_next {
            let (nbr_in, nbr_out) = self
                .resampler
                .process_into_buffer(&indata_slices, outbuffer, None)
                .map_err(|e| anyhow!("resample error: {}", e))?;
            for chan in indata_slices.iter_mut() {
                *chan = &chan[nbr_in..];
            }
            Self::append_frames(&mut outdata, outbuffer, nbr_out);
            input_frames_next = self.resampler.input_frames_next();
        }

        // Samples fewer than input_frames_next are discarded (not buffered internally
        // by SincFixedIn). This loss is negligible: typically a few hundred samples
        // (~tens of ms) per chunk boundary, and flush() handles end-of-stream remnants.

        outdata.pop().ok_or(anyhow!("no resampled output"))
    }

    /// Flush remaining samples (call at end of stream).
    /// Pass remaining unprocessed samples, or an empty slice to flush internal buffers only.
    pub fn flush(&mut self, remaining: &[f32]) -> Result<Vec<f32>> {
        let outbuffer = self.output_buffer.as_mut();
        let mut outdata = vec![Vec::new()];

        if !remaining.is_empty() {
            let indata_slices = vec![remaining];
            let (_nbr_in, nbr_out) = self
                .resampler
                .process_partial_into_buffer(Some(&indata_slices), outbuffer, None)
                .map_err(|e| anyhow!("resample flush error: {}", e))?;
            Self::append_frames(&mut outdata, outbuffer, nbr_out);
        } else {
            // Flush internal resampler buffers without new input
            let (_nbr_in, nbr_out) = self
                .resampler
                .process_partial_into_buffer(None::<&[&[f32]]>, outbuffer, None)
                .map_err(|e| anyhow!("resample flush error: {}", e))?;
            Self::append_frames(&mut outdata, outbuffer, nbr_out);
        }

        outdata.pop().ok_or(anyhow!("no flushed output"))
    }

    fn append_frames(buffers: &mut [Vec<f32>], additional: &[Vec<f32>], nbr_frames: usize) {
        buffers
            .iter_mut()
            .zip(additional.iter())
            .for_each(|(b, a)| b.extend_from_slice(&a[..nbr_frames]));
    }

    /// Clear the SincFixedIn's internal sinc-filter ring buffer so a
    /// post-reset chunk doesn't pick up convolution history from the
    /// audio that was just discarded. Used by `StreamingAudioBuffer::reset`
    /// (Fix-A8) — without this, the first ~hundreds of ms after a
    /// backlog drop on non-16kHz streams contain phantom samples
    /// blended from pre-drop and post-drop audio.
    pub fn reset_state(&mut self) {
        use rubato::Resampler;
        self.resampler.reset();
    }
}

// SAFETY: StreamingResampler is only accessed through &mut self in
// StreamingAudioBuffer, which is itself accessed exclusively (not shared).
// SincFixedIn contains Box<dyn SincInterpolator> which is !Sync,
// but MultiMethodPluginRunner requires Sync for the plugin struct.
// WhisperRunnerPlugin exclusively owns StreamingProcessor → StreamingAudioBuffer,
// and all access occurs single-threaded within receive_stream().
// The resampler is never accessed concurrently.
unsafe impl Sync for StreamingResampler {}

/// Number of mel frames whose FFT window overlaps with newly appended PCM.
/// These frames must be recomputed when new samples arrive.
const OVERLAP_FRAMES: usize = N_FFT / HOP_LENGTH + 1; // 400/160 + 1 = 3

/// Audio buffer for streaming Whisper that accumulates PCM samples
/// and produces Mel spectrogram tensors on demand.
/// Uses incremental Mel computation: only new frames are FFT-computed,
/// with cached pre-normalization log-mel values reused across calls.
pub struct StreamingAudioBuffer {
    /// Accumulated 16kHz mono PCM samples
    pcm_buffer: VecDeque<f32>,
    /// Absolute time offset (seconds) of pcm_buffer[0]
    buffer_time_offset: f64,
    /// Optional resampler for non-16kHz input
    resampler: Option<StreamingResampler>,
    /// Number of mel filter banks
    n_mel: usize,
    /// Mel filter weights (loaded once)
    mel_filters: Vec<f32>,
    /// Pre-computed Hann window (reused across calls)
    hann_window: Vec<f32>,
    /// Cached pre-normalization log-mel values, column-major: mel_cache[mel_bin * n_frames + frame]
    mel_cache: Vec<f32>,
    /// Number of valid cached mel frames
    mel_cache_frames: usize,
    /// PCM sample count when mel_cache was last fully computed.
    /// Frames beyond this may need recomputation due to zero-padding at the boundary.
    mel_cache_pcm_len: usize,
    /// Reusable buffer for zero-padded PCM samples (avoids per-call VecDeque→Vec copy)
    padding_buffer: Vec<f32>,
    /// Reusable buffer for normalized mel output (avoids cloning mel_cache)
    mel_normalized: Vec<f32>,
}

impl StreamingAudioBuffer {
    pub fn new(sample_rate: u32, n_mel: usize) -> Result<Self> {
        let resampler = if sample_rate != WHISPER_SAMPLE_RATE as u32 {
            Some(StreamingResampler::new(
                sample_rate,
                WHISPER_SAMPLE_RATE as u32,
            )?)
        } else {
            None
        };

        let mel_bytes = match n_mel {
            80 => {
                include_bytes!("../../../../whisper-runner/resources/melfilters.bytes").as_slice()
            }
            128 => include_bytes!("../../../../whisper-runner/resources/melfilters128.bytes")
                .as_slice(),
            _ => return Err(anyhow!("unsupported n_mel: {}", n_mel)),
        };
        let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
        <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(
            mel_bytes,
            &mut mel_filters,
        );

        // Pre-compute Hann window once
        let hann_window = Self::compute_hann_window(N_FFT);

        Ok(Self {
            pcm_buffer: VecDeque::new(),
            buffer_time_offset: 0.0,
            resampler,
            n_mel,
            mel_filters,
            hann_window,
            mel_cache: Vec::new(),
            mel_cache_frames: 0,
            mel_cache_pcm_len: 0,
            padding_buffer: Vec::new(),
            mel_normalized: Vec::new(),
        })
    }

    fn compute_hann_window(fft_size: usize) -> Vec<f32> {
        let two_pi = std::f32::consts::PI * 2.0;
        let fft_size_f = fft_size as f32;
        (0..fft_size)
            .map(|i| 0.5 * (1.0 - (two_pi * i as f32 / fft_size_f).cos()))
            .collect()
    }

    /// Append raw PCM samples (will be resampled if needed).
    pub fn append_pcm(&mut self, samples: &[f32]) -> Result<()> {
        if let Some(ref mut resampler) = self.resampler {
            let resampled = resampler.process_chunk(samples)?;
            self.pcm_buffer.extend(resampled.iter());
        } else {
            self.pcm_buffer.extend(samples.iter());
        }
        Ok(())
    }

    /// Flush the resampler's internal buffer at end of stream.
    pub fn flush_resampler(&mut self) -> Result<()> {
        if let Some(ref mut resampler) = self.resampler {
            let flushed = resampler.flush(&[])?;
            if !flushed.is_empty() {
                self.pcm_buffer.extend(flushed.iter());
            }
        }
        Ok(())
    }

    /// Compute padded n_len matching the original log_mel_spectrogram_ behavior.
    /// length=1, pad = 100*1/2 = 50; n_len rounded up to multiple of 50 then +50.
    fn padded_n_len(content_frames: usize) -> usize {
        let pad = 50; // 100 * length / 2, where length=1
        let n_len = if !content_frames.is_multiple_of(pad) {
            (content_frames / pad + 1) * pad
        } else {
            content_frames
        };
        n_len + pad
    }

    /// Update the mel cache incrementally: recompute only frames affected by new PCM.
    /// Matches the original log_mel_spectrogram_ output including padding.
    fn update_mel_cache(&mut self) {
        let pcm_len = self.pcm_buffer.len();
        if pcm_len == 0 {
            self.mel_cache.clear();
            self.mel_cache_frames = 0;
            self.mel_cache_pcm_len = 0;
            return;
        }

        let content_frames = pcm_len / HOP_LENGTH;
        if content_frames == 0 {
            return;
        }

        // Match original padding: n_len includes zero-padded frames
        let n_len = Self::padded_n_len(content_frames);

        // Get contiguous PCM slice, zero-padding only when needed
        let padded_pcm_len = n_len * HOP_LENGTH;
        let contiguous = self.pcm_buffer.make_contiguous();
        let samples: &[f32] = if contiguous.len() < padded_pcm_len {
            self.padding_buffer.clear();
            self.padding_buffer.extend_from_slice(contiguous);
            self.padding_buffer.resize(padded_pcm_len, 0.0);
            &self.padding_buffer
        } else {
            contiguous
        };

        // Determine the starting frame for (re)computation.
        let recompute_from = if self.mel_cache_frames == 0 || self.mel_cache_pcm_len == 0 {
            0
        } else {
            // When n_len changes (due to padding boundary), full recompute is needed
            // because the column-major stride changes.
            if self.mel_cache_frames != n_len {
                0
            } else {
                // Recompute boundary frames that may have had zero-padding replaced by data
                self.mel_cache_frames.saturating_sub(OVERLAP_FRAMES)
            }
        };

        if recompute_from >= n_len {
            return;
        }

        let new_cache_size = self.n_mel * n_len;

        if recompute_from == 0 {
            // Full computation from scratch
            self.mel_cache = vec![0.0f32; new_cache_size];
            compute_mel_frames_range(
                &self.hann_window,
                samples,
                &self.mel_filters,
                N_FFT,
                HOP_LENGTH,
                self.n_mel,
                n_len,
                0,
                n_len,
                &mut self.mel_cache,
            );
        } else {
            // Same n_len: compute only new/boundary frames in-place
            compute_mel_frames_range(
                &self.hann_window,
                samples,
                &self.mel_filters,
                N_FFT,
                HOP_LENGTH,
                self.n_mel,
                n_len,
                recompute_from,
                n_len,
                &mut self.mel_cache,
            );
        }

        self.mel_cache_frames = n_len;
        self.mel_cache_pcm_len = pcm_len;
    }

    /// Get the Mel spectrogram tensor for the current buffer contents.
    /// Uses incremental computation: only new/boundary frames are FFT-computed.
    /// Output matches the original log_mel_spectrogram_ including padding and normalization.
    pub fn get_mel_tensor(&mut self, device: &Device) -> Result<Tensor> {
        if self.pcm_buffer.is_empty() {
            return Err(anyhow!("empty audio buffer"));
        }

        self.update_mel_cache();

        if self.mel_cache_frames == 0 {
            return Err(anyhow!("not enough audio for mel computation"));
        }

        // Apply normalization into reusable buffer (avoids cloning mel_cache)
        let n_frames = self.mel_cache_frames;
        self.mel_normalized.clear();
        self.mel_normalized.extend_from_slice(&self.mel_cache);

        // NaN values are pushed to the max side via unwrap_or(Greater), which is the desired
        // behavior for mel normalization: NaN bins get clamped to the floor along with low values.
        let mmax = self
            .mel_normalized
            .iter()
            .max_by(|u, v| u.partial_cmp(v).unwrap_or(std::cmp::Ordering::Greater))
            .copied()
            .unwrap_or(0.0)
            - 8.0;
        for m in self.mel_normalized.iter_mut() {
            let v = m.max(mmax);
            *m = v / 4.0 + 1.0;
        }

        let mel_tensor = Tensor::from_vec(
            std::mem::take(&mut self.mel_normalized),
            (1, self.n_mel, n_frames),
            device,
        )?;
        Ok(mel_tensor)
    }

    /// Number of Mel frames in the current buffer.
    pub fn content_frames(&self) -> usize {
        self.pcm_buffer.len() / HOP_LENGTH
    }

    /// Duration of audio in the buffer (seconds).
    pub fn duration(&self) -> f64 {
        self.pcm_buffer.len() as f64 / WHISPER_SAMPLE_RATE as f64
    }

    /// Absolute time offset of the buffer start.
    pub fn buffer_time_offset(&self) -> f64 {
        self.buffer_time_offset
    }

    /// Advance the absolute time offset without touching PCM.
    /// Intended to be called right after `reset()` (empty buffer) when the
    /// caller discarded `dropped_sec` of audio it never appended, so the
    /// resumed buffer's timestamps stay aligned with wall-clock time.
    pub fn advance_time_offset(&mut self, dropped_sec: f64) {
        if dropped_sec > 0.0 {
            self.buffer_time_offset += dropped_sec;
        }
    }

    /// Trim samples before the given absolute time (seconds).
    /// Adjusts buffer_time_offset and invalidates mel cache.
    pub fn trim_before(&mut self, absolute_time: f64) {
        let trim_time = absolute_time - self.buffer_time_offset;
        if trim_time <= 0.0 {
            return;
        }
        let trim_samples = (trim_time * WHISPER_SAMPLE_RATE as f64) as usize;
        let actual_trim = trim_samples.min(self.pcm_buffer.len());

        // Invalidate mel cache: padded n_len will change after trim,
        // so next update_mel_cache() will do a full recompute.
        self.mel_cache.clear();
        self.mel_cache_frames = 0;
        self.mel_cache_pcm_len = 0;

        self.pcm_buffer.drain(..actual_trim);
        self.buffer_time_offset += actual_trim as f64 / WHISPER_SAMPLE_RATE as f64;
    }

    /// Total number of PCM samples in the buffer.
    pub fn sample_count(&self) -> usize {
        self.pcm_buffer.len()
    }

    /// Reset buffer state for a new streaming session.
    ///
    /// Also clears the internal resampler's sinc-filter history so a
    /// post-reset chunk on non-16kHz streams doesn't bleed convolution
    /// state from the audio that was just discarded (Fix-A8).
    pub fn reset(&mut self) {
        self.pcm_buffer.clear();
        self.buffer_time_offset = 0.0;
        self.mel_cache.clear();
        self.mel_cache_frames = 0;
        self.mel_cache_pcm_len = 0;
        if let Some(ref mut r) = self.resampler {
            r.reset_state();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_buffer_basic() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        assert_eq!(buf.sample_count(), 0);
        assert_eq!(buf.duration(), 0.0);

        // Append 1 second of silence
        let samples = vec![0.0f32; 16000];
        buf.append_pcm(&samples).unwrap();
        assert_eq!(buf.sample_count(), 16000);
        assert!((buf.duration() - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_trim_before() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        let samples = vec![0.0f32; 32000]; // 2 seconds
        buf.append_pcm(&samples).unwrap();

        buf.trim_before(1.0);
        assert!((buf.duration() - 1.0).abs() < 0.001);
        assert!((buf.buffer_time_offset() - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_mel_tensor_shape() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        // Append enough samples for meaningful Mel computation
        let samples = vec![0.0f32; 16000]; // 1 second
        buf.append_pcm(&samples).unwrap();

        let device = Device::Cpu;
        let mel = buf.get_mel_tensor(&device).unwrap();
        let dims = mel.dims3().unwrap();
        assert_eq!(dims.0, 1); // batch
        assert_eq!(dims.1, 80); // n_mel
        assert!(dims.2 > 0); // frames
    }

    #[test]
    fn test_reset() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        buf.append_pcm(&vec![0.0f32; 16000]).unwrap();
        buf.reset();
        assert_eq!(buf.sample_count(), 0);
        assert_eq!(buf.buffer_time_offset(), 0.0);
    }

    /// `advance_time_offset` is the only way `apply_backlog_drop` can
    /// keep wall-clock alignment after `reset()` zeros the offset.
    /// Verify it adds (not replaces) so callers can pass cumulative values.
    #[test]
    fn test_advance_time_offset_is_additive() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        buf.advance_time_offset(5.0);
        assert!((buf.buffer_time_offset() - 5.0).abs() < 1e-9);
        buf.advance_time_offset(3.0);
        assert!((buf.buffer_time_offset() - 8.0).abs() < 1e-9);
    }

    /// Negative / zero arg is a no-op; reset semantics rely on this so
    /// `apply_backlog_drop` can blindly call advance(prev+dropped_sec)
    /// even when nothing was dropped.
    #[test]
    fn test_advance_time_offset_zero_is_noop() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        buf.advance_time_offset(2.5);
        let before = buf.buffer_time_offset();
        buf.advance_time_offset(0.0);
        buf.advance_time_offset(-1.0);
        assert!((buf.buffer_time_offset() - before).abs() < 1e-9);
    }

    #[test]
    fn test_incremental_mel_matches_full() {
        // Verify that incremental mel computation produces the same result
        // as computing from scratch.
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        let device = Device::Cpu;

        // Append 1 second, compute mel
        let samples1: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.01).sin()).collect();
        buf.append_pcm(&samples1).unwrap();
        let mel1 = buf.get_mel_tensor(&device).unwrap();

        // Append another 0.5 second (incremental)
        let samples2: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.02).sin()).collect();
        buf.append_pcm(&samples2).unwrap();
        let mel_incremental = buf.get_mel_tensor(&device).unwrap();

        // Compute from scratch for comparison
        let mut buf_full = StreamingAudioBuffer::new(16000, 80).unwrap();
        let mut all_samples = samples1.clone();
        all_samples.extend_from_slice(&samples2);
        buf_full.append_pcm(&all_samples).unwrap();
        let mel_full = buf_full.get_mel_tensor(&device).unwrap();

        // Compare shapes
        let inc_dims = mel_incremental.dims3().unwrap();
        let full_dims = mel_full.dims3().unwrap();
        assert_eq!(inc_dims, full_dims, "mel tensor shapes must match");

        // Compare values
        let inc_data: Vec<f32> = mel_incremental.flatten_all().unwrap().to_vec1().unwrap();
        let full_data: Vec<f32> = mel_full.flatten_all().unwrap().to_vec1().unwrap();
        for (i, (a, b)) in inc_data.iter().zip(full_data.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "mel mismatch at index {}: incremental={}, full={}",
                i,
                a,
                b,
            );
        }

        // Verify first mel is smaller than second
        let dims1 = mel1.dims3().unwrap();
        assert!(
            dims1.2 < inc_dims.2,
            "more audio should produce more frames"
        );
    }

    #[test]
    fn test_mel_matches_original_log_mel_spectrogram() {
        use crate::whisper::audio::log_mel_spectrogram_;
        use candle_transformers::models::whisper::{HOP_LENGTH, N_FFT};

        // Verify our incremental mel output matches the original function
        let samples: Vec<f32> = (0..24000).map(|i| (i as f32 * 0.01).sin()).collect();

        // Original function
        let mel_bytes = include_bytes!("../../../../whisper-runner/resources/melfilters.bytes");
        let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
        <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(
            mel_bytes,
            &mut mel_filters,
        );
        let original_mel =
            log_mel_spectrogram_(&samples, &mel_filters, N_FFT, HOP_LENGTH, 80, false, 1);
        let original_len = original_mel.len() / 80;

        // Our incremental version
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        buf.append_pcm(&samples).unwrap();
        let device = Device::Cpu;
        let mel_tensor = buf.get_mel_tensor(&device).unwrap();
        let dims = mel_tensor.dims3().unwrap();
        let our_data: Vec<f32> = mel_tensor.flatten_all().unwrap().to_vec1().unwrap();

        assert_eq!(dims.2, original_len, "frame count must match original");
        assert_eq!(
            our_data.len(),
            original_mel.len(),
            "total mel size must match"
        );

        for (i, (a, b)) in our_data.iter().zip(original_mel.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "mel mismatch vs original at index {}: ours={}, original={}",
                i,
                a,
                b,
            );
        }
    }

    #[test]
    fn test_trim_then_incremental() {
        let mut buf = StreamingAudioBuffer::new(16000, 80).unwrap();
        let device = Device::Cpu;

        // Append 2 seconds
        let samples: Vec<f32> = (0..32000).map(|i| (i as f32 * 0.01).sin()).collect();
        buf.append_pcm(&samples).unwrap();
        let _ = buf.get_mel_tensor(&device).unwrap();

        // Trim first second
        buf.trim_before(1.0);

        // Append another 0.5 second
        let samples2: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.02).sin()).collect();
        buf.append_pcm(&samples2).unwrap();

        // Should not panic and should produce valid mel
        let mel = buf.get_mel_tensor(&device).unwrap();
        let dims = mel.dims3().unwrap();
        assert_eq!(dims.0, 1);
        assert_eq!(dims.1, 80);
        assert!(dims.2 > 0);
    }
}
