use anyhow::{Result, anyhow};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

pub struct MyResampler {
    resampler: SincFixedIn<f32>,
    output_buffer: Vec<Vec<f32>>,
    rate: f32,
}
impl MyResampler {
    pub fn new(from_sample_rate: usize, to_sample_rate: usize) -> Self {
        let sinc_len = 128;
        let window = WindowFunction::Blackman2;

        let f_cutoff = rubato::calculate_cutoff(sinc_len, window);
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
        .unwrap();
        let waves_out = vec![vec![0f32; resampler.output_frames_max()]];
        Self {
            resampler,
            output_buffer: waves_out,
            rate: to_sample_rate as f32 / from_sample_rate as f32,
        }
    }

    // ref. https://github.com/HEnquist/rubato/blob/master/examples/process_f64.rs#L188
    pub fn resample(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let waves_in = [samples.to_vec()];
        let outbuffer = self.output_buffer.as_mut();
        let mut indata_slices: Vec<&[f32]> = waves_in.iter().map(|v| &v[..]).collect();
        let mut input_frames_next = self.resampler.input_frames_next();
        // Create buffer for storing output
        let mut outdata = vec![Vec::with_capacity(
            (samples.len() as f32 * self.rate) as usize,
        )];

        while indata_slices[0].len() >= input_frames_next {
            let (nbr_in, nbr_out) = self
                .resampler
                .process_into_buffer(&indata_slices, outbuffer, None)
                .unwrap();
            for chan in indata_slices.iter_mut() {
                *chan = &chan[nbr_in..];
            }
            Self::append_frames(&mut outdata, outbuffer, nbr_out);
            input_frames_next = self.resampler.input_frames_next();
        }

        // Process a partial chunk with the last frames.
        if !indata_slices[0].is_empty() {
            let (_nbr_in, nbr_out) = self
                .resampler
                .process_partial_into_buffer(Some(&indata_slices), outbuffer, None)
                .unwrap();
            Self::append_frames(&mut outdata, outbuffer, nbr_out);
        }

        // The partial block above is zero-padded to a full block, so the
        // output is longer than the input warrants. Without cutting it, every
        // call would lengthen the audio and timestamps of chunked input would
        // drift. (The output is already aligned with the input, so no leading
        // delay is trimmed; see `impulse_is_not_delayed`.)
        let expected = (samples.len() as f64 * self.rate as f64).round() as usize;
        while !samples.is_empty() && outdata[0].len() < expected {
            let (_nbr_in, nbr_out) = self
                .resampler
                .process_partial_into_buffer(None::<&[&[f32]]>, outbuffer, None)
                .unwrap();
            Self::append_frames(&mut outdata, outbuffer, nbr_out);
        }
        self.resampler.reset();
        let mut out = outdata.pop().ok_or(anyhow!("no resampled waves"))?;
        out.truncate(expected);
        Ok(out)
    }

    fn append_frames(buffers: &mut [Vec<f32>], additional: &[Vec<f32>], nbr_frames: usize) {
        buffers
            .iter_mut()
            .zip(additional.iter())
            .for_each(|(b, a)| b.extend_from_slice(&a[..nbr_frames]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_length_matches_rate_ratio() {
        for n in [0usize, 1, 1000, 22050, 22050 * 3 + 7] {
            let mut r = MyResampler::new(22050, 16000);
            let out = r.resample(&vec![0.1f32; n]).unwrap();
            let expected = (n as f64 * 16000.0 / 22050.0).round() as usize;
            assert_eq!(out.len(), expected, "input {n}");
        }
    }

    #[test]
    fn chunked_output_has_no_drift() {
        let mut r = MyResampler::new(22050, 16000);
        let chunked: usize = (0..9)
            .map(|_| r.resample(&vec![0.1f32; 22050]).unwrap().len())
            .sum();
        assert_eq!(chunked, 9 * 16000);
    }

    #[test]
    fn impulse_is_not_delayed() {
        let mut input = vec![0f32; 22050];
        input[11025] = 1.0; // 0.5s
        let out = MyResampler::new(22050, 16000).resample(&input).unwrap();
        let peak = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert!(peak.abs_diff(8000) <= 1, "peak at {peak}");
    }
}
