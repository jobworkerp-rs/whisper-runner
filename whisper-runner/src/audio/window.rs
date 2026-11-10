use anyhow::Result;

use crate::audio::N_SAMPLES;
use crate::audio::source::PcmChunkProvider;

/// Sliding window (up to `N_SAMPLES`, i.e. 30s) over a chunked PCM source.
/// It advances by any number of samples, so decoding can resume from the end
/// of the last completed segment.
pub struct PcmWindow<'a> {
    source: &'a mut dyn PcmChunkProvider,
    buf: Vec<f32>,
    offset_samples: usize,
    eof: bool,
}

impl<'a> PcmWindow<'a> {
    pub fn new(source: &'a mut dyn PcmChunkProvider) -> Self {
        Self {
            source,
            buf: Vec::new(),
            offset_samples: 0,
            eof: false,
        }
    }

    /// Returns up to `N_SAMPLES` samples starting at the current offset,
    /// or `None` when the source is exhausted.
    pub fn next_window(&mut self) -> Result<Option<&[f32]>> {
        while !self.eof && self.buf.len() < N_SAMPLES {
            match self.source.next_chunk()? {
                Some(chunk) => self.buf.extend_from_slice(&chunk),
                None => self.eof = true,
            }
        }
        if self.buf.is_empty() {
            return Ok(None);
        }
        Ok(Some(&self.buf[..self.buf.len().min(N_SAMPLES)]))
    }

    /// Discards `samples` from the head of the window (bounded by what is buffered).
    pub fn advance(&mut self, samples: usize) {
        let samples = samples.min(self.buf.len());
        self.buf.drain(..samples);
        self.offset_samples += samples;
    }

    /// Absolute position (in samples) of the current window start.
    pub fn offset_samples(&self) -> usize {
        self.offset_samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeSource {
        chunks: std::vec::IntoIter<Vec<f32>>,
    }

    impl FakeSource {
        /// Chunks of the given sizes holding consecutive sample indices.
        fn new(sizes: &[usize]) -> Self {
            let mut next = 0f32;
            let chunks = sizes
                .iter()
                .map(|&n| {
                    (0..n)
                        .map(|_| {
                            next += 1.0;
                            next - 1.0
                        })
                        .collect()
                })
                .collect::<Vec<Vec<f32>>>();
            Self {
                chunks: chunks.into_iter(),
            }
        }
    }

    impl PcmChunkProvider for FakeSource {
        fn next_chunk(&mut self) -> Result<Option<Vec<f32>>> {
            Ok(self.chunks.next())
        }
    }

    #[test]
    fn joins_uneven_chunks_into_full_window() {
        let mut src = FakeSource::new(&[100_000, 300_000, 200_000]);
        let mut w = PcmWindow::new(&mut src);
        let win = w.next_window().unwrap().unwrap();
        assert_eq!(win.len(), N_SAMPLES);
        assert_eq!(win[0], 0.0);
        assert_eq!(win[N_SAMPLES - 1], (N_SAMPLES - 1) as f32);
        assert_eq!(w.offset_samples(), 0);
    }

    #[test]
    fn advance_continues_from_exact_sample() {
        let mut src = FakeSource::new(&[N_SAMPLES, N_SAMPLES]);
        let mut w = PcmWindow::new(&mut src);
        w.next_window().unwrap();
        w.advance(12_345);
        assert_eq!(w.offset_samples(), 12_345);
        let win = w.next_window().unwrap().unwrap();
        assert_eq!(win.len(), N_SAMPLES);
        assert_eq!(win[0], 12_345.0);
        assert!(
            win.windows(2).all(|p| p[1] == p[0] + 1.0),
            "no gap or overlap"
        );
    }

    #[test]
    fn short_tail_then_exhausted() {
        let mut src = FakeSource::new(&[N_SAMPLES, 1_000]);
        let mut w = PcmWindow::new(&mut src);
        let len = w.next_window().unwrap().unwrap().len();
        w.advance(len);
        let tail = w.next_window().unwrap().unwrap();
        assert_eq!(tail.len(), 1_000);
        assert_eq!(tail[0], N_SAMPLES as f32);
        w.advance(10_000); // more than buffered
        assert_eq!(w.offset_samples(), N_SAMPLES + 1_000);
        assert!(w.next_window().unwrap().is_none());
    }

    #[test]
    fn empty_source_has_no_window() {
        let mut src = FakeSource::new(&[]);
        assert!(PcmWindow::new(&mut src).next_window().unwrap().is_none());
        let mut src = FakeSource::new(&[0, 0]);
        assert!(PcmWindow::new(&mut src).next_window().unwrap().is_none());
    }
}
