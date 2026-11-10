use anyhow::Result;
use candle_core::Device;

/// Make `device`'s CUDA context current on the calling thread.
///
/// cudarc frees device memory with `cuMemFreeAsync` on the null stream
/// without binding the context first, and swallows the resulting error.
/// Dropping GPU tensors on a thread where the context was never current
/// (e.g. a host thread tearing down a model built elsewhere) therefore
/// leaks the memory. Owners of GPU tensors call this from `Drop` so the
/// frees that follow succeed. No-op for non-CUDA devices.
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
pub fn bind_device_to_current_thread(device: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = device {
        let stream = d.cuda_stream();
        let ctx = stream.context();
        // `bind_to_thread` first reports (and clears) errors recorded by
        // earlier Drop calls without binding, so retry once after that.
        if let Err(e) = ctx.bind_to_thread() {
            tracing::warn!("CUDA context had a recorded error (likely a leaked device free): {e}");
            ctx.bind_to_thread()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_device_is_noop() {
        assert!(bind_device_to_current_thread(&Device::Cpu).is_ok());
    }
}
