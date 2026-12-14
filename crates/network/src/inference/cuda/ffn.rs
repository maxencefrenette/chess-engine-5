use candle_core::cuda_backend::{
    CudaStorageSlice,
    cudarc::driver::{LaunchConfig, PushKernelArg},
};
use candle_core::{CpuStorage, CudaStorage, CustomOp2, Layout, Result, Shape};

/// Adds the expansion bias and squares the positive BF16 activations.
pub(crate) struct BiasReluSquare;

impl CustomOp2 for BiasReluSquare {
    fn name(&self) -> &'static str {
        "bias-relu-square"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CUDA required")
    }

    fn cuda_fwd(
        &self,
        raw: &CudaStorage,
        raw_layout: &Layout,
        bias: &CudaStorage,
        bias_layout: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let width = bias_layout.shape().dims1()?;
        if width == 0
            || raw_layout.dims().last() != Some(&width)
            || [raw_layout, bias_layout]
                .iter()
                .any(|x| !x.is_contiguous() || x.start_offset() != 0)
        {
            candle_core::bail!("invalid feed-forward bias shape");
        }
        let (CudaStorageSlice::BF16(values), CudaStorageSlice::BF16(biases)) =
            (&raw.slice, &bias.slice)
        else {
            candle_core::bail!("BF16 required")
        };
        let n = u32::try_from(raw_layout.shape().elem_count()).map_err(candle_core::Error::wrap)?;
        let device = &raw.device;
        static PTX: super::PtxCache = super::PtxCache::new();
        let kernel = device.get_or_load_custom_func(
            "bias_relu_square",
            "ce5_ffn",
            super::compile(&PTX, include_str!("ffn.cu"), Some("compute_80"))?,
        )?;
        // SAFETY: Every output element is initialized by the following kernel.
        let out = unsafe { device.alloc(n as usize)? };
        let width = u32::try_from(width).map_err(candle_core::Error::wrap)?;
        let mut launch = kernel.builder();
        launch.arg(values).arg(biases).arg(&out).arg(&width).arg(&n);
        // SAFETY: The kernel bounds indices by n and wraps bias indices at the checked width.
        unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }.map_err(super::cuda_error)?;
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out),
                device: device.clone(),
            },
            raw_layout.shape().clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    #[test]
    #[ignore = "requires CUDA"]
    fn bias_relu_square_matches_separate_bf16_ops() -> Result<()> {
        let device = Device::new_cuda(0)?;
        device.set_seed(42)?;
        for width in [31, 128, 256] {
            let x = Tensor::randn(0f32, 5., (3, 64, width), &device)?.to_dtype(DType::BF16)?;
            let bias = Tensor::randn(0f32, 5., width, &device)?.to_dtype(DType::BF16)?;
            let ref_y = x.broadcast_add(&bias)?.relu()?.sqr()?;
            let y = x.apply_op2_no_bwd(&bias, &BiasReluSquare)?;
            assert_eq!(
                y.ne(&ref_y)?
                    .to_dtype(DType::U32)?
                    .sum_all()?
                    .to_scalar::<u32>()?,
                0
            );
        }
        Ok(())
    }
}
