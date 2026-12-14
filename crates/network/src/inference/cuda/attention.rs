use candle_core::cuda_backend::{
    CudaStorageSlice,
    cudarc::driver::{LaunchConfig, PushKernelArg},
};
use candle_core::{CpuStorage, CudaStorage, CustomOp2, Layout, Result, Shape};

/// Fuses the BF16 scale, board-dependent bias and row-wise softmax.
pub(crate) struct BiasSoftmax(pub f32);

impl CustomOp2 for BiasSoftmax {
    fn name(&self) -> &'static str {
        "attention-bias-softmax"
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
        score: &CudaStorage,
        score_layout: &Layout,
        bias: &CudaStorage,
        bias_layout: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if score_layout.shape() != bias_layout.shape()
            || score_layout.dims().last() != Some(&64)
            || [score_layout, bias_layout]
                .iter()
                .any(|l| !l.is_contiguous() || l.start_offset() != 0)
        {
            candle_core::bail!("invalid attention shape")
        }
        let (CudaStorageSlice::BF16(scores), CudaStorageSlice::BF16(biases)) =
            (&score.slice, &bias.slice)
        else {
            candle_core::bail!("BF16 required")
        };
        let rows = u32::try_from(score_layout.shape().elem_count() / 64)
            .map_err(candle_core::Error::wrap)?;
        let threads = rows
            .checked_mul(32)
            .ok_or_else(|| candle_core::Error::Msg("too many rows".into()))?;
        let device = &score.device;
        static PTX: super::PtxCache = super::PtxCache::new();
        let kernel = device.get_or_load_custom_func(
            "bias_softmax",
            "ce5_attention",
            super::compile(&PTX, include_str!("attention.cu"), Some("compute_80"))?,
        )?;
        // SAFETY: Each warp fills a 64-element output row, two elements per lane.
        let output = unsafe { device.alloc(score_layout.shape().elem_count())? };
        let mut builder = kernel.builder();
        builder
            .arg(scores)
            .arg(biases)
            .arg(&output)
            .arg(&self.0)
            .arg(&rows);
        // SAFETY: The checked layouts contain matching 64-wide rows and the kernel guards excess warps.
        unsafe { builder.launch(LaunchConfig::for_num_elems(threads)) }
            .map_err(super::cuda_error)?;
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(output),
                device: device.clone(),
            },
            score_layout.shape().clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    #[test]
    #[ignore = "requires CUDA"]
    fn fused_attention_matches_bf16_rounding() -> Result<()> {
        let device = Device::new_cuda(0)?;
        device.set_seed(42)?;
        // Exercise near-uniform distributions, sharp peaks, and underflow.
        for range in [0.01f32, 6., 128.] {
            let input = || Tensor::rand(-range, range, (2048, 64), &device)?.to_dtype(DType::BF16);
            let scores = input()?;
            let bias = input()?;
            for width in [12_f64, 16., 32.] {
                let scale = width.sqrt().recip();
                let reference =
                    candle_nn::ops::softmax_last_dim(&(scores.affine(scale, 0.)? + &bias)?)?;
                let candidate = scores.apply_op2_no_bwd(&bias, &BiasSoftmax(scale as f32))?;
                assert_eq!(
                    candidate
                        .ne(&reference)?
                        .to_dtype(DType::U32)?
                        .sum_all()?
                        .to_scalar::<u32>()?,
                    0,
                    "range={range} width={width}"
                );
            }
        }
        Ok(())
    }
}
