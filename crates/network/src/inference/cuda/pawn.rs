use candle_core::cuda_backend::{
    CudaStorageSlice,
    cudarc::driver::{LaunchConfig, PushKernelArg},
};
use candle_core::{CpuStorage, CudaStorage, CustomOp3, Layout, Result, Shape};
pub(crate) struct PawnFileAdd;
impl CustomOp3 for PawnFileAdd {
    fn name(&self) -> &'static str {
        "pawn-file-add"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("requires CUDA")
    }
    fn cuda_fwd(
        &self,
        base: &CudaStorage,
        b: &Layout,
        input: &CudaStorage,
        i: &Layout,
        table: &CudaStorage,
        t: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (batch, 64, width) = b.shape().dims3()? else {
            candle_core::bail!("expected 64 square tokens")
        };
        let (n, s, channels) = i.shape().dims3()?;
        if n != batch
            || s != 64
            || channels < 13
            || t.dims() != [729, width]
            || [b, i, t]
                .iter()
                .any(|l| !l.is_contiguous() || l.start_offset() != 0)
        {
            candle_core::bail!("invalid pawn-file layout")
        }
        let (CudaStorageSlice::BF16(x), CudaStorageSlice::BF16(board), CudaStorageSlice::BF16(w)) =
            (&base.slice, &input.slice, &table.slice)
        else {
            candle_core::bail!("expected BF16 inputs")
        };
        let dev = &base.device;
        static PTX: super::PtxCache = super::PtxCache::new();
        let f = dev.get_or_load_custom_func(
            "pawn_file_add",
            "ce5_pawn",
            super::compile(&PTX, include_str!("pawn.cu"), Some("compute_80"))?,
        )?;
        // SAFETY: The kernel fills every element of the output before it is returned.
        let out = unsafe { dev.alloc(b.shape().elem_count())? };
        let width = u32::try_from(width).map_err(candle_core::Error::wrap)?;
        let channels = u32::try_from(channels).map_err(candle_core::Error::wrap)?;
        let grid = u32::try_from(batch).map_err(candle_core::Error::wrap)?;
        let mut launch = f.builder();
        launch
            .arg(x)
            .arg(board)
            .arg(w)
            .arg(&out)
            .arg(&width)
            .arg(&channels);
        // SAFETY: Each block handles one board. Six ternary digits index the 729-row table.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(super::cuda_error)?;
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out),
                device: dev.clone(),
            },
            b.shape().clone(),
        ))
    }
}
