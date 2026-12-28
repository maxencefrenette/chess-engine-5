use crate::{AttackMaps, INPUTS, SQUARES};
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::{CpuStorage, CudaStorage, CustomOp1, Layout, Result, Shape};

pub(super) const PACKED: usize = 36;
pub(super) fn packed_width(maps: AttackMaps) -> usize {
    if maps == AttackMaps::Mobility {
        PACKED + SQUARES
    } else {
        PACKED
    }
}
// Keep the CUDA kernel's indexing in sync with the board encoding.
const _: () = assert!(INPUTS == 21 && SQUARES == 64 && PACKED == 36);
pub(super) struct Encode(pub(super) AttackMaps);

impl CustomOp1 for Encode {
    fn name(&self) -> &'static str {
        "encode-packed-boards"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("packed-board encoder requires CUDA")
    }
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let (batch, width) = layout.shape().dims2()?;
        if width != packed_width(self.0) || !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("invalid packed-board shape")
        }
        let device = &storage.device;
        let channels = INPUTS + self.0.channels();
        let kernel = match self.0 {
            AttackMaps::Disabled => "encode_boards",
            AttackMaps::Binary => "encode_boards_attacks",
            AttackMaps::ByPiece => "encode_boards_piece_attacks",
            AttackMaps::Mobility => "encode_boards_mobility",
        };
        let function = device.get_or_load_custom_func(kernel, "ce5_encode", ptx()?)?;
        let count = batch * SQUARES * channels;
        let count_u32 = u32::try_from(count).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        // SAFETY: Every output element is written by the kernel below.
        let output = unsafe { device.alloc::<f32>(count)? };
        let mut launch = function.builder();
        launch
            .arg(storage.as_cuda_slice::<u8>()?)
            .arg(&output)
            .arg(&count_u32);
        let launch_config = if self.0.channels() != 0 {
            LaunchConfig {
                grid_dim: (batch as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig::for_num_elems(count_u32)
        };
        // SAFETY: Each board has the expected width and the selected kernel writes exactly its channel count per square.
        unsafe { launch.launch(launch_config) }
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        Ok((
            CudaStorage {
                slice: candle_core::cuda_backend::CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from((batch, SQUARES, channels)),
        ))
    }
}

fn ptx() -> Result<&'static str> {
    static PTX: super::PtxCache = super::PtxCache::new();
    super::compile(&PTX, include_str!("encode.cu"), None)
}

pub(super) struct DecodeMoves;

impl CustomOp1 for DecodeMoves {
    fn name(&self) -> &'static str {
        "decode-packed-moves"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("packed move decoder requires CUDA")
    }
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let (batch, width, bytes) = layout.shape().dims3()?;
        if bytes != 2 || !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("invalid packed move shape")
        }
        let device = &storage.device;
        let count = u32::try_from(layout.shape().elem_count() / 2)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let function = device.get_or_load_custom_func("decode_moves", "ce5_encode", ptx()?)?;
        // SAFETY: The decoder initializes both output planes before use.
        let output = unsafe { device.alloc::<u32>(2 * count as usize)? };
        let mut launch = function.builder();
        launch
            .arg(storage.as_cuda_slice::<u8>()?)
            .arg(&output)
            .arg(&count);
        // SAFETY: Each index below count reads two bytes and writes one element per plane.
        unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        Ok((
            CudaStorage {
                slice: candle_core::cuda_backend::CudaStorageSlice::U32(output),
                device: device.clone(),
            },
            Shape::from((2, batch, width)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_moves_match_cpu_indices_and_promotions() -> Result<()> {
        let moves: Vec<u16> = (0..5 * 64 * 64).collect();
        let packed = moves
            .iter()
            .flat_map(|mv| mv.to_le_bytes())
            .collect::<Vec<_>>();
        let actual = Tensor::from_vec(packed, (5, 64 * 64, 2), &Device::new_cuda(0)?)?
            .apply_op1_no_bwd(&DecodeMoves)?
            .reshape((2, moves.len()))?
            .to_vec2::<u32>()?;
        for (i, mv) in moves.into_iter().enumerate() {
            let (index, promotion) = crate::move_indices(mv);
            assert_eq!([actual[0][i], actual[1][i]], [index, promotion]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_encoding_matches_cpu_exactly() -> Result<()> {
        for attacks in [
            AttackMaps::Disabled,
            AttackMaps::Binary,
            AttackMaps::ByPiece,
            AttackMaps::Mobility,
        ] {
            let mut packed = Vec::new();
            let mut expected = Vec::new();
            for i in 0..256usize {
                let snapshot = chess_encoding::Board::from_packed(
                    std::array::from_fn(|s| (((s + i) % 13) | (((s * 7 + i) % 13) << 4)) as u8),
                    (i % 16) as u8,
                    (i % 65) as u8,
                    i as u8,
                    (i % 4 + 1) as u8,
                )
                .unwrap();
                let mut row = vec![0; packed_width(attacks)];
                super::super::pack(&snapshot, &mut row);
                let moves = [
                    ((i % 64) as u16 | (17 << 6)),
                    (3u16 | (17 << 6)),
                    (3u16 | (11 << 6)),
                ];
                if attacks == AttackMaps::Mobility {
                    for mv in moves {
                        crate::policy_inputs::tally(&mut row[PACKED..], mv);
                    }
                }
                packed.extend_from_slice(&row);
                crate::encode_position(&mut expected, &snapshot, attacks, moves.into_iter());
            }
            let actual =
                Tensor::from_vec(packed, (256, packed_width(attacks)), &Device::new_cuda(0)?)?
                    .apply_op1_no_bwd(&Encode(attacks))?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }
}
