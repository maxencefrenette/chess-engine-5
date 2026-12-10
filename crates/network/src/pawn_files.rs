use crate::{AttackMaps, ModelConfig, SQUARES};
use candle_core::{DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum InputEncoding {
    Maps(AttackMaps),
    PawnFiles { maps: AttackMaps, pawn_width: usize },
}
impl InputEncoding {
    pub(crate) fn maps(self) -> AttackMaps {
        match self {
            Self::Maps(m) | Self::PawnFiles { maps: m, .. } => m,
        }
    }
}

pub(super) struct PawnFiles {
    table: Tensor,
    projection: Linear,
    trits: Tensor,
    #[cfg(feature = "cuda")]
    projected_table: Option<Tensor>,
}
impl PawnFiles {
    pub(super) fn new(vb: VarBuilder, config: ModelConfig) -> Result<Option<Self>> {
        let InputEncoding::PawnFiles { pawn_width, .. } = config.encoding else {
            return Ok(None);
        };
        if pawn_width == 0 {
            return Ok(None);
        }
        let table = vb.get_with_hints((729, pawn_width), "pawn_file_pattern", Init::Const(0.))?;
        let projection = linear_no_bias(pawn_width, config.width, vb.pp("pawn_file_output"))?;
        #[cfg(feature = "cuda")]
        let projected_table =
            if vb.device().is_cuda() && table.dtype() == DType::BF16 && !table.track_op() {
                Some(projection.forward(&table)?)
            } else {
                None
            };
        let trits = Tensor::new(&[0f32, 1., 3., 9., 27., 81., 243., 0.], vb.device())?
            .reshape((1, 8, 1))?;
        Ok(Some(Self {
            table,
            projection,
            trits,
            #[cfg(feature = "cuda")]
            projected_table,
        }))
    }
    pub(super) fn add(&self, x: &Tensor, position: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(table) = &self.projected_table
            && !x.track_op()
            && !position.track_op()
        {
            return x.apply_op3_no_bwd(position, table, &crate::inference::cuda::PawnFileAdd);
        }
        let (batch, _, width) = x.dims3()?;
        let white = position.narrow(2, 1, 1)?.squeeze(2)?;
        let black = position.narrow(2, 7, 1)?.squeeze(2)?;
        let digits = (white + black.affine(2., 0.)?)?
            .to_dtype(DType::F32)?
            .reshape((batch, 8, 8))?;
        let code = digits
            .broadcast_mul(&self.trits)?
            .sum(1)?
            .to_dtype(DType::U32)?
            .flatten_all()?;
        let emb = self
            .projection
            .forward(&self.table.index_select(&code, 0)?)?
            .reshape((batch, 1, 8, width))?;
        x.reshape((batch, 8, 8, width))?
            .broadcast_add(&emb)?
            .reshape((batch, SQUARES, width))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::Device;
    #[test]
    #[ignore = "requires CUDA"]
    fn fused_lookup_matches_all_pawn_files() -> Result<()> {
        let device = Device::new_cuda(0)?;
        device.set_seed(42)?;
        for dim in [16, 48] {
            let table = Tensor::randn(0f32, 1., (729, dim), &device)?.to_dtype(DType::BF16)?;
            let projection = Linear::new(
                Tensor::randn(0f32, 0.1, (64, dim), &device)?.to_dtype(DType::BF16)?,
                None,
            );
            let mut pawns = PawnFiles {
                projected_table: Some(projection.forward(&table)?),
                table,
                projection,
                trits: Tensor::new(&[0f32, 1., 3., 9., 27., 81., 243., 0.], &device)?
                    .reshape((1, 8, 1))?,
            };
            let mut board = vec![0f32; 92 * 64 * 13];
            for file in 0..92 * 8 {
                let mut code = file % 729;
                for rank in 1..7 {
                    let ch = match code % 3 {
                        1 => 1,
                        2 => 7,
                        _ => 0,
                    };
                    board[((file / 8) * 64 + rank * 8 + file % 8) * 13 + ch] = 1.;
                    code /= 3;
                }
            }
            let input = Tensor::from_vec(board, (92, 64, 13), &device)?.to_dtype(DType::BF16)?;
            let x = Tensor::randn(0f32, 1., (92, 64, 64), &device)?.to_dtype(DType::BF16)?;
            let actual = pawns.add(&x, &input)?;
            pawns.projected_table = None;
            let expected = pawns.add(&x, &input)?;
            assert_eq!(
                actual
                    .ne(&expected)?
                    .to_dtype(DType::U32)?
                    .sum_all()?
                    .to_scalar::<u32>()?,
                0
            );
        }
        Ok(())
    }
}
