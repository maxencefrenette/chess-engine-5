use std::collections::HashMap;

use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{Linear, Module, VarBuilder, VarMap, ops::log_softmax};
use chess_network::Net;

use crate::{batch::Batch, config::TrainingConfig, reply};

pub struct TrainingModel {
    net: Net,
    parameters: VarMap,
    auxiliary: VarMap,
    square_head: Option<Linear>,
    reply_head: Option<reply::Head>,
}

pub struct Losses {
    pub objective: Tensor,
    pub policy: Tensor,
    pub wdl: Tensor,
}

impl TrainingModel {
    pub fn new(
        config: &TrainingConfig,
        model: chess_network::ModelConfig,
        seed: u64,
        device: &Device,
    ) -> candle_core::Result<Self> {
        if device.is_cuda() {
            device.set_seed(seed)?;
        }
        let parameters = VarMap::new();
        let net = Net::new(
            VarBuilder::from_varmap(&parameters, DType::F32, device),
            model,
        )?;
        let auxiliary = VarMap::new();
        let builder = VarBuilder::from_varmap(&auxiliary, DType::F32, device);
        let reply_head = (config.reply_weight > 0. || config.afterstate_weight > 0.)
            .then(|| {
                reply::Head::new(
                    builder.pp("reply"),
                    model.width,
                    config.reply_hidden.get(),
                    config.afterstate_weight > 0.,
                )
            })
            .transpose()?;
        let square_head = (config.square_policy_weight > 0.)
            .then(|| candle_nn::linear_no_bias(model.width, 2, builder.pp("square_policy")))
            .transpose()?;

        Ok(Self {
            net,
            parameters,
            auxiliary,
            square_head,
            reply_head,
        })
    }

    pub fn trainable_parameters(&self) -> Vec<Var> {
        let mut vars = self.parameters.all_vars();
        vars.extend(self.auxiliary.all_vars());
        vars
    }

    pub fn playing_weights(&self) -> HashMap<String, Tensor> {
        self.parameters
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, var)| (name.clone(), var.as_tensor().detach()))
            .collect()
    }

    pub fn step(
        &self,
        batch: &Batch,
        config: &TrainingConfig,
        optimizer: &mut crate::packed_adamw::PackedAdamW,
        lr: f64,
    ) -> candle_core::Result<Losses> {
        let losses = self.losses(batch, config)?;
        optimizer.step(&losses.objective.backward()?, lr)?;
        Ok(losses)
    }

    pub fn losses(&self, batch: &Batch, config: &TrainingConfig) -> candle_core::Result<Losses> {
        let (policy, wdl, encoded) = batch.inputs.logits_with_features(&self.net)?;
        let [policy, value] = playing_losses((policy, wdl), batch)?;
        let mut objective = (&policy + (&value * config.value_loss_weight)?)?;
        if let (Some(head), Some(targets)) = (&self.square_head, &batch.square_policy) {
            let log_probs = log_softmax(&head.forward(&encoded)?, 1)?;
            let loss = (&log_probs * targets)?.sum(1)?.mean_all()?.neg()?;
            objective = (objective + (loss * config.square_policy_weight)?)?;
        }
        if let (Some(head), Some(target)) = (&self.reply_head, &batch.reply) {
            let (reply, value) = head.losses(&encoded, target)?;
            objective = (objective + (reply * config.reply_weight)?)?;
            if let Some(v) = value {
                objective = (objective + (v * config.afterstate_weight)?)?;
            }
        }

        Ok(Losses {
            objective,
            policy,
            wdl: value,
        })
    }
}

fn soft_value_loss(logits: &Tensor, targets: &Tensor) -> candle_core::Result<Tensor> {
    (log_softmax(logits, 1)? * targets)?
        .sum(1)?
        .neg()?
        .mean_all()
}

pub fn playing_losses(logits: (Tensor, Tensor), batch: &Batch) -> candle_core::Result<[Tensor; 2]> {
    let (policy, wdl) = logits;
    let log_probs = log_softmax(&(&policy + &batch.mask)?, 1)?;
    let policy = (&log_probs * &batch.policy)?.sum(1)?.neg()?.mean_all()?;
    let value = soft_value_loss(&wdl, &batch.value)?;
    Ok([policy, value])
}

#[cfg(test)]
mod tests {
    use candle_nn::{Optimizer, SGD};
    use chess_config::TomlConfig;
    use chess_network::{ModelConfig, policy_inputs::PolicyInputs};

    use super::*;
    use crate::data::Result;

    #[test]
    fn soft_wdl_loss_matches_weighted_hard_losses_and_gradients() -> Result<()> {
        let device = &Device::Cpu;
        let logits =
            candle_core::Var::from_slice(&[0.3f32, -0.8, 1.2, -0.4, 0.7, 0.2], (2, 3), device)?;
        let outcome = Tensor::new(&[1u32, 0], device)?;
        let root = Tensor::new(&[2u32, 1], device)?;
        for mix in [0f64, 0.25, 1.] {
            let targets = Tensor::new(
                &[
                    [0f32, (1. - mix) as f32, mix as f32],
                    [(1. - mix) as f32, mix as f32, 0.],
                ],
                device,
            )?;
            let soft = soft_value_loss(&logits, &targets)?;
            let hard = ((candle_nn::loss::cross_entropy(&logits, &outcome)? * (1. - mix))?
                + (candle_nn::loss::cross_entropy(&logits, &root)? * mix)?)?;
            assert!((soft.to_scalar::<f32>()? - hard.to_scalar::<f32>()?).abs() < 1e-6);
            let sg = soft.backward()?;
            let hg = hard.backward()?;
            let sg = sg.get(&logits).unwrap().flatten_all()?.to_vec1::<f32>()?;
            let hg = hg.get(&logits).unwrap().flatten_all()?.to_vec1::<f32>()?;
            assert!(sg.iter().zip(hg).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        Ok(())
    }

    fn test_positions(model: ModelConfig) -> Result<PolicyInputs> {
        let mut boards = Vec::new();
        for square in [12, 20] {
            let mut board = chess_encoding::Board::empty(0, 64, 0, 1)?;
            board.set_piece(4, 6);
            board.set_piece(60, 12);
            board.set_piece(square, 1);
            boards.push(board);
        }
        Ok(PolicyInputs::from_boards(
            boards.iter(),
            boards
                .iter()
                .map(|_| [4u16 | (3 << 6), 4 | (5 << 6)].into_iter()),
            model,
            &Device::Cpu,
        )?)
    }

    #[test]
    fn policy_loss_reaches_smolgen() -> Result<()> {
        let mut config = crate::Recipe::from_repo_file("model.toml")?;
        config.model.layers = 1;
        let device = &Device::Cpu;
        let params = VarMap::new();
        let net = Net::new(
            VarBuilder::from_varmap(&params, DType::F32, device),
            config.model,
        )?;
        let inputs = test_positions(config.model)?;
        let (policy, _) = inputs.logits(&net)?;
        let grads = policy.sum_all()?.backward()?;
        let params = params.data().lock().unwrap();
        for name in [
            "input.weight",
            "blocks.0.smolgen.compress.weight",
            "smolgen_projection.weight",
        ] {
            let grad = grads
                .get(params[name].as_tensor())
                .unwrap_or_else(|| panic!("no gradient for {name}"));
            assert!(grad.abs()?.sum_all()?.to_scalar::<f32>()? > 0.0, "{name}");
        }
        Ok(())
    }

    #[test]
    fn transformer_wdl_loss_reaches_the_shared_trunk() -> Result<()> {
        let mut config = crate::Recipe::from_repo_file("model.toml")?;
        config.model.layers = 1;
        let device = &Device::Cpu;
        let params = VarMap::new();
        let net = Net::new(
            VarBuilder::from_varmap(&params, DType::F32, device),
            config.model,
        )?;
        let inputs = test_positions(config.model)?;
        let labels = Tensor::new(&[0_u32, 2], device)?;
        let objective = || -> candle_core::Result<Tensor> {
            let (_, wdl) = inputs.logits(&net)?;
            candle_nn::loss::cross_entropy(&wdl, &labels)
        };
        // Zero output initialization needs one update before trunk gradients flow.
        SGD::new(params.all_vars(), 0.1)?.backward_step(&objective()?)?;
        let grads = objective()?.backward()?;
        let params = params.data().lock().unwrap();
        for name in ["input.weight", "transformer_value.output.weight"] {
            let grad = grads.get(params[name].as_tensor()).expect("value gradient");
            assert!(grad.abs()?.sum_all()?.to_scalar::<f32>()? > 0.0, "{name}");
        }
        Ok(())
    }
}
