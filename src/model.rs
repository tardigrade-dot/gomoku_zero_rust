/// Neural network model: AlphaZero-style dual-head CNN with residual connections.
///
/// Architecture matches scripts/gomoku_train.py (PyTorch training script):
///   Input: (B, 2, H, W)  — two-channel state encoding
///   Stem: Conv2d(2→C, 3×3) + SiLU
///   Backbone: 7× ResidualBlock (pre-activation: LN→SiLU→Conv→LN→SiLU→Conv + skip)
///   Policy head: Conv1×1(C→4) + SiLU + Flatten + Linear(4×sq→sq)
///   Value head: Conv1×1(C→8) + SiLU + Flatten + Linear(8×sq→256) + SiLU + Linear(256→1)
///   Value output: sigmoid → mapped to [-1, 1]

use anyhow::{Result, Context};
use candle_core::{Device, Tensor, DType};
use candle_nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, VarBuilder, Module};

fn silu(x: &Tensor) -> Result<Tensor> {
    Ok((x * candle_nn::ops::sigmoid(x)?)?)
}

/// Pre-activation residual block matching PyTorch ResBlock in gomoku_train.py.
/// LN → SiLU → Conv(bias=false) → LN → SiLU → Conv(bias=false) + residual
struct ResidualBlock {
    norm1: LayerNorm,
    conv1: Conv2d,
    norm2: LayerNorm,
    conv2: Conv2d,
}

impl ResidualBlock {
    fn new(channels: usize, vb: VarBuilder) -> Result<Self> {
        let conv_cfg = Conv2dConfig { padding: 1, ..Default::default() };
        let norm1 = candle_nn::layer_norm(channels, 1e-5, vb.pp("norm1"))?;
        let conv1 = candle_nn::conv2d_no_bias(channels, channels, 3, conv_cfg, vb.pp("conv1"))?;
        let norm2 = candle_nn::layer_norm(channels, 1e-5, vb.pp("norm2"))?;
        let conv2 = candle_nn::conv2d_no_bias(channels, channels, 3, conv_cfg, vb.pp("conv2"))?;
        Ok(Self { norm1, conv1, norm2, conv2 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let residual = x.clone();
        // norm1 → silu → conv1
        let out = x.permute((0, 2, 3, 1))?; // (B, H, W, C) for LayerNorm over channels
        let out = self.norm1.forward(&out)?;
        let out = out.permute((0, 3, 1, 2))?; // back to (B, C, H, W)
        let out = silu(&out)?;
        let out = self.conv1.forward(&out)?;
        // norm2 → silu → conv2
        let out = out.permute((0, 2, 3, 1))?;
        let out = self.norm2.forward(&out)?;
        let out = out.permute((0, 3, 1, 2))?;
        let out = silu(&out)?;
        let out = self.conv2.forward(&out)?;
        Ok((out + residual)?)
    }
}

pub struct PolicyValueModel {
    stem: Conv2d,
    blocks: Vec<ResidualBlock>,
    policy_conv: Conv2d,
    policy_fc: Linear,
    value_conv: Conv2d,
    value_fc1: Linear,
    value_fc2: Linear,
    #[allow(dead_code)]
    pub board_size: usize,
    #[allow(dead_code)]
    pub channels: usize,
}

impl PolicyValueModel {
    pub fn new(vb: VarBuilder, board_size: usize, channels: usize) -> Result<Self> {
        let stem = candle_nn::conv2d(
            2, channels, 3,
            Conv2dConfig { padding: 1, ..Default::default() },
            vb.pp("stem"),
        )?;

        let n_blocks = 7;
        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            blocks.push(ResidualBlock::new(
                channels,
                vb.pp("blocks").pp(&i.to_string()),
            )?);
        }

        // Policy head: 4 channels (matches Python policy_channels)
        let policy_conv = candle_nn::conv2d(
            channels, 4, 1, Default::default(), vb.pp("policy_conv"),
        )?;
        let sq = board_size * board_size;
        let policy_fc = candle_nn::linear(4 * sq, sq, vb.pp("policy_fc"))?;

        // Value head: 256 hidden (matches Python value_hidden)
        let value_conv = candle_nn::conv2d(
            channels, 8, 1, Default::default(), vb.pp("value_conv"),
        )?;
        let value_fc1 = candle_nn::linear(8 * sq, 256, vb.pp("value_fc1"))?;
        let value_fc2 = candle_nn::linear(256, 1, vb.pp("value_fc2"))?;

        Ok(Self {
            stem,
            blocks,
            policy_conv,
            policy_fc,
            value_conv,
            value_fc1,
            value_fc2,
            board_size,
            channels,
        })
    }

    /// Full forward pass. Returns (policy_logits, value).
    /// policy_logits shape: (B, H*W)
    /// value shape: (B, 1), range [-1, 1] via sigmoid mapping
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut x = silu(&self.stem.forward(x)
            .context("stem conv failed")?)
            .context("stem silu failed")?;

        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x)
                .with_context(|| format!("residual block {i} failed"))?;
        }

        // Policy head
        let p = silu(&self.policy_conv.forward(&x)
            .context("policy_conv failed")?)
            .context("policy silu failed")?;
        let (b, c, h, w) = p.dims4()
            .context("policy dims4 failed")?;
        let p = p.reshape((b, c * h * w))
            .context("policy reshape failed")?;
        let p = self.policy_fc.forward(&p)
            .context("policy_fc failed")?;

        // Value head — raw logits → sigmoid → map to [-1, 1]
        let v = silu(&self.value_conv.forward(&x)
            .context("value_conv failed")?)
            .context("value silu failed")?;
        let (b, c, h, w) = v.dims4()
            .context("value dims4 failed")?;
        let v = v.reshape((b, c * h * w))
            .context("value reshape failed")?;
        let v = silu(&self.value_fc1.forward(&v)
            .context("value_fc1 failed")?)
            .context("value_fc1 silu failed")?;
        let v = self.value_fc2.forward(&v)
            .context("value_fc2 failed")?;
        let v = candle_nn::ops::sigmoid(&v)
            .context("value sigmoid failed")?;
        let v = (&v * 2.0)
            .context("value scale failed")?;
        let v = (&v - 1.0)
            .context("value shift failed")?;

        Ok((p, v))
    }

    /// Single-state inference. Returns (policy_logits_vec, value_scalar).
    pub fn predict(&self, state: &Tensor, _device: &Device) -> Result<(Vec<f32>, f32)> {
        let state_batch = state.unsqueeze(0)
            .context("failed to add batch dimension")?;
        let (p_logits, value) = self.forward(&state_batch)
            .context("model forward pass failed")?;
        let p: Vec<f32> = p_logits.squeeze(0)
            .context("failed to squeeze policy logits")?
            .to_vec1()
            .context("failed to convert policy logits to vec")?;
        let v: f32 = value.squeeze(0)
            .context("failed to squeeze value")?
            .squeeze(0)
            .context("failed to squeeze value")?
            .to_vec0()
            .context("failed to convert value to scalar")?;
        Ok((p, v))
    }
}

/// Create a randomly initialized model (for testing without a trained checkpoint).
pub fn create_model(
    board_size: usize,
    channels: usize,
    device: &Device,
) -> Result<(PolicyValueModel, candle_nn::VarMap)> {
    let varmap = candle_nn::VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = PolicyValueModel::new(vb, board_size, channels)?;
    Ok((model, varmap))
}

/// Load a model from safetensors (for inference).
pub fn load_model(
    path: &str,
    board_size: usize,
    channels: usize,
    device: &Device,
) -> Result<PolicyValueModel> {
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)?
    };
    PolicyValueModel::new(vb, board_size, channels)
}
