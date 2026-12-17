//! XLM-RoBERTa encoder over packed sequences: the tokens of a batch are
//! concatenated with no padding, so no attention mask is needed. On CUDA,
//! attention is flash-attention 2 (varlen); elsewhere it is computed one
//! sequence at a time, with a fused kernel on Metal.
//!
//! Weight names follow Hugging Face's `XLMRobertaModel` checkpoints.

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{embedding, layer_norm, linear, ops::softmax_last_dim, Embedding, LayerNorm, Linear, VarBuilder};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f64,
    pub pad_token_id: u32,
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    intermediate: Linear,
    out: Linear,
    out_norm: LayerNorm,
}

pub struct Encoder {
    words: Embedding,
    positions: Embedding,
    /// Row 0 of the token type embeddings; every token has type 0.
    token_type: Tensor,
    norm: LayerNorm,
    layers: Vec<Layer>,
    heads: usize,
    head_dim: usize,
    pad: u32,
}

/// A batch of sequences, concatenated.
pub struct Packed {
    /// Token ids, shape (total,).
    pub ids: Tensor,
    /// Position ids, shape (total,).
    pub positions: Tensor,
    /// Cumulative sequence lengths starting at 0, shape (batch + 1,), u32.
    /// Read only by the CUDA flash-attention path.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub offsets: Tensor,
    pub lens: Vec<usize>,
}

impl Packed {
    pub fn new(seqs: &[&[u32]], pad: u32, device: &candle_core::Device) -> Result<Packed> {
        let total: usize = seqs.iter().map(|s| s.len()).sum();
        let mut ids = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(seqs.len() + 1);
        offsets.push(0u32);
        for s in seqs {
            ids.extend_from_slice(s);
            // RoBERTa numbers positions from pad + 1.
            positions.extend((0..s.len() as u32).map(|i| pad + 1 + i));
            offsets.push(ids.len() as u32);
        }
        Ok(Packed {
            ids: Tensor::from_vec(ids, total, device)?,
            positions: Tensor::from_vec(positions, total, device)?,
            offsets: Tensor::from_vec(offsets, seqs.len() + 1, device)?,
            lens: seqs.iter().map(|s| s.len()).collect(),
        })
    }
}

impl Encoder {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Encoder> {
        let h = cfg.hidden_size;
        let e = vb.pp("embeddings");
        let words = embedding(cfg.vocab_size, h, e.pp("word_embeddings"))?;
        let positions = embedding(cfg.max_position_embeddings, h, e.pp("position_embeddings"))?;
        let token_type = e
            .get((cfg.type_vocab_size, h), "token_type_embeddings.weight")?
            .get(0)?;
        let norm = layer_norm(h, cfg.layer_norm_eps, e.pp("LayerNorm"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let l = vb.pp(format!("encoder.layer.{i}"));
            let a = l.pp("attention");
            layers.push(Layer {
                query: linear(h, h, a.pp("self.query"))?,
                key: linear(h, h, a.pp("self.key"))?,
                value: linear(h, h, a.pp("self.value"))?,
                attn_out: linear(h, h, a.pp("output.dense"))?,
                attn_norm: layer_norm(h, cfg.layer_norm_eps, a.pp("output.LayerNorm"))?,
                intermediate: linear(h, cfg.intermediate_size, l.pp("intermediate.dense"))?,
                out: linear(cfg.intermediate_size, h, l.pp("output.dense"))?,
                out_norm: layer_norm(h, cfg.layer_norm_eps, l.pp("output.LayerNorm"))?,
            });
        }
        Ok(Encoder {
            words,
            positions,
            token_type,
            norm,
            layers,
            heads: cfg.num_attention_heads,
            head_dim: h / cfg.num_attention_heads,
            pad: cfg.pad_token_id,
        })
    }

    pub fn pad_id(&self) -> u32 {
        self.pad
    }

    /// Hidden states of every token, shape (total, hidden).
    pub fn forward(&self, batch: &Packed) -> Result<Tensor> {
        let mut x = (self.words.forward(&batch.ids)? + self.positions.forward(&batch.positions)?)?
            .broadcast_add(&self.token_type)?;
        x = self.norm.forward(&x)?;
        for l in &self.layers {
            x = self.layer(l, &x, batch)?;
        }
        Ok(x)
    }

    fn layer(&self, l: &Layer, x: &Tensor, batch: &Packed) -> Result<Tensor> {
        let total = x.dim(0)?;
        let split = |t: Tensor| t.reshape((total, self.heads, self.head_dim));
        let q = split(l.query.forward(x)?)?;
        let k = split(l.key.forward(x)?)?;
        let v = split(l.value.forward(x)?)?;
        let a = self.attention(&q, &k, &v, batch)?.reshape((total, self.heads * self.head_dim))?;
        let x = l.attn_norm.forward(&(l.attn_out.forward(&a)? + x)?)?;
        let h = l.intermediate.forward(&x)?.gelu_erf()?;
        l.out_norm.forward(&(l.out.forward(&h)? + x)?)
    }

    /// Attention within each sequence; q, k, v have shape (total, heads, dim).
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, batch: &Packed) -> Result<Tensor> {
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        #[cfg(feature = "cuda")]
        if q.device().is_cuda() && q.dtype() == DType::F16 {
            let max = batch.lens.iter().copied().max().unwrap_or(0);
            return candle_flash_attn::flash_attn_varlen(
                q,
                k,
                v,
                &batch.offsets,
                &batch.offsets,
                max,
                max,
                scale,
                false,
            );
        }
        #[cfg(feature = "metal")]
        if q.device().is_metal() {
            return sdpa_attention(q, k, v, &batch.lens, scale);
        }
        reference_attention(q, k, v, &batch.lens, scale)
    }
}

/// Fused attention on Metal. sdpa has no variable-length packing, so it is
/// called once per sequence.
#[cfg(feature = "metal")]
fn sdpa_attention(q: &Tensor, k: &Tensor, v: &Tensor, lens: &[usize], scale: f32) -> Result<Tensor> {
    let mut outs = Vec::with_capacity(lens.len());
    let mut off = 0;
    for &n in lens {
        // (n, heads, dim) -> (1, heads, n, dim)
        let part = |t: &Tensor| t.narrow(0, off, n)?.transpose(0, 1)?.unsqueeze(0)?.contiguous();
        let o = candle_nn::ops::sdpa(&part(q)?, &part(k)?, &part(v)?, None, false, scale, 1.0)?;
        outs.push(o.squeeze(0)?.transpose(0, 1)?);
        off += n;
    }
    Tensor::cat(&outs, 0)
}

/// Plain softmax attention, one sequence at a time.
pub fn reference_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    lens: &[usize],
    scale: f32,
) -> Result<Tensor> {
    let mut outs = Vec::with_capacity(lens.len());
    let mut off = 0;
    for &n in lens {
        // (n, heads, dim) -> (heads, n, dim)
        let part = |t: &Tensor| t.narrow(0, off, n)?.transpose(0, 1)?.contiguous();
        let (qs, ks, vs) = (part(q)?, part(k)?, part(v)?);
        let dtype = qs.dtype();
        // Scores in f32 for a stable softmax.
        let scores = (qs.to_dtype(DType::F32)?.matmul(&ks.to_dtype(DType::F32)?.t()?)? * scale as f64)?;
        let p = softmax_last_dim(&scores)?.to_dtype(dtype)?;
        outs.push(p.matmul(&vs)?.transpose(0, 1)?);
        off += n;
    }
    Tensor::cat(&outs, 0)
}

/// Mean of each sequence's hidden states, shape (batch, hidden), in f32.
pub fn mean_pool(hidden: &Tensor, lens: &[usize]) -> Result<Tensor> {
    let total: usize = lens.iter().sum();
    let mut w = vec![0f32; lens.len() * total];
    let mut off = 0;
    for (i, &n) in lens.iter().enumerate() {
        let row = &mut w[i * total + off..i * total + off + n];
        row.fill(1.0 / n as f32);
        off += n;
    }
    let w = Tensor::from_vec(w, (lens.len(), total), hidden.device())?;
    w.matmul(&hidden.to_dtype(DType::F32)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn pooling_averages_each_sequence() {
        let h = Tensor::new(&[[1f32, 0.], [3., 2.], [5., 4.]], &Device::Cpu).unwrap();
        let p = mean_pool(&h, &[2, 1]).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(p, [[2., 1.], [5., 4.]]);
    }

    #[test]
    fn packing() {
        let p = Packed::new(&[&[5, 6, 7], &[8]], 1, &Device::Cpu).unwrap();
        assert_eq!(p.positions.to_vec1::<u32>().unwrap(), [2, 3, 4, 2]);
        assert_eq!(p.offsets.to_vec1::<u32>().unwrap(), [0, 3, 4]);
        assert_eq!(p.lens, [3, 1]);
    }

    /// Flash attention agrees with the reference on uneven sequences.
    #[cfg(feature = "cuda")]
    #[test]
    fn flash_matches_reference() {
        let dev = Device::new_cuda(0).unwrap();
        let lens = [5usize, 130, 1, 64];
        let total: usize = lens.iter().sum();
        let r = |seed: f32| {
            Tensor::arange(0f32, (total * 12 * 64) as f32, &dev)
                .unwrap()
                .affine(0.37, seed as f64)
                .unwrap()
                .sin()
                .unwrap()
                .reshape((total, 12, 64))
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        let (q, k, v) = (r(0.1), r(0.7), r(1.3));
        let seqs: Vec<Vec<u32>> = lens.iter().map(|&n| vec![0; n]).collect();
        let refs: Vec<&[u32]> = seqs.iter().map(|s| s.as_slice()).collect();
        let batch = Packed::new(&refs, 1, &dev).unwrap();
        let flash = candle_flash_attn::flash_attn_varlen(
            &q, &k, &v, &batch.offsets, &batch.offsets, 130, 130, 0.125, false,
        )
        .unwrap();
        let plain = reference_attention(&q, &k, &v, &lens, 0.125).unwrap();
        let diff = (flash.to_dtype(DType::F32).unwrap() - plain.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-2, "max difference {diff}");
    }

    /// Metal's fused attention agrees with the reference on uneven sequences.
    #[cfg(feature = "metal")]
    #[test]
    fn sdpa_matches_reference() {
        let dev = Device::new_metal(0).unwrap();
        let lens = [5usize, 130, 1, 64];
        let total: usize = lens.iter().sum();
        let r = |seed: f32| {
            Tensor::arange(0f32, (total * 12 * 64) as f32, &dev)
                .unwrap()
                .affine(0.37, seed as f64)
                .unwrap()
                .sin()
                .unwrap()
                .reshape((total, 12, 64))
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        let (q, k, v) = (r(0.1), r(0.7), r(1.3));
        let fused = sdpa_attention(&q, &k, &v, &lens, 0.125).unwrap();
        let plain = reference_attention(&q, &k, &v, &lens, 0.125).unwrap();
        let diff = (fused.to_dtype(DType::F32).unwrap() - plain.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-2, "max difference {diff}");
    }
}

