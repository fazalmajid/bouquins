//! Sentence embeddings with multilingual-e5-base (XLM-RoBERTa), computed
//! in-process with candle: on the GPU with the `cuda` or `metal` feature,
//! otherwise on the CPU.

use crate::xlmr::{mean_pool, Config, Encoder, Packed};
use candle_core::{DType, Device, D};
use candle_nn::VarBuilder;
use std::path::Path;
use tokenizers::{Tokenizer, TruncationParams};

#[cfg(all(feature = "cuda", feature = "metal"))]
compile_error!("the `cuda` and `metal` features are mutually exclusive");

/// Model input limit, including the special tokens.
pub const MAX_TOKENS: usize = 512;
/// Sequences per forward pass. Packed batches carry no padding, so the
/// cost is proportional to the tokens actually present.
const BATCH: usize = 64;

pub struct Embedder {
    model: Encoder,
    tokenizer: Tokenizer,
    device: Device,
    batch: usize,
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The tokenizer from `dir`, without padding or truncation.
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    let mut t = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(err)?;
    t.with_padding(None);
    t.with_truncation(None).map_err(err)?;
    Ok(t)
}

fn load_config(dir: &Path) -> Result<Config, String> {
    let data = std::fs::read(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
    serde_json::from_slice(&data).map_err(|e| format!("config.json: {e}"))
}

fn weights(dir: &Path, dtype: DType, device: &Device) -> Result<VarBuilder<'static>, String> {
    // SAFETY: the weights file is not modified while mapped.
    unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], dtype, device) }
        .map_err(|e| format!("model.safetensors: {e}"))
}

impl Embedder {
    pub fn load(dir: &Path) -> Result<Embedder, String> {
        #[cfg(not(feature = "metal"))]
        let device = if cfg!(feature = "cuda") {
            Device::new_cuda(0).map_err(|e| format!("CUDA device 0: {e}"))?
        } else {
            Device::Cpu
        };
        #[cfg(feature = "metal")]
        let device = Device::new_metal(0).map_err(|e| format!("Metal device 0: {e}"))?;
        #[cfg(not(feature = "metal"))]
        let dtype = if device.is_cuda() { DType::F16 } else { DType::F32 };
        #[cfg(feature = "metal")]
        let dtype = DType::F16;
        let config = load_config(dir)?;
        let model = Encoder::new(&config, weights(dir, dtype, &device)?).map_err(err)?;
        let mut tokenizer = load_tokenizer(dir)?;
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: MAX_TOKENS, ..Default::default() }))
            .map_err(err)?;
        Ok(Embedder { model, tokenizer, device, batch: BATCH })
    }

    pub fn device_name(&self) -> &'static str {
        #[cfg(feature = "metal")]
        if self.device.is_metal() {
            return "Metal";
        }
        if self.device.is_cuda() {
            "CUDA"
        } else {
            "CPU"
        }
    }

    /// Unit-length embedding of a search query.
    pub fn query(&self, text: &str) -> Result<Vec<f32>, String> {
        let mut v = self.embed(vec![format!("query: {text}")])?;
        Ok(v.pop().unwrap_or_default())
    }

    /// Unit-length embeddings of passages, in order.
    pub fn passages(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        self.embed(texts.iter().map(|t| format!("passage: {t}")).collect())
    }

    fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch) {
            out.extend(self.forward(batch.to_vec())?);
        }
        Ok(out)
    }

    fn forward(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        let enc = self.tokenizer.encode_batch(texts, true).map_err(err)?;
        let seqs: Vec<&[u32]> = enc.iter().map(|e| e.get_ids()).collect();
        let pooled = (|| {
            let batch = Packed::new(&seqs, self.model.pad_id(), &self.device)?;
            let hidden = self.model.forward(&batch)?;
            let mean = mean_pool(&hidden, &batch.lens)?;
            let norm = mean.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
            mean.broadcast_div(&norm)?.to_vec2::<f32>()
        })()
        .map_err(err)?;
        Ok(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir() -> Option<std::path::PathBuf> {
        let d = std::path::PathBuf::from(std::env::var_os("BOUQUINS_MODEL")?);
        d.join("model.safetensors").exists().then_some(d)
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Needs BOUQUINS_MODEL pointing at a downloaded model directory.
    #[test]
    fn multilingual_ranking() {
        let Some(dir) = model_dir() else {
            eprintln!("BOUQUINS_MODEL not set; skipping");
            return;
        };
        let e = Embedder::load(&dir).unwrap();
        let passages = [
            "Le chat dort paisiblement sur le canapé du salon.".to_owned(),
            "TCP retransmits segments when acknowledgements time out.".to_owned(),
            "La recette demande trois œufs, du sucre et de la farine.".to_owned(),
        ];
        let p = e.passages(&passages).unwrap();
        for v in &p {
            assert_eq!(v.len(), 768);
            assert!((dot(v, v) - 1.0).abs() < 1e-3);
        }
        let rank = |q: &str| {
            let q = e.query(q).unwrap();
            (0..p.len()).max_by(|&a, &b| dot(&q, &p[a]).total_cmp(&dot(&q, &p[b]))).unwrap()
        };
        assert_eq!(rank("où dort le chat ?"), 0);
        assert_eq!(rank("network protocol reliability"), 1);
        assert_eq!(rank("how do I bake a cake"), 2);
    }

    /// The packed encoder agrees with candle's padded XLM-RoBERTa.
    #[test]
    fn matches_reference_model() {
        use candle_core::Tensor;
        use candle_transformers::models::xlm_roberta as reference;
        let Some(dir) = model_dir() else { return };
        let e = Embedder::load(&dir).unwrap();
        let texts = vec![
            "passage: Une phrase courte.".to_owned(),
            format!("passage: {}", "A much longer passage about memory allocators. ".repeat(30)),
        ];
        let ours = e.forward(texts.clone()).unwrap();

        // Reference: f32, padded batch with an attention mask.
        let dev = Device::Cpu;
        let cfg: reference::Config =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let model = reference::XLMRobertaModel::new(&cfg, weights(&dir, DType::F32, &dev).unwrap()).unwrap();
        for (text, ours) in texts.iter().zip(&ours) {
            let enc = e.tokenizer.encode(text.as_str(), true).unwrap();
            let ids = Tensor::new(enc.get_ids(), &dev).unwrap().unsqueeze(0).unwrap();
            let mask = ids.ones_like().unwrap();
            let h = model.forward(&ids, &mask, &ids.zeros_like().unwrap(), None, None, None).unwrap();
            let mean = h.mean(1).unwrap();
            let norm = mean.sqr().unwrap().sum_keepdim(D::Minus1).unwrap().sqrt().unwrap();
            let r = mean.broadcast_div(&norm).unwrap().to_vec2::<f32>().unwrap().remove(0);
            let cos = dot(&r, ours);
            assert!(cos > 0.999, "cosine {cos}");
        }
    }

    /// Throughput by batch size and f16 accumulation. Run with
    /// `cargo test --release --features cuda -- --ignored --nocapture bench`,
    /// or with `--features metal`.
    #[test]
    #[ignore]
    fn bench() {
        let Some(dir) = model_dir() else { return };
        let mut e = Embedder::load(&dir).unwrap();
        let para = "Le protocole TCP retransmet les segments perdus quand le délai expire. ";
        let texts: Vec<String> = (0..512).map(|i| format!("{i} {}", para.repeat(26))).collect();
        let tokens = e.tokenizer.encode(format!("passage: {}", texts[0]), true).unwrap().len();
        e.passages(&texts[..64]).unwrap(); // warm up
        // Reduced-precision accumulation is a CUDA setting: one pass on Metal.
        #[cfg(not(feature = "metal"))]
        let modes = [false, true];
        #[cfg(feature = "metal")]
        let modes = [false];
        for reduced in modes {
            #[cfg(feature = "cuda")]
            candle_core::cuda::set_gemm_reduced_precision_f16(reduced);
            for batch in [16, 32, 64, 128] {
                e.batch = batch;
                let t = std::time::Instant::now();
                e.passages(&texts).unwrap();
                let rate = texts.len() as f64 / t.elapsed().as_secs_f64();
                eprintln!("tokens {tokens} reduced {reduced} batch {batch}: {rate:.0} passages/s");
            }
        }
    }
}
