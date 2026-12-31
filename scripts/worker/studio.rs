//! BNO worker extensions for Plakat 7.21.0. No runtime dependencies beyond
//! Plakat's lockfile. Inference code never opens training sidecars.
use super::trainer::SdStyleTrainRequest;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, Var, backprop::GradStore};
use candle_nn::optim::ParamsAdamW;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

type Hash = [u8; 32];
type Tensors = HashMap<String, Tensor>;

fn enabled(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

pub(super) fn precision(studio: bool, device: &Device) -> DType {
    if device.is_cpu() || (studio && enabled("BNO_FP32")) {
        DType::F32
    } else {
        DType::BF16
    }
}

fn fingerprint(path: &Path) -> Result<Hash> {
    let mut h = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut h)?;
    Ok(h.finalize().into())
}

// Sidecars contain a SafeTensors payload and a 32-byte checksum bound to
// their expected context. Publish only a fully written file, never a prefix.
fn store(path: &Path, key: &Hash, tensors: &Tensors) -> Result<()> {
    let dir = path.parent().context("Missing sidecar parent")?;
    fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    candle_core::safetensors::save(tensors, file.path())?;
    let mut h = Sha256::new();
    h.update(key);
    file.seek(SeekFrom::Start(0))?;
    std::io::copy(&mut file, &mut h)?;
    file.write_all(&h.finalize())?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

fn load(path: &Path, key: &Hash, max: usize) -> Result<Tensors> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "Expected a regular sidecar"
    );
    let mut bytes = Vec::new();
    File::open(path)?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        (33..=max).contains(&bytes.len()),
        "Invalid training data size"
    );
    let (payload, checksum) = bytes.split_at(bytes.len() - 32);
    let mut h = Sha256::new();
    h.update(key);
    h.update(payload);
    ensure!(
        &h.finalize()[..] == checksum,
        "Training data checksum mismatch"
    );
    Ok(candle_core::safetensors::load_buffer(
        payload,
        &Device::Cpu,
    )?)
}

fn finite(value: &Tensor, nonnegative: bool) -> Result<()> {
    ensure!(
        value
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|x| x.is_finite() && (!nonnegative || *x >= 0.0)),
        "Invalid tensor value"
    );
    Ok(())
}

pub(super) struct Data {
    device: Device,
    dtype: DType,
    size: u32,
    xl: bool,
    mask: bool,
    buckets: bool,
    cache: Option<PathBuf>,
    vae: Hash,
    clip: Hash,
    run: Option<Hash>,
}

impl Data {
    pub(super) fn new(
        req: &SdStyleTrainRequest,
        dtype: DType,
        sources: &[PathBuf],
    ) -> Result<Self> {
        let mut data = Self {
            device: req.device.clone(),
            dtype,
            size: req.size,
            xl: req.model == "sdxl",
            mask: req.studio && enabled("BNO_MASKS"),
            buckets: req.studio && enabled("BNO_BUCKETS"),
            cache: None,
            vae: [0; 32],
            clip: [0; 32],
            run: None,
        };
        if !req.studio {
            return Ok(data);
        }
        ensure!(
            req.class_images.is_empty(),
            "BNO Studio does not accept class images"
        );
        ensure!(sources.len() >= 3, "Missing encoder components");
        data.cache = std::env::var_os("BNO_TRAIN_CACHE").map(PathBuf::from);
        if let Some(root) = &data.cache {
            ensure!(root.is_absolute(), "Training cache path must be absolute");
        }
        let mut tag = Sha256::new();
        tag.update(b"bno-training-v2.0");
        tag.update(format!(
            "{}:{dtype:?}:{:?}",
            req.model,
            req.device.location()
        ));
        let mut vae = tag.clone();
        vae.update(fingerprint(&sources[0])?);
        data.vae = vae.finalize().into();
        for component in &sources[1..] {
            tag.update(fingerprint(component)?);
        }
        data.clip = tag.finalize().into();

        // Preserve dataset order, the effective prompt, masks and all
        // training parameters except the requested stopping point.
        let mut run = Sha256::new();
        run.update(data.vae);
        run.update(data.clip);
        run.update(req.rank.to_le_bytes());
        run.update(req.lr.to_le_bytes());
        run.update(req.size.to_le_bytes());
        run.update([data.buckets as u8, data.mask as u8]);
        for image in &req.images {
            run.update(fingerprint(image)?);
            let sidecar = image.with_extension("txt");
            if req.caption_files && sidecar.try_exists()? {
                run.update(fingerprint(&sidecar)?);
            } else {
                run.update(Sha256::digest(req.trigger.as_bytes()));
            }
            let mask = image.with_extension("mask");
            if data.mask && mask.try_exists()? {
                run.update(fingerprint(&mask)?);
            } else {
                run.update([0; 32]);
            }
        }
        data.run = Some(run.finalize().into());
        Ok(data)
    }

    pub(super) fn key(&self, unet: &Path) -> Result<Option<Hash>> {
        let Some(run) = self.run else { return Ok(None) };
        let mut key = Sha256::new();
        key.update(run);
        key.update(fingerprint(unet)?);
        Ok(Some(key.finalize().into()))
    }

    fn dimensions(&self, image: &Path) -> Result<(u32, u32)> {
        if !self.buckets {
            return Ok((self.size, self.size));
        }
        let (w, h) = image::image_dimensions(image)?;
        ensure!(
            [w, h]
                .iter()
                .all(|n| (128..=1024).contains(n) && n % 64 == 0)
                && w * h <= self.size.saturating_mul(self.size),
            "Invalid training bucket {w} × {h}"
        );
        Ok((w, h))
    }

    fn cached(
        &self,
        key: Sha256,
        label: &str,
        encode: impl FnOnce() -> Result<Vec<Tensor>>,
        valid: impl Fn(&[Tensor]) -> bool,
    ) -> Result<Vec<Tensor>> {
        let Some(dir) = &self.cache else {
            return encode();
        };
        let key = key.finalize();
        let path = dir.join(format!("{label}-{key:x}.bnocache"));
        let key: Hash = key.into();
        if path.exists() {
            let cached = (|| -> Result<Vec<Tensor>> {
                let map = load(&path, &key, 16 * 1024 * 1024)?;
                let mut values = Vec::new();
                for i in 0..map.len() {
                    let t = map.get(&i.to_string()).context("Missing cached tensor")?;
                    ensure!(t.dtype() == self.dtype, "Wrong tensor precision");
                    finite(t, false)?;
                    values.push(t.to_device(&self.device)?);
                }
                ensure!(valid(&values), "Wrong tensor shape");
                Ok(values)
            })();
            match cached {
                Ok(v) => {
                    tracing::info!("BNO reused {label}");
                    return Ok(v);
                }
                Err(_) => tracing::warn!("BNO rebuilding invalid {label} entry"),
            }
        }
        let encoded = encode()?;
        let mut values = Tensors::new();
        for (i, value) in encoded.iter().enumerate() {
            let cpu = value.to_device(&Device::Cpu)?;
            finite(&cpu, false)?;
            values.insert(i.to_string(), cpu);
        }
        if let Err(e) = store(&path, &key, &values) {
            tracing::warn!("Could not save {label} cache: {e}");
        }
        Ok(encoded)
    }

    pub(super) fn latent(
        &self,
        image: &Path,
        encode: impl FnOnce(u32, u32) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (w, h) = self.dimensions(image)?;
        if self.cache.is_none() {
            return encode(w, h);
        }
        let mut key = Sha256::new();
        key.update(self.vae);
        key.update(w.to_le_bytes());
        key.update(h.to_le_bytes());
        key.update(fingerprint(image)?);
        let mut values = self.cached(
            key,
            "latent",
            || Ok(vec![encode(w, h)?]),
            |v| v.len() == 1 && v[0].dims() == [1, 4, h as usize / 8, w as usize / 8],
        )?;
        Ok(values.remove(0))
    }

    pub(super) fn condition(
        &self,
        prompt: &str,
        encode: impl FnOnce() -> Result<Vec<Tensor>>,
    ) -> Result<Vec<Tensor>> {
        let mut key = Sha256::new();
        key.update(self.clip);
        key.update(prompt.as_bytes());
        self.cached(key, "conditioning", encode, |v| {
            if self.xl {
                v.len() == 2
                    && matches!(v[0].dims(), [1, n, 2048] if *n!=0)
                    && v[1].dims() == [1, 1280]
            } else {
                v.len() == 1 && matches!(v[0].dims(), [1, n, 768 | 1024] if *n!=0)
            }
        })
    }

    pub(super) fn masks(&self, images: &[PathBuf]) -> Result<Vec<Option<Tensor>>> {
        images
            .iter()
            .map(|image| {
                let sidecar = image.with_extension("mask");
                if !self.mask || !sidecar.try_exists()? {
                    return Ok(None);
                }
                let (w, h) = self.dimensions(image)?;
                let input = image::ImageReader::with_format(
                    std::io::BufReader::new(File::open(sidecar)?),
                    image::ImageFormat::Png,
                );
                let mask = input.decode()?.into_luma8();
                ensure!(
                    mask.dimensions() == (w, h),
                    "Training mask must match its staged image"
                );
                let small = image::imageops::resize(
                    &mask,
                    w / 8,
                    h / 8,
                    image::imageops::FilterType::Triangle,
                );
                let bytes = small.as_raw();
                let mean = bytes.iter().map(|v| *v as f32).sum::<f32>() / bytes.len() as f32;
                ensure!(
                    mean > 0.0,
                    "An empty training mask excludes the entire image"
                );
                let values = bytes.iter().map(|b| *b as f32 / mean).collect::<Vec<_>>();
                Ok(Some(Tensor::from_vec(
                    values,
                    (1, 1, h as usize / 8, w as usize / 8),
                    &self.device,
                )?))
            })
            .collect()
    }
}

pub(super) fn loss(pred: &Tensor, target: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let residual = (pred - target)?.to_dtype(DType::F32)?.sqr()?;
    let weighted = if let Some(mask) = mask {
        residual.broadcast_mul(mask)?
    } else {
        residual
    };
    Ok(weighted.mean_all()?)
}

// Candle 0.10.2's AdamW keeps the moments private. This implementation uses
// its ParamsAdamW and the same operations, with explicit checkpoint IO.
struct Slot {
    weight: Var,
    first: Tensor,
    second: Tensor,
}

pub(super) struct Optimizer {
    slots: Vec<Slot>,
    cfg: ParamsAdamW,
    step: usize,
    warmup: bool,
    seed: u64,
    run: Option<Hash>,
}

impl Optimizer {
    pub(super) fn new(vars: &[Var], lr: f64, run: Option<Hash>) -> Result<Self> {
        let slots = vars
            .iter()
            .map(|var| {
                ensure!(var.dtype() == DType::F32, "Expected FP32 adapters");
                Ok(Slot {
                    weight: var.clone(),
                    first: var.zeros_like()?,
                    second: var.zeros_like()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            slots,
            cfg: ParamsAdamW {
                lr,
                ..Default::default()
            },
            step: 0,
            warmup: false,
            seed: rand::random(),
            run,
        })
    }

    // Stateless per-step draws allow an interrupted run to resume at the same
    // noise sample and timestep without sharing a device's global RNG.
    pub(super) fn draw(&self, x: &Tensor, step: usize) -> Result<(Tensor, usize)> {
        let mut rng = StdRng::seed_from_u64(self.seed.wrapping_add(step as u64));
        let t = rng.gen_range(0..1000_usize);
        let mut vals = Vec::with_capacity(x.elem_count());
        while vals.len() < x.elem_count() {
            let r = (-2.0 * (1.0 - rng.r#gen::<f32>()).ln()).sqrt();
            let (s, c) = (rng.r#gen::<f32>() * std::f32::consts::TAU).sin_cos();
            vals.extend([r * c, r * s]);
        }
        vals.truncate(x.elem_count());
        Ok((
            Tensor::from_vec(vals, x.dims(), x.device())?.to_dtype(x.dtype())?,
            t,
        ))
    }

    pub(super) fn step(&mut self, grads: &GradStore) -> Result<()> {
        self.step += 1;
        let cfg = &self.cfg;
        let lr = if self.warmup {
            cfg.lr * self.step.min(50) as f64 / 50.0
        } else {
            cfg.lr
        };
        let scale1 = 1.0 / (1.0 - cfg.beta1.powi(self.step as i32));
        let scale2 = 1.0 / (1.0 - cfg.beta2.powi(self.step as i32));
        for slot in &mut self.slots {
            let g = grads
                .get(&slot.weight)
                .context("A trainable adapter has no gradient")?
                .detach();
            slot.first = ((&slot.first * cfg.beta1)? + (&g * (1.0 - cfg.beta1))?)?;
            slot.second = ((&slot.second * cfg.beta2)? + (g.sqr()? * (1.0 - cfg.beta2))?)?;
            let denom = ((&slot.second * scale2)?.sqrt()? + cfg.eps)?;
            let delta = ((&slot.first * scale1)? / denom)?;
            let previous = (slot.weight.as_tensor().detach() * (1.0 - lr * cfg.weight_decay))?;
            slot.weight.set(&(previous - (delta * lr)?)?)?;
        }
        Ok(())
    }

    fn state_key(run: Hash, ckpt: &Path, step: usize) -> Result<Hash> {
        let mut h = Sha256::new();
        h.update(run);
        h.update(fingerprint(ckpt)?);
        h.update(step.to_le_bytes());
        Ok(h.finalize().into())
    }

    pub(super) fn save(&self, ckpt: &Path, step: usize) -> Result<()> {
        let Some(run) = self.run else { return Ok(()) };
        let mut map = Tensors::new();
        for (i, slot) in self.slots.iter().enumerate() {
            for (field, t) in [
                ("w", slot.weight.as_tensor()),
                ("m", &slot.first),
                ("v", &slot.second),
            ] {
                map.insert(format!("{i}.{field}"), t.to_device(&Device::Cpu)?);
            }
        }
        let metadata = [
            u32::try_from(self.step)?,
            self.warmup as u32,
            self.seed as u32,
            (self.seed >> 32) as u32,
        ];
        map.insert("state".into(), Tensor::new(&metadata, &Device::Cpu)?);
        let key = Self::state_key(run, ckpt, step)?;
        store(&ckpt.with_extension("bnostate"), &key, &map).context("Could not write AdamW state")
    }

    pub(super) fn restore(&mut self, ckpt: Option<&Path>, step: usize) -> Result<()> {
        let Some(ckpt) = ckpt else { return Ok(()) };
        let path = ckpt.with_extension("bnostate");
        if let Some(run) = self.run
            && path.try_exists()?
        {
            let key = Self::state_key(run, ckpt, step)?;
            let max = 8 * 1024 * 1024
                + self
                    .slots
                    .iter()
                    .map(|s| s.weight.elem_count() * 12)
                    .sum::<usize>();
            let mut map=load(&path,&key,max).context(
                "Cannot restore AdamW. Check the training images, captions, model, settings and checkpoint."
            )?;
            let meta = map
                .remove("state")
                .context("Missing state")?
                .to_vec1::<u32>()?;
            ensure!(
                meta.len() == 4
                    && meta[1] <= 1
                    && meta[0] != 0
                    && meta[0] as usize <= step
                    && map.len() == 3 * self.slots.len(),
                "Invalid AdamW state"
            );
            self.step = meta[0] as usize;
            self.warmup = meta[1] != 0;
            self.seed = (meta[2] as u64) | ((meta[3] as u64) << 32);
            for (i, slot) in self.slots.iter_mut().enumerate() {
                let mut take = |field: &str| -> Result<Tensor> {
                    let t = map
                        .remove(&format!("{i}.{field}"))
                        .context("Missing optimizer tensor")?;
                    ensure!(
                        t.dtype() == DType::F32 && t.dims() == slot.weight.dims(),
                        "Optimizer shape mismatch"
                    );
                    finite(&t, field == "v")?;
                    Ok(t.to_device(slot.weight.device())?)
                };
                slot.weight.set(&take("w")?)?;
                slot.first = take("m")?;
                slot.second = take("v")?;
            }
            tracing::info!("BNO restored FP32 weights and AdamW moments at step {step}");
        } else {
            self.warmup = step > 0;
            tracing::warn!("Weights only. Warming up AdamW over 50 steps.");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::optim::{AdamW, Optimizer as _};

    fn weights() -> Result<Var> {
        Ok(Var::from_tensor(&Tensor::new(
            &[2f32, -1.0],
            &Device::Cpu,
        )?)?)
    }

    fn data(path: &Path) -> Data {
        Data {
            device: Device::Cpu,
            dtype: DType::F32,
            size: 192,
            xl: false,
            mask: true,
            buckets: true,
            cache: Some(path.to_owned()),
            vae: [0; 32],
            clip: [0; 32],
            run: Some([0; 32]),
        }
    }

    #[test]
    fn adamw_matches_candle_and_resumes_from_full_precision() -> Result<()> {
        let w = weights()?;
        let baseline = weights()?;
        let mut opt = Optimizer::new(std::slice::from_ref(&w), 0.01, Some([4; 32]))?;
        let mut candle = AdamW::new_lr(vec![baseline.clone()], 0.01)?;
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("style-step3.safetensors");
        fs::write(&path, b"fixture")?;
        for _ in 0..3 {
            opt.step(&w.sqr()?.mean_all()?.backward()?)?;
            candle.backward_step(&baseline.sqr()?.mean_all()?)?;
            assert_eq!(w.to_vec1::<f32>()?, baseline.to_vec1::<f32>()?);
        }
        opt.save(&path, 3)?;
        let target = weights()?;
        let mut resumed = Optimizer::new(std::slice::from_ref(&target), 0.01, Some([4; 32]))?;
        resumed.restore(Some(&path), 3)?;
        let (noise, step) = opt.draw(&w, 3)?;
        let (new_noise, new_step) = resumed.draw(&target, 3)?;
        assert_eq!(noise.to_vec1::<f32>()?, new_noise.to_vec1::<f32>()?);
        assert_eq!(step, new_step);
        resumed.step(&target.sqr()?.mean_all()?.backward()?)?;
        candle.backward_step(&baseline.sqr()?.mean_all()?)?;
        assert_eq!(baseline.to_vec1::<f32>()?, target.to_vec1::<f32>()?);
        assert!(resumed.restore(Some(&path), 4).is_err());
        resumed.run = Some([2; 32]);
        assert!(resumed.restore(Some(&path), 3).is_err());
        resumed.run = Some([4; 32]);
        fs::write(&path, b"different checkpoint")?;
        assert!(resumed.restore(Some(&path), 3).is_err());
        fs::write(&path, b"fixture")?;
        fs::write(path.with_extension("bnostate"), b"truncated")?;
        assert!(resumed.restore(Some(&path), 3).is_err());
        Ok(())
    }

    #[test]
    fn masked_loss_is_normalized_and_ignores_the_background() -> Result<()> {
        let pred = Var::from_tensor(&Tensor::new(&[[[[3f32, 9.0]]]], &Device::Cpu)?)?;
        let mask = Tensor::new(&[[[[2f32, 0.0]]]], &Device::Cpu)?;
        let error = loss(&pred, &pred.zeros_like()?, Some(&mask))?;
        assert_eq!(error.to_scalar::<f32>()?, 9.0);
        let grads = error.backward()?;
        let g = grads.get(&pred).unwrap().flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(g, [6.0, 0.0]);
        Ok(())
    }

    #[test]
    fn aspect_buckets_and_latents_use_exact_input_pixels_and_vae() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut d = data(temp.path());
        let p = temp.path().join("image.png");
        let calls = std::cell::Cell::new(0);
        let encode = |w, h| -> Result<_> {
            calls.set(calls.get() + 1);
            Ok(Tensor::zeros(
                (1, 4, h as usize / 8, w as usize / 8),
                DType::F32,
                &Device::Cpu,
            )?)
        };
        image::GrayImage::new(128, 192).save(&p)?;
        assert_eq!(d.latent(&p, encode)?.dims(), &[1, 4, 24, 16]);
        d.latent(&p, encode)?;
        assert_eq!(calls.get(), 1);
        d.vae[0] = 1;
        d.latent(&p, encode)?;
        image::GrayImage::from_pixel(128, 192, image::Luma([1])).save(&p)?;
        d.latent(&p, encode)?;
        assert_eq!(calls.get(), 3);
        image::GrayImage::new(128, 191).save(&p)?;
        assert!(d.latent(&p, encode).is_err());
        image::GrayImage::new(256, 256).save(&p)?;
        assert!(d.latent(&p, encode).is_err());
        Ok(())
    }

    #[test]
    fn conditioning_reuses_only_matching_prompts_and_encoders() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut d = data(temp.path());
        let calls = std::cell::Cell::new(0);
        let encode = || -> Result<_> {
            calls.set(calls.get() + 1);
            Ok(vec![Tensor::zeros((1, 77, 768), DType::F32, &Device::Cpu)?])
        };
        d.condition("one", encode)?;
        d.condition("one", encode)?;
        assert_eq!(calls.get(), 1);
        let p = fs::read_dir(temp.path())?.next().unwrap()?.path();
        fs::write(p, b"incomplete")?;
        d.condition("one", encode)?;
        d.condition("two", encode)?;
        d.clip[0] = 2;
        d.condition("two", encode)?;
        assert_eq!(calls.get(), 4);
        Ok(())
    }

    #[test]
    fn frozen_operands_preserve_weight_and_input_gradients() -> Result<()> {
        let dev = &Device::Cpu;
        let image = Tensor::arange(1f32, 17f32, dev)?.reshape((1, 1, 4, 4))?;
        let kernel = Tensor::arange(1f32, 10f32, dev)?.reshape((1, 1, 3, 3))?;
        let x = Var::from_tensor(&image)?;
        let k = Var::from_tensor(&kernel)?;
        let conv = |x: &Tensor, k: &Tensor| x.conv2d(k, 1, 1, 1, 1)?.sqr()?.mean_all()?.backward();
        let full = conv(&x, &k)?;
        let input = conv(&x, &kernel)?;
        let weight = conv(&image, &k)?;
        let compare = |a: &GradStore, b: &GradStore, var: &Var| -> Result<()> {
            let values = |g: &GradStore| g.get(var).unwrap().flatten_all()?.to_vec1::<f32>();
            assert_eq!(values(a)?, values(b)?);
            Ok(())
        };
        compare(&full, &input, &x)?;
        compare(&full, &weight, &k)?;
        let left = image.reshape((4, 4))?;
        let right = Tensor::arange(1f32, 9f32, dev)?.reshape((4, 2))?;
        let a = Var::from_tensor(&left)?;
        let b = Var::from_tensor(&right)?;
        let mat = |x: &Tensor, y: &Tensor| x.matmul(y)?.sqr()?.mean_all()?.backward();
        let full = mat(&a, &b)?;
        compare(&full, &mat(&a, &right)?, &a)?;
        compare(&full, &mat(&left, &b)?, &b)?;
        Ok(())
    }
}
