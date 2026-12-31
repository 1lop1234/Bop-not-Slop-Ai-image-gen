//! Local SDXL character conditioning. Only the two precomputed projections
//! are consumed. Users cannot supply a renderer script in a profile.
use super::{Generation, Prepared, weight};
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors, tensor::Metadata};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::TempDir;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Character {
    pub profile: PathBuf,
    pub adapter: PathBuf,
    pub strength: f32,
}

impl Default for Character {
    fn default() -> Self {
        Self {
            profile: PathBuf::new(),
            adapter: PathBuf::new(),
            strength: 0.65,
        }
    }
}

fn header(path: &Path) -> Result<Metadata> {
    ensure!(
        path.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("safetensors")),
        "Use a SafeTensors file for character rendering"
    );
    let mut f = fs::File::open(path)?;
    let len = f.metadata()?.len();
    crate::catalog::tensor_header(&mut f, len)
}

fn verify_weights(base: &Path, adapter: &Path) -> Result<()> {
    let h = header(base)?;
    let tensors = h.tensors();
    let has = |prefix: &str| tensors.keys().any(|key| key.starts_with(prefix));
    ensure!(
        has("conditioner.embedders.0.")
            && has("conditioner.embedders.1.")
            && has("first_stage_model.decoder.")
            && tensors
                .get("model.diffusion_model.input_blocks.0.0.weight")
                .is_some_and(|i| i.shape == [320, 4, 3, 3])
            && !has("v_pred")
            && !has("ztsnr")
            && !h
                .metadata()
                .as_ref()
                .and_then(|m| m.get("modelspec.prediction_type"))
                .is_some_and(|s| s.to_ascii_lowercase().starts_with('v')),
        "Choose a complete SDXL noise prediction checkpoint for this profile"
    );
    let a = header(adapter)?;
    let weights = a.tensors();
    ensure!(
        classic_layout(|name| weights.get(name).map(|v| v.shape.as_slice())),
        "Choose IP-Adapter Classic SDXL ViT-H for this character"
    );
    Ok(())
}

// SDXL Classic has 70 paired attention processors. Reject incomplete and
// Plus/FaceID projections before the renderer loads the multi-GB checkpoint.
fn classic_layout<'a>(shape: impl Fn(&str) -> Option<&'a [usize]>) -> bool {
    shape("image_proj.proj.weight") == Some(&[8192, 1024])
        && shape("image_proj.proj.bias") == Some(&[8192])
        && shape("image_proj.norm.weight") == Some(&[2048])
        && shape("image_proj.norm.bias") == Some(&[2048])
        && (1..140).step_by(2).all(|i| {
            let channels = match i {
                1..=7 | 109..=119 => 640,
                _ => 1280,
            };
            ["k", "v"].into_iter().all(|side| {
                shape(&format!("ip_adapter.{i}.to_{side}_ip.weight")) == Some(&[channels, 2048])
            })
        })
}

fn stage_profile(path: &Path, work: &Path) -> Result<()> {
    const LIMIT: u64 = 128 * 1024;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .context("Open the character profile")?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= LIMIT as usize,
        "Character profile exceeds 128 KiB"
    );
    let (_, header) = SafeTensors::read_metadata(&bytes)?;
    ensure!(
        header
            .metadata()
            .as_ref()
            .and_then(|m| m.get("format"))
            .is_some_and(|f| f == "bno-character-v1"),
        "Choose a BNO character profile"
    );
    let values = SafeTensors::deserialize(&bytes)?;
    ensure!(values.len() == 2, "Expected two character projections");
    for name in ["positive", "negative"] {
        let t = values.tensor(name)?;
        ensure!(
            t.shape() == [1, 4, 2048] && t.dtype() == Dtype::F32,
            "Unexpected character projection dimensions"
        );
        ensure!(
            t.data()
                .chunks_exact(4)
                .all(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()).is_finite()),
            "Non-finite character projection"
        );
    }
    // Write the validated bytes, not a link back to a replaceable source.
    fs::write(work.join("character.safetensors"), bytes)?;
    Ok(())
}

impl Character {
    pub(super) fn validate(&self, g: &Generation) -> Result<()> {
        ensure!(
            !self.profile.as_os_str().is_empty(),
            "Choose a character profile"
        );
        ensure!(
            !self.adapter.as_os_str().is_empty(),
            "Select IP-Adapter Classic SDXL ViT-H for this character"
        );
        ensure!(
            (0.0..=1.0).contains(&self.strength),
            "Character strength must be between 0 and 1"
        );
        ensure!(
            !g.split_model
                && g.init.is_none()
                && g.mask.is_none()
                && !g.effects.enhanced()
                && g.vae.is_none()
                && g.clip_l.is_none()
                && g.clip_g.is_none()
                && g.llm.is_none()
                && g.t5xxl.is_none(),
            "Use a single SDXL checkpoint and disable image edits and refinement for Character reference"
        );
        ensure!(
            g.width.is_multiple_of(64) && g.height.is_multiple_of(64),
            "Character reference needs dimensions divisible by 64"
        );
        ensure!(
            matches!(g.cache.as_str(), "off" | "ucache" | "spectrum"),
            "Use a UNet cache or disable caching for character renders"
        );
        Ok(())
    }

    pub(super) fn prepare(
        &self,
        g: &Generation,
        executable: &Path,
        work: TempDir,
        output: PathBuf,
    ) -> Result<Prepared> {
        stage_profile(&self.profile, work.path())?;
        verify_weights(&g.model, &self.adapter)?;
        let program = script(g)?;
        fs::write(work.path().join("render.dgl"), program)?;
        let command = dgl_command(g, executable, work.path())?;
        Ok(Prepared {
            command,
            work,
            output,
            dimensions: (g.width, g.height),
            region: None,
        })
    }
}

fn dgl_command(g: &Generation, executable: &Path, work: &Path) -> Result<Command> {
    let mut command = Command::new(std::path::absolute(executable)?);
    command.current_dir(work).args([
        "-M",
        "dgl",
        "--script",
        "render.dgl",
        "--mmap",
        "--disable-image-metadata",
    ]);
    if g.threads > 0 {
        command.arg("--threads").arg(g.threads.to_string());
    }
    if g.backend != "auto" {
        command.arg("--backend").arg(&g.backend);
    }
    if g.vram_gb > 0 {
        command.arg("--max-vram").arg(g.vram_gb.to_string());
    }
    if g.low_memory {
        command.args(["--batched-cfg", "off"]);
    }
    Ok(command)
}

// The comparison control uses the same graph, skipping just the reference.
fn script(g: &Generation) -> Result<String> {
    let model = serde_json::to_string(&weight(&g.model)?)?;
    let (paths, weights): (Vec<_>, Vec<_>) = g
        .loras
        .iter()
        .filter(|l| l.weight != 0.)
        .map(|l| Ok((weight(&l.path)?, l.weight)))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let network = if paths.is_empty() {
        format!("unet = load_unet({model})\n    text = load_text_encoder({model})")
    } else {
        let names = serde_json::to_string(&paths)?;
        let weights = serde_json::to_string(&weights)?;
        format!(
            "loras = load_loras({names})\n    unet = apply_loras(load_unet({model}), loras, weights = {weights})\n    text = apply_loras(load_text_encoder({model}), loras, weights = {weights}, require_match = false)"
        )
    };
    let prompt = serde_json::to_string(&g.prompt)?;
    let negative = serde_json::to_string(&g.negative)?;
    let method = if g.sampler == "auto" {
        "dpm++2m"
    } else {
        &g.sampler
    };
    let scheduler = if g.scheduler == "auto" {
        "karras"
    } else {
        &g.scheduler
    };
    let cache = if g.cache == "off" {
        String::new()
    } else {
        format!(", cache = cache(mode = \"{}\")", g.cache)
    };
    let (w, h, scale, steps, seed) = (g.width, g.height, g.cfg, g.steps, g.seed);
    let conditioning = if let Some(ch) = &g.character {
        let adapter = serde_json::to_string(&weight(&ch.adapter)?)?;
        let strength = ch.strength;
        format!(
            r#"adapter = ip_adapter::load({adapter}, family = "sdxl")
    ref_pos = tensor::load("character.safetensors", name = "positive")
    ref_neg = tensor::load("character.safetensors", name = "negative")
    pos = ip_adapter::apply(encode_prompt(text, {prompt}, width = {w}, height = {h}), adapter, ref_pos, strength = {strength})
    neg = ip_adapter::apply(encode_prompt(text, {negative}, width = {w}, height = {h}), adapter, ref_neg, strength = {strength})"#
        )
    } else {
        format!(
            r#"pos = encode_prompt(text, {prompt}, width = {w}, height = {h})
    neg = encode_prompt(text, {negative}, width = {w}, height = {h})"#
        )
    };
    Ok(format!(
        r#"fn main() {{
    {network}
    vae = load_vae({model}, conv_scale = 0.03125)
    {conditioning}
    guided = cfg(predictor(unet, pos, prediction = "eps"), predictor(unet, neg, prediction = "eps"), scale = {scale})
    base = tensor::zeros(latent_shape(vae, width = {w}, height = {h}))
    sigmas = make_sigmas(guided, latent = base, scheduler = "{scheduler}", steps = {steps})
    rng = make_rng("cuda", seed = {seed})
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = "{method}", rng = rng{cache})
    image = vae_decode(vae, unet_to_vae_latents(vae, latent), tiling = tiling())
    return {{output_path = image::save("result.png", image)}}
}}
"#
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::Lora;

    fn demo() -> Generation {
        Generation {
            character: Some(Character {
                profile: "portrait.bno-character".into(),
                adapter: "classic.safetensors".into(),
                ..Default::default()
            }),
            prompt: "a portrait\n\"a quoted prompt\" \u{1f98a}".into(),
            ..Default::default()
        }
    }

    #[test]
    fn require_both_branches_of_every_adapter_layer() {
        let layout = |name: &str| -> Option<&'static [usize]> {
            match name {
                "image_proj.proj.weight" => Some(&[8192, 1024]),
                "image_proj.proj.bias" => Some(&[8192]),
                "image_proj.norm.weight" | "image_proj.norm.bias" => Some(&[2048]),
                _ => {
                    let i = name.split('.').nth(1)?.parse::<usize>().ok()?;
                    if [1, 3, 5, 7, 109, 111, 113, 115, 117, 119].contains(&i) {
                        Some(&[640, 2048])
                    } else {
                        Some(&[1280, 2048])
                    }
                }
            }
        };
        assert!(classic_layout(layout));
        for key in [
            "image_proj.norm.bias",
            "ip_adapter.5.to_k_ip.weight",
            "ip_adapter.139.to_v_ip.weight",
        ] {
            assert!(!classic_layout(|name| if name == key {
                None
            } else {
                layout(name)
            }));
        }
    }

    fn profile(value: f32) -> Result<Vec<u8>> {
        use safetensors::tensor::{TensorView, serialize};
        let data = value.to_le_bytes().repeat(8192);
        let view = TensorView::new(Dtype::F32, vec![1, 4, 2048], &data)?;
        Ok(serialize(
            [("positive", view.clone()), ("negative", view)],
            Some([("format".to_owned(), "bno-character-v1".to_owned())].into()),
        )?)
    }

    #[test]
    fn accepts_only_bounded_finite_projection_pairs() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("demo.bno-character");
        let example = profile(0.125)?;
        for invalid in [
            vec![0; 131073],
            profile(f32::NAN)?,
            example[..example.len() - 1].to_vec(),
            b"fn main() {}".to_vec(),
        ] {
            fs::write(&path, invalid)?;
            assert!(stage_profile(&path, temp.path()).is_err());
            assert!(!temp.path().join("character.safetensors").exists());
        }
        fs::write(&path, &example)?;
        stage_profile(&path, temp.path())?;
        fs::write(&path, b"later edits")?;
        assert_eq!(
            fs::read(temp.path().join("character.safetensors"))?,
            example
        );
        Ok(())
    }

    #[test]
    fn reference_rejects_unsupported_modes_and_clears_on_starter() -> Result<()> {
        let mut g = demo();
        g.validate()?;
        for value in [-0.1, 1.01, f32::NAN] {
            g.character.as_mut().unwrap().strength = value;
            assert!(g.validate().is_err());
        }
        let mut g = demo();
        g.character.as_mut().unwrap().adapter.clear();
        assert!(g.validate().is_err());
        for bad in [
            Generation {
                init: Some("init.png".into()),
                ..demo()
            },
            Generation {
                split_model: true,
                ..demo()
            },
            Generation {
                width: 520,
                ..demo()
            },
            Generation {
                cache: "cache-dit".into(),
                ..demo()
            },
        ] {
            assert!(bad.validate().is_err());
        }
        g.sdxs_defaults();
        assert!(g.character.is_none());
        Ok(())
    }

    fn fixture(tmp: &Path, with_lora: bool, with_reference: bool) -> Result<String> {
        let mut g = demo();
        g.model = tmp.join("model.safetensors");
        fs::write(&g.model, [])?;
        let c = g.character.as_mut().unwrap();
        c.adapter = tmp.join("my adapter.safetensors");
        fs::write(&c.adapter, [])?;
        if !with_reference {
            g.character = None;
        }
        g.cache = "ucache".into();
        if with_lora {
            let l = tmp.join("my lora.safetensors");
            fs::write(&l, [])?;
            g.loras.push(Lora {
                path: l,
                weight: 0.7,
            });
        }
        g.validate()?;
        script(&g)
    }

    #[test]
    fn prompt_is_one_literal_and_loras_are_optional() -> Result<()> {
        let t = tempfile::tempdir()?;
        for (with_lora, with_reference) in [(false, false), (false, true), (true, true)] {
            let s = fixture(t.path(), with_lora, with_reference)?;
            assert!(s.contains(&serde_json::to_string(&demo().prompt)?));
            assert_eq!(s.contains("apply_loras("), with_lora);
            assert_eq!(s.contains("ip_adapter::apply"), with_reference);
            assert!(!s.contains("portrait.bno-character"));
            assert!(!s.contains("load_vision_encoder"));
            assert!(s.contains("cache(mode = \"ucache\")"));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned renderer in BNO_SD_CLI"]
    fn check_character_script() -> Result<()> {
        let t = tempfile::tempdir()?;
        for (with_lora, with_reference) in [(false, false), (false, true), (true, true)] {
            fs::write(
                t.path().join("render.dgl"),
                fixture(t.path(), with_lora, with_reference)?,
            )?;
            let output = Command::new(std::env::var("BNO_SD_CLI")?)
                .current_dir(t.path())
                .args([
                    "-M",
                    "dgl",
                    "--script",
                    "render.dgl",
                    "--mmap",
                    "--disable-image-metadata",
                    "--check",
                ])
                .output()?;
            ensure!(
                output.status.success(),
                "{} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "checks local BNO_CHECKPOINT, BNO_ADAPTER, BNO_PROFILE and BNO_SD_CLI without sampling"]
    fn local_character_preflight() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let renderer = PathBuf::from(std::env::var("BNO_SD_CLI")?);
        let output = temp.path().join("image.png");
        let mut g = demo();
        g.model = std::env::var("BNO_CHECKPOINT")?.into();
        let c = g.character.as_mut().unwrap();
        c.adapter = std::env::var("BNO_ADAPTER")?.into();
        c.profile = std::env::var("BNO_PROFILE")?.into();
        let mut run = g.prepare(&renderer, &output)?;
        ensure!(
            run.command.arg("--check").status()?.success(),
            "Invalid graph"
        );
        assert!(!output.exists());
        let c = g.character.as_mut().unwrap();
        std::mem::swap(&mut c.adapter, &mut g.model);
        assert!(g.prepare(&renderer, &output).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned renderer, a local SDXL checkpoint, IP-Adapter and a profile"]
    fn local_character_render() -> Result<()> {
        let output = PathBuf::from(std::env::var("BNO_OUTPUT")?);
        let model = PathBuf::from(std::env::var("BNO_CHECKPOINT")?);
        let cli = PathBuf::from(std::env::var("BNO_SD_CLI")?);
        let g = Generation {
            model,
            prompt: std::env::var("BNO_PROMPT")?,
            negative: "lowres, bad anatomy, poorly drawn face, text, watermark, blurry, deformed"
                .into(),
            seed: 24821,
            backend: "cpu".into(),
            width: std::env::var("BNO_SIDE")?.parse()?,
            height: std::env::var("BNO_SIDE")?.parse()?,
            steps: std::env::var("BNO_STEPS")?.parse()?,
            threads: 4,
            cfg: 5.5,
            sampler: "dpm++2m".into(),
            scheduler: "ays".into(),
            character: std::env::var_os("BNO_PROFILE")
                .map(|p| -> Result<_> {
                    Ok(Character {
                        profile: p.into(),
                        adapter: std::env::var("BNO_ADAPTER")?.into(),
                        strength: std::env::var("BNO_REF_STRENGTH")?.parse()?,
                    })
                })
                .transpose()?,
            ..Default::default()
        };
        let mut p = g.prepare(&cli, &output)?;
        if g.character.is_none() {
            fs::write(p.work.path().join("render.dgl"), script(&g)?)?;
            p.command = dgl_command(&g, &cli, p.work.path())?;
        }
        ensure!(p.command.status()?.success(), "Renderer failed");
        p.finish()?;
        assert!(output.is_file());
        Ok(())
    }
}
