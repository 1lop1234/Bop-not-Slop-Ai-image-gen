//! The CLI maps --eta to stochastic sampler noise. ADetailer's multiplier
//! instead scales the initial noise. Use the pinned DGL engine for that and
//! for ControlNet windows on the actual, strength-trimmed sigma schedule.
use super::{Generation, canny};
use crate::generation::{DetailPass, Prepared, weight};
use anyhow::{Context, Result};
use image::imageops::FilterType;
use std::{fs, path::Path, process::Command};

fn quoted(path: &Path) -> Result<String> {
    Ok(serde_json::to_string(&std::path::absolute(path)?)?)
}

fn guide(
    root: &Path,
    parent: &Generation,
    g: &Generation,
    p: &DetailPass,
    (x, y, w, h): (u32, u32, u32, u32),
) -> Result<String> {
    let (model, input, kind, amount) = if p.control == "Inherit" {
        let e = &parent.effects;
        (
            &e.control_model,
            &e.control_image,
            &e.control_type,
            e.control_strength,
        )
    } else {
        (
            &p.control_model,
            &p.control_image,
            &p.control_type,
            p.control_strength,
        )
    };
    let model = quoted(&super::safe_model(
        model.as_deref().context("Select a ControlNet model.")?,
    )?)?;
    let path = root.join("guide.png");
    if let Some(input) = input {
        super::image_size(input)?;
        let size = parent.effects.render_size(parent);
        image::open(input)?
            .resize_exact(size.0, size.1, FilterType::Triangle)
            .crop_imm(x, y, w, h)
            .resize_exact(g.width, g.height, FilterType::Triangle)
            .into_rgb8()
            .save(&path)?;
    } else {
        let crop = image::open(g.init.as_ref().context("No crop")?)?;
        if kind == "canny" {
            canny::edges(&crop.to_luma8()).save(&path)?;
        } else {
            crop.into_rgb8().save(&path)?;
        }
    }
    // Standalone ControlNet files can lack family metadata. Match the
    // selected checkpoint instead, including pass-specific overrides.
    let family = crate::catalog::scan(&g.model)?
        .into_iter()
        .next()
        .map(|m| m.family)
        .unwrap_or_default();
    let family = match family.as_str() {
        "SDXL" | "SDXL 1.0" | "Pony" | "Illustrious" | "NoobAI" => "sdxl",
        "SD 1.5" => "sd1",
        _ if parent.effects.control_family.starts_with("SDXL") => "sdxl",
        _ => "sd1",
    };
    let kind = serde_json::to_string(kind)?;
    let start = p.control_start;
    let end = p.control_end;
    Ok(format!(
        r#"
    net = controlnet::load({model}, family = "{family}")
    hint = image::to_f32(image::load("guide.png"), channels = 3)
    count = tensor::shape(sigmas)[0] - 1
    hi = sigmas[math::floor(count * {start})]
    lo = sigmas[math::ceil(count * {end}) - 1]
    a = controlnet::apply(positive, net, hint, strength = {amount}, start_sigma = hi, end_sigma = lo, type = {kind})
    b = controlnet::apply(negative, net, hint, strength = {amount}, start_sigma = hi, end_sigma = lo, type = {kind})
    guided = cfg(predictor(model, a), predictor(model, b), scale = scale)"#
    ))
}

pub(super) fn configure(
    prepared: &mut Prepared,
    exe: &Path,
    parent: &Generation,
    g: &Generation,
    p: &DetailPass,
    rect: (u32, u32, u32, u32),
    previews: bool,
) -> Result<()> {
    let root = prepared.work.path();
    let checkpoint = quoted(&weight(&g.model)?)?;
    let vae = quoted(&weight(g.vae.as_ref().unwrap_or(&g.model))?)?;
    let init = quoted(g.init.as_ref().context("No input crop")?)?;
    let mask = quoted(g.mask.as_ref().context("No mask")?)?;
    let mut modules = String::new();
    for (key, path) in [
        ("clip_l_path", &g.clip_l),
        ("clip_g_path", &g.clip_g),
        ("t5_path", &g.t5xxl),
    ] {
        if let Some(path) = path {
            modules += &format!(", {key} = {}", quoted(&weight(path)?)?);
        }
    }
    let mut files = vec![];
    let mut strengths = vec![];
    for (i, lora) in g.loras.iter().enumerate().filter(|(_, l)| l.weight != 0.) {
        let ext = lora
            .path
            .extension()
            .and_then(|e| e.to_str())
            .context("Missing adapter extension")?;
        files.push(format!("adapter-{i}.{ext}"));
        strengths.push(lora.weight);
    }
    let files = serde_json::to_string(&files)?;
    let strengths = serde_json::to_string(&strengths)?;
    let prompt = serde_json::to_string(&g.prompt)?;
    let negative = serde_json::to_string(&g.negative)?;
    let (width, height, steps, seed, cfg, strength) =
        (g.width, g.height, g.steps, g.seed, g.cfg, g.strength);
    let method = if g.sampler == "auto" {
        "euler"
    } else {
        &g.sampler
    };
    let scheduler = if g.scheduler == "auto" {
        "discrete"
    } else {
        &g.scheduler
    };
    let noise = if p.use_noise { p.noise } else { 1. };
    let tile = if g.low_memory {
        ", tiling = tiling()"
    } else {
        ""
    };
    let observer = if previews {
        ", observer = preview()"
    } else {
        ""
    };
    let control = if p.control == "None" {
        "    guided = base_cfg".to_owned()
    } else {
        guide(root, parent, g, p, rect)?
    };
    // All strings are JSON-escaped. The method and schedule come from the
    // generation validator's closed lists. The program lives in the job's
    // private folder, with downloads explicitly disabled.
    let program = format!(
        r#"fn main() {{
    adapters = load_loras({files})
    model = apply_loras(load_unet({checkpoint}), adapters, weights = {strengths})
    text = apply_loras(load_text_encoder({checkpoint}{modules}), adapters, weights = {strengths}, require_match = false)
    vae = load_vae({vae}, family_from = {checkpoint})
    pixels = image::to_f32(image::load({init}), channels = 3)
    base = vae_to_unet_latents(vae, vae_encode(vae, pixels, rng = make_rng("cuda", seed = {seed}){tile}))
    size = tensor::shape(base)
    gray = tensor::grayscale(image::load({mask}), axis = 0)
    reduced = tensor::interpolate(image::to_f32(gray), size = [size[0], size[1]], mode = "nearest")
    region = tensor::broadcast_to(reduced, [size[0], size[1], 1, size[3]])
    positive = encode_prompt(text, {prompt}, width = {width}, height = {height})
    negative = encode_prompt(text, {negative}, width = {width}, height = {height})
    scale = {cfg}
    base_cfg = cfg(predictor(model, positive), predictor(model, negative), scale = scale)
    full = make_sigmas(base_cfg, latent = base, scheduler = "{scheduler}", steps = {steps})
    n = tensor::numel(full) - 1
    begin = n - math::min(n, math::floor(n * {strength}) + 1)
    sigmas = full[begin:]
{control}
    rng = make_rng("cuda", seed = {seed})
    noise = tensor::mul(tensor::randn_like(base, rng = rng), {noise})
    initial = add_noise(guided, base, noise, sigma = sigmas[0])
    out = sample(initial, sigmas, predict = guided, base = base, denoise_mask = region, rng = rng, method = "{method}"{observer})
    result = image::save("result.png", vae_decode(vae, unet_to_vae_latents(vae, out){tile}))
    return {{saved = result}}
}}"#
    );
    fs::write(root.join("detail.dgl"), program)?;
    let mut cmd = Command::new(std::path::absolute(exe)?);
    cmd.current_dir(root).args([
        "-M",
        "dgl",
        "--script",
        "detail.dgl",
        "--autodl",
        "off",
        "--disable-image-metadata",
        "--mmap",
    ]);
    if g.backend != "auto" {
        cmd.arg("--backend").arg(&g.backend);
    }
    if g.threads > 0 {
        cmd.arg("--threads").arg(g.threads.to_string());
    }
    if g.vram_gb > 0 {
        cmd.arg("--max-vram").arg(g.vram_gb.to_string());
    }
    prepared.command = cmd;
    Ok(())
}
