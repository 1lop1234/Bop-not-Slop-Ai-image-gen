//! Map original CompVis/OpenCLIP tensor names to the keys read by Plakat 7.21.0.
//! A plan contains file ranges only. Never deserialize pickle or run model code.
use anyhow::{Result, bail, ensure};
use safetensors::{
    Dtype,
    tensor::{Metadata, TensorInfo},
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(super) struct Slice {
    pub info: TensorInfo,
    pub transpose: bool,
}
pub(super) type Component = BTreeMap<String, Slice>;

#[derive(Debug, Default)]
pub(super) struct Layout {
    pub unet: Component,
    pub vae: Component,
    pub clip: Component,
    pub second: Component,
}

fn add(dest: &mut Component, name: String, info: TensorInfo, transpose: bool) -> Result<()> {
    ensure!(
        matches!(info.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32),
        "Use a full precision, FP16 or BF16 checkpoint for training"
    );
    ensure!(
        dest.insert(name, Slice { info, transpose }).is_none(),
        "Duplicate checkpoint weights"
    );
    Ok(())
}

fn resnet(name: &str) -> String {
    name.replace("in_layers.0.", "norm1.")
        .replace("in_layers.2.", "conv1.")
        .replace("out_layers.0.", "norm2.")
        .replace("out_layers.3.", "conv2.")
        .replace("emb_layers.1.", "time_emb_proj.")
        .replace("skip_connection.", "conv_shortcut.")
}

fn unet(name: &str) -> Result<String> {
    for (from, to) in [
        ("time_embed.0.", "time_embedding.linear_1."),
        ("time_embed.2.", "time_embedding.linear_2."),
        ("label_emb.0.0.", "add_embedding.linear_1."),
        ("label_emb.0.2.", "add_embedding.linear_2."),
        ("input_blocks.0.0.", "conv_in."),
        ("out.0.", "conv_norm_out."),
        ("out.2.", "conv_out."),
        ("middle_block.0.", "mid_block.resnets.0."),
        ("middle_block.1.", "mid_block.attentions.0."),
        ("middle_block.2.", "mid_block.resnets.1."),
    ] {
        if let Some(rest) = name.strip_prefix(from) {
            return Ok(format!("{to}{}", resnet(rest)));
        }
    }
    let mut parts = name.splitn(4, '.');
    let block = parts.next().unwrap_or_default();
    let index = parts.next().unwrap_or_default().parse::<u32>()?;
    let child = parts.next().unwrap_or_default();
    let rest = parts.next().unwrap_or_default();
    let (group, i) = match block {
        "input_blocks" if index > 0 => ("down_blocks", index - 1),
        "output_blocks" => ("up_blocks", index),
        _ => bail!("Unsupported UNet block"),
    };
    let section = match child {
        "0" if rest.starts_with("op.") => format!("downsamplers.0.conv.{}", &rest[3..]),
        "0" => format!("resnets.{}.{}", i % 3, resnet(rest)),
        "1" | "2" if rest.starts_with("conv.") => format!("upsamplers.0.{rest}"),
        "1" => format!("attentions.{}.{rest}", i % 3),
        _ => bail!("Unsupported UNet layer"),
    };
    Ok(format!("{group}.{}.{section}", i / 3))
}

fn vae(name: &str, info: &mut TensorInfo) -> String {
    let mut name = name
        .replace(".norm_out.", ".conv_norm_out.")
        .replace(".mid.block_1.", ".mid_block.resnets.0.")
        .replace(".mid.block_2.", ".mid_block.resnets.1.")
        .replace(".nin_shortcut.", ".conv_shortcut.");
    if name.contains(".mid.attn_1.") {
        if info.shape.len() == 4 && info.shape[2..] == [1, 1] {
            info.shape.truncate(2);
        }
        name = name
            .replace(".mid.attn_1.", ".mid_block.attentions.0.")
            .replace(".norm.", ".group_norm.")
            .replace(".q.", ".to_q.")
            .replace(".k.", ".to_k.")
            .replace(".v.", ".to_v.")
            .replace(".proj_out.", ".to_out.0.");
    }
    for i in 0..4 {
        name = name
            .replace(
                &format!("encoder.down.{i}."),
                &format!("encoder.down_blocks.{i}."),
            )
            .replace(
                &format!("decoder.up.{i}."),
                &format!("decoder.up_blocks.{}.", 3 - i),
            );
    }
    name.replace(".block.", ".resnets.")
        .replace(".downsample.", ".downsamplers.0.")
        .replace(".upsample.", ".upsamplers.0.")
}

fn open_clip(dest: &mut Component, name: &str, info: &TensorInfo, xl: bool) -> Result<()> {
    let target = match name {
        "logit_scale" => return Ok(()),
        "text_projection" if !xl => return Ok(()),
        "text_projection" => return add(dest, "text_projection.weight".into(), info.clone(), true),
        "positional_embedding" => "embeddings.position_embedding.weight".into(),
        "token_embedding.weight" => "embeddings.token_embedding.weight".into(),
        _ if name.starts_with("ln_final.") => name.replace("ln_final.", "final_layer_norm."),
        // SD 2.1 uses the penultimate hidden layer of OpenCLIP-H.
        _ if !xl && name.starts_with("transformer.resblocks.23.") => return Ok(()),
        _ => name
            .replace("transformer.resblocks.", "encoder.layers.")
            .replace(".ln_1.", ".layer_norm1.")
            .replace(".ln_2.", ".layer_norm2.")
            .replace(".mlp.c_fc.", ".mlp.fc1.")
            .replace(".mlp.c_proj.", ".mlp.fc2.")
            .replace(".attn.", ".self_attn."),
    };
    if let Some((layer, suffix)) = target.split_once("in_proj_") {
        let (start, end) = info.data_offsets;
        ensure!(
            !info.shape.is_empty()
                && info.shape[0].is_multiple_of(3)
                && (end - start).is_multiple_of(3),
            "Invalid OpenCLIP attention weights"
        );
        let bytes = (end - start) / 3;
        for (i, side) in ["q", "k", "v"].iter().enumerate() {
            let mut part = info.clone();
            part.shape[0] /= 3;
            part.data_offsets = (start + i * bytes, start + (i + 1) * bytes);
            add(
                dest,
                format!("text_model.{layer}{side}_proj.{suffix}"),
                part,
                false,
            )?;
        }
        Ok(())
    } else {
        add(dest, format!("text_model.{target}"), info.clone(), false)
    }
}

// SHA-256 of sorted "key:dim,dim,...\n" lines, independent of tensor contents,
// precision and serialization order. Source revisions are in docs/TRAINING.md.
const VAE: &str = "d446dc3b87d3305b08178ca47b14d68c7f844b52d56c6d8a613efc58d402df6d";
const CLIP_L: &str = "3a6a96cb454445b7d33d29d4b53e344931212c3266d7e6b209e471a2e5055dfe";
const CLIP_G: &str = "29052c99d69ffe30ee9d95ce21de2452daae788a53d07667e947b20bb54988d5";
const CLIP_H: &str = "a3423cfd177a2e82a6f0ebe5ce66eb77679c696e8eb9ce451f2e5f2f94f6251f";
const SD15: &str = "c27d8723306c4220ef9905ffcc0492032b37a557b820468093e46198f947e25a";
const SD21: &str = "49fa15b170e84cacaecbe67cc859fac0f7e3b647e15befb551f9f4cd3546aae4";
const SDXL: &str = "9ddc4fa18ebe73197aa3db9c5eac41df6dcffadf96b562902b59c06d2528b072";

fn require(component: &Component, expected: &str, label: &str) -> Result<()> {
    let mut sha = Sha256::new();
    for (name, slice) in component {
        sha.update(name.as_bytes());
        sha.update(b":");
        for (i, n) in slice.info.shape.iter().enumerate() {
            if i > 0 {
                sha.update(b",");
            }
            sha.update(n.to_string().as_bytes());
        }
        sha.update(b"\n");
    }
    ensure!(
        format!("{:x}", sha.finalize()) == expected,
        "Incomplete or incompatible {label}. Choose a complete checkpoint matching the training family."
    );
    Ok(())
}

impl Layout {
    pub fn plan(meta: &Metadata, family: &str) -> Result<Self> {
        let mut out = Self::default();
        let (unet_hash, text_hash) = match family {
            "sd15" => (SD15, CLIP_L),
            "sd21" => (SD21, CLIP_H),
            "sdxl" => (SDXL, CLIP_L),
            _ => bail!("Unsupported training family"),
        };
        let metadata = meta.metadata().as_ref();
        if let Some(arch) = metadata.and_then(|m| m.get("modelspec.architecture")) {
            let arch = arch.to_ascii_lowercase();
            ensure!(
                ![
                    "refiner",
                    "inpaint",
                    "turbo",
                    "lightning",
                    "lcm",
                    "distilled"
                ]
                .iter()
                .any(|tag| arch.contains(tag)),
                "Unsupported checkpoint variant. Choose a standard training architecture."
            );
        }
        let prediction = metadata.and_then(|m| m.get("modelspec.prediction_type"));
        if let Some(value) = prediction {
            let v = match value.to_ascii_lowercase().as_str() {
                "epsilon" | "eps" => false,
                "v" | "v_prediction" | "v-prediction" => true,
                _ => bail!("Unsupported checkpoint prediction type"),
            };
            ensure!(
                v == (family == "sd21"),
                "Prediction type does not match the training family"
            );
        }
        for (key, info) in meta.tensors() {
            if let Some(name) = key.strip_prefix("model.diffusion_model.") {
                add(&mut out.unet, unet(name)?, info.clone(), false)?;
            } else if let Some(name) = key.strip_prefix("first_stage_model.") {
                let mut part = info.clone();
                let target = vae(name, &mut part);
                add(&mut out.vae, target, part, false)?;
            } else if let Some(name) = key
                .strip_prefix("cond_stage_model.transformer.")
                .filter(|_| family == "sd15")
                .or_else(|| {
                    key.strip_prefix("conditioner.embedders.0.transformer.")
                        .filter(|_| family == "sdxl")
                })
            {
                if name != "text_model.embeddings.position_ids" {
                    add(&mut out.clip, name.into(), info.clone(), false)?;
                }
            } else if let Some(name) = key
                .strip_prefix("conditioner.embedders.1.model.")
                .filter(|_| family == "sdxl")
            {
                open_clip(&mut out.second, name, info, true)?;
            } else if let Some(name) = key
                .strip_prefix("cond_stage_model.model.")
                .filter(|_| family == "sd21")
            {
                open_clip(&mut out.clip, name, info, false)?;
            } else if key.starts_with("v_pred") || key.starts_with("ztsnr") {
                ensure!(
                    family == "sd21" && !key.starts_with("ztsnr"),
                    "Unsupported prediction schedule"
                );
            }
        }
        require(&out.unet, unet_hash, "UNet")?;
        require(&out.vae, VAE, "VAE")?;
        require(&out.clip, text_hash, "text encoder")?;
        if family == "sdxl" {
            require(&out.second, CLIP_G, "second text encoder")?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openclip_has_three_disjoint_projections_in_qkv_order() -> Result<()> {
        let mut c = Component::new();
        let mut info = TensorInfo {
            shape: vec![6, 2],
            dtype: Dtype::F16,
            data_offsets: (4, 28),
        };
        let key = "transformer.resblocks.8.attn.in_proj_weight";
        open_clip(&mut c, key, &info, true)?;
        assert_eq!(c.len(), 3);
        for (i, letter) in ["q", "k", "v"].iter().enumerate() {
            let name = format!("text_model.encoder.layers.8.self_attn.{letter}_proj.weight");
            assert_eq!(c[&name].info.shape, [2, 2]);
            assert_eq!(c[&name].info.data_offsets, (4 + i * 8, 12 + i * 8));
        }
        info.shape[0] = 5;
        assert!(open_clip(&mut Component::new(), key, &info, true).is_err());
        Ok(())
    }

    #[test]
    fn maps_downsample_upsample_and_vae_attention() -> Result<()> {
        assert_eq!(
            unet("input_blocks.3.0.op.bias")?,
            "down_blocks.0.downsamplers.0.conv.bias"
        );
        assert_eq!(
            unet("output_blocks.5.2.conv.weight")?,
            "up_blocks.1.upsamplers.0.conv.weight"
        );
        let mut info = TensorInfo {
            dtype: Dtype::F16,
            shape: vec![2, 2, 1, 1],
            data_offsets: (0, 8),
        };
        assert_eq!(
            vae("encoder.mid.attn_1.q.weight", &mut info),
            "encoder.mid_block.attentions.0.to_q.weight"
        );
        assert_eq!(info.shape, [2, 2]);
        assert_eq!(
            vae("decoder.up.3.block.2.nin_shortcut.weight", &mut info),
            "decoder.up_blocks.0.resnets.2.conv_shortcut.weight"
        );
        Ok(())
    }

    #[test]
    fn distilled_or_specialized_architectures_are_rejected() -> Result<()> {
        for arch in [
            "sdxl-turbo",
            "sdxl-refiner",
            "sdxl-lightning",
            "sd-v1-inpainting",
        ] {
            let meta = Metadata::new(
                Some([("modelspec.architecture".into(), arch.into())].into()),
                vec![],
            )?;
            let err = Layout::plan(&meta, "sdxl").unwrap_err();
            assert!(err.to_string().contains("variant"));
        }
        Ok(())
    }

    #[test]
    fn incompatible_prediction_types_fail_before_component_selection() -> Result<()> {
        for (family, pred) in [
            ("sdxl", "v_prediction"),
            ("sd15", "v"),
            ("sd21", "epsilon"),
            ("sd21", "v_prediction_edm"),
        ] {
            let meta = Metadata::new(
                Some([("modelspec.prediction_type".into(), pred.into())].into()),
                vec![],
            )?;
            let err = Layout::plan(&meta, family).unwrap_err();
            assert!(err.to_string().to_lowercase().contains("prediction"));
        }
        Ok(())
    }
}
