//! PNG recipes use a dedicated UTF-8 text chunk. Forge metadata is interpreted
//! as values only, resolving weights against an unambiguous local library entry.
use super::*;
use ::png::{
    Decoder, Limits,
    text_metadata::{EncodableTextChunk, ITXtChunk},
};
use std::io::BufReader;

const MAX: usize = 1024 * 1024;
const KEY: &str = "BNO recipe";
pub enum Imported {
    Native(Box<Recipe>),
    Forge(String),
}

impl Imported {
    pub fn read(path: &Path) -> Result<Option<Self>> {
        let f = std::fs::File::open(path)?;
        ensure!(
            f.metadata()?.len() <= 256 * 1024 * 1024,
            "PNG exceeds 256 MiB."
        );
        let mut decoder = Decoder::new(BufReader::new(f));
        decoder.set_limits(Limits { bytes: 8 * MAX });
        let mut reader = decoder.read_info()?;
        reader.finish()?;
        let info = reader.info();
        let mut params = None;
        for chunk in info
            .utf8_text
            .iter()
            .filter(|c| matches!(c.keyword.as_str(), KEY | "parameters"))
        {
            let mut chunk = chunk.clone();
            chunk.decompress_text_with_limit(MAX)?;
            let text = chunk.get_text()?;
            ensure!(text.len() <= MAX, "Recipe too large");
            if chunk.keyword == KEY {
                return Ok(Some(Self::Native(Box::new(serde_json::from_str(&text)?))));
            }
            params = Some(text);
        }
        if params.is_none()
            && let Some(c) = info
                .uncompressed_latin1_text
                .iter()
                .find(|c| c.keyword == "parameters")
        {
            params = Some(c.text.clone());
        }
        if params.is_none()
            && let Some(c) = info
                .compressed_latin1_text
                .iter()
                .find(|c| c.keyword == "parameters")
        {
            let mut chunk = c.clone();
            chunk.decompress_text_with_limit(MAX)?;
            params = Some(chunk.get_text()?);
        }
        if let Some(ref s) = params {
            ensure!(s.len() <= MAX, "Parameters too large");
        }
        Ok(params.map(Self::Forge))
    }
    pub fn resolve(&self, models: &[Model]) -> Result<(Generation, String)> {
        match self {
            Self::Native(r) => r.resolve(models),
            Self::Forge(text) => forge(text, models),
        }
    }
}

/// Copy the lossless image data unchanged. Private paths aren't included in
/// the recipe. Only the opt-in export action calls this method.
pub fn export(source: &Path, recipe: &Recipe) -> Result<Vec<u8>> {
    let text = serde_json::to_string(recipe)?;
    ensure!(text.len() <= MAX, "Recipe too large");
    let mut image = std::fs::read(source)?;
    ensure!(
        image.len() >= 45 && image.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"),
        "Expected a valid PNG output"
    );
    let mut chunk = vec![];
    ITXtChunk::new(KEY, text).encode(&mut chunk)?;
    image.splice(33..33, chunk);
    Ok(image)
}

fn resolve_name(
    models: &[Model],
    name: &str,
    kind: Kind,
    hash: Option<&str>,
) -> Result<Option<PathBuf>> {
    ensure!(
        !name.contains(['/', '\\', ':', '\0']) && name.len() < 512 && !name.is_empty(),
        "Invalid model name in PNG"
    );
    let mut matches = models.iter().filter(|m| m.kind == kind).filter_map(|m| {
        let path = m.path.as_ref()?;
        let matched = if let Some(hash) = hash {
            (8..=64).contains(&hash.len())
                && m.sha256
                    .to_ascii_lowercase()
                    .starts_with(&hash.to_ascii_lowercase())
        } else {
            path.file_stem()?.to_str()?.eq_ignore_ascii_case(name)
                || path.file_name()?.to_str()?.eq_ignore_ascii_case(name)
                || m.name.eq_ignore_ascii_case(name)
        };
        matched.then(|| path.clone())
    });
    let first = matches.next();
    Ok(if matches.next().is_some() {
        None
    } else {
        first
    })
}

fn forge(text: &str, models: &[Model]) -> Result<(Generation, String)> {
    let text = text.trim().replace("\r\n", "\n");
    let (body, fields) = text
        .rsplit_once("\nSteps: ")
        .context("Could not find Forge parameters.")?;
    let (prompt, negative) = body.split_once("\nNegative prompt: ").unwrap_or((body, ""));
    let fields = format!("Steps: {fields}");
    let field = |key: &str| {
        fields
            .split(", ")
            .filter_map(|s| s.split_once(": "))
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.trim())
    };
    let mut notes = vec![];
    let mut g = Generation {
        negative: negative.trim().into(),
        ..Default::default()
    };
    let mut rest = prompt;
    let mut adapter_count = 0;
    while let Some((prefix, tag)) = rest.split_once("<lora:") {
        adapter_count += 1;
        ensure!(adapter_count <= 32, "Too many adapters");
        let (tag, tail) = tag.split_once('>').context("Incomplete LoRA tag")?;
        let (name, strength) = tag.rsplit_once(':').context("Missing LoRA weight")?;
        let weight = strength.parse::<f32>()?;
        ensure!(
            weight.is_finite() && (-2.0..=2.0).contains(&weight),
            "Invalid LoRA strength"
        );
        if let Some(path) = resolve_name(models, name, Kind::Lora, None)? {
            g.loras.push(Lora { path, weight });
        } else {
            notes.push(format!("Select LoRA {name} ({weight})."));
        }
        g.prompt.push_str(prefix);
        rest = tail;
    }
    g.prompt.push_str(rest);
    g.prompt = g.prompt.trim().to_owned();
    if let Some(name) = field("Model") {
        if let Some(p) = resolve_name(models, name, Kind::Checkpoint, field("Model hash"))? {
            g.model = p;
        } else {
            notes.push(format!("Select checkpoint {name}."));
        }
    } else {
        notes.push("Select a checkpoint.".into());
    }
    g.steps = field("Steps").context("Missing steps")?.parse()?;
    if let Some(n) = field("CFG scale") {
        g.cfg = n.parse()?;
    }
    if let Some(n) = field("Seed") {
        g.seed = n.parse()?;
    }
    if let Some((a, b)) = field("Size").and_then(|s| s.split_once('x')) {
        g.width = a.parse()?;
        g.height = b.parse()?;
    }
    if let Some(s) = field("Sampler") {
        let s = s.to_ascii_lowercase();
        if s.ends_with(" karras") {
            g.scheduler = "karras".into();
        }
        let method = s.trim_end_matches(" karras").replace(' ', "_");
        g.sampler = match method.as_str() {
            "dpm++_2m" => "dpm++2m",
            "dpm++_2m_sde" => "dpm++2m_sde",
            "dpm++_2s_a" => "dpm++2s_a",
            s if generation::SAMPLERS.contains(&s) => s,
            _ => {
                notes.push("Review sampler.".into());
                "auto"
            }
        }
        .into();
    }
    if let Some(name) = field("Schedule type") {
        let key = name.to_lowercase().replace(' ', "_");
        if generation::SCHEDULERS.contains(&key.as_str()) {
            g.scheduler = key;
        } else {
            notes.push("Review scheduler.".into());
        }
    }
    g.validate()?;
    notes.push("Forge settings imported. Check defaults, extra passes and extensions.".into());
    Ok((g, notes.join(" ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn local(kind: Kind, path: &str) -> Model {
        let mut m = Model::default();
        m.kind = kind;
        m.path = Some(path.into());
        m
    }
    #[test]
    fn forge_safe_local_matches_and_gaps() -> Result<()> {
        let text = "ink <lora:pen:0.65>\nNegative prompt: gray\nSteps: 8, Sampler: DPM++ 2M Karras, CFG scale: 4.5, Seed: 456, Size: 512x640, Model: paper";
        let models = vec![
            local(Kind::Lora, "weights/pen.safetensors"),
            local(Kind::Checkpoint, "weights/paper.gguf"),
        ];
        let (g, _) = forge(text, &models)?;
        assert_eq!((g.width, g.height, g.seed), (512, 640, 456));
        assert_eq!(g.prompt, "ink");
        assert_eq!(g.negative, "gray");
        assert_eq!(g.scheduler, "karras");
        assert_eq!(g.sampler, "dpm++2m");
        assert_eq!(g.loras[0].weight, 0.65);
        assert_eq!(g.model, Path::new("weights/paper.gguf"));
        assert!(forge(text, &[])?.1.contains("Select LoRA"));
        let many = text.replace("<lora:pen:0.65>", &"<lora:missing:0.5>".repeat(33));
        assert!(forge(&many, &[]).is_err());
        assert!(forge(&text.replace("pen:", "../run:"), &models).is_err());
        assert!(forge(&text.replace("ink", "<image:bad>"), &models).is_err());
        Ok(())
    }
    #[test]
    fn portable_unicode_png_round_trip_preserves_pixels() -> Result<()> {
        let d = tempfile::tempdir()?;
        let p = d.path().join("a.png");
        image::RgbImage::new(8, 8).save(&p)?;
        assert!(Imported::read(&p)?.is_none());
        let g = Generation {
            model: "private/place/dream.safetensors".into(),
            prompt: "金色の雲".into(),
            ..Default::default()
        };
        let raw = export(&p, &Recipe::from_run(&g, &[])?)?;
        assert!(!String::from_utf8_lossy(&raw).contains("private"));
        let q = d.path().join("b.png");
        std::fs::write(&q, &raw)?;
        assert_eq!(image::open(&p)?, image::open(&q)?);
        let model = local(Kind::Checkpoint, "public/dream.safetensors");
        assert_eq!(
            Imported::read(&q)?.unwrap().resolve(&[model])?.0.prompt,
            g.prompt
        );
        Ok(())
    }
}
