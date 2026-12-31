//! Lightweight local quality checks. A perceptual match is a review suggestion.
//! Never reject an image, discard a model or change the dataset automatically.
use super::{Dataset, Goal, Training};
use anyhow::{Result, ensure};
use image::{ImageReader, imageops::FilterType};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Default)]
pub struct Review {
    pub similar: Vec<(PathBuf, PathBuf)>,
    pub soft: Vec<PathBuf>,
    pub problems: Vec<String>,
    pub inspected: usize,
}

struct Sketch {
    bits: u64,
    color: [u8; 3],
    detail: f32,
}

fn sketch(path: &Path) -> Result<Sketch> {
    ensure!(path.symlink_metadata()?.is_file(), "Not a regular file");
    let mut r = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(256 * 1024 * 1024);
    r.limits(limits);
    let d = r.into_decoder()?;
    use image::ImageDecoder;
    let mut d = d;
    let (w, h) = d.dimensions();
    ensure!(u64::from(w) * u64::from(h) <= 48_000_000, "Image too large");
    let rotation = d.orientation()?;
    let mut image = image::DynamicImage::from_decoder(d)?;
    image.apply_orientation(rotation);
    let tile = image.thumbnail_exact(80, 80);
    let diff = tile.resize_exact(9, 8, FilterType::Triangle).to_luma8();
    let mut bits = 0;
    for y in 0..8 {
        for x in 0..8 {
            bits = (bits << 1) | u64::from(diff[(x + 1, y)][0] > diff[(x, y)][0]);
        }
    }
    let color = tile.thumbnail_exact(1, 1).to_rgb8()[(0, 0)].0;
    let l = tile.to_luma8();
    let mut detail = 0.;
    for y in 1..79 {
        for x in 1..79 {
            let at = |a, b| f32::from(l[(a, b)][0]);
            detail +=
                (4. * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1)).abs();
        }
    }
    Ok(Sketch {
        bits,
        color,
        detail: detail / (78. * 78.),
    })
}

fn similar(a: &Sketch, b: &Sketch) -> bool {
    (a.bits ^ b.bits).count_ones() <= 4
        && a.color
            .iter()
            .zip(b.color)
            .all(|(&x, y)| x.abs_diff(y) <= 16)
}

fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

pub fn inspect(data: &Dataset, t: &Training) -> Review {
    let mut out = Review::default();
    let mut bands: HashMap<(usize, u16), Vec<usize>> = HashMap::new();
    let mut known: Vec<(PathBuf, Sketch)> = Vec::new();
    let mut descriptions = HashSet::new();
    let mut views = HashSet::new();
    let mut included = 0;
    let mut crop_loss = 0;
    for sample in &data.samples {
        let p = &sample.path;
        if t.excluded.contains(p) {
            continue;
        }
        included += 1;
        if let Some(text) = t.description(sample) {
            let text = text.to_lowercase();
            for phrase in [
                "profile",
                "side view",
                "front view",
                "from behind",
                "from above",
                "close-up",
                "full body",
                "wide shot",
                "from below",
                "three quarter",
            ] {
                if text.contains(phrase) {
                    views.insert(phrase);
                }
            }
            descriptions.insert(text);
        }
        let [_, _, w, h] = t.frame(sample.width, sample.height, [0.5; 2]);
        if u64::from(w) * u64::from(h) * 4 < u64::from(sample.width) * u64::from(sample.height) * 3
        {
            crop_loss += 1;
        }
        let Ok(current) = sketch(p) else {
            if out.problems.len() < 10 {
                out.problems.push(format!("Could not analyze {}", name(p)));
            }
            continue;
        };
        if current.detail < 2.0 {
            out.soft.push(p.clone());
        }
        // At most four differing bits leaves one of five disjoint bands
        // untouched. Bound each candidate list even on solid-color datasets.
        let keys = [0, 1, 2, 3, 4].map(|i| (i, ((current.bits >> (i * 13)) & 8191) as u16));
        if let Some(id) = keys
            .iter()
            .filter_map(|k| bands.get(k))
            .flatten()
            .find(|&&id| similar(&current, &known[id].1))
        {
            out.similar.push((known[*id].0.clone(), p.clone()));
        }
        for key in keys {
            let v = bands.entry(key).or_default();
            if v.len() < 64 {
                v.push(known.len());
            }
        }
        known.push((p.clone(), current));
    }
    out.inspected = known.len();
    if crop_loss > 0 {
        out.problems.push(format!(
            "{crop_loss} crops remove over a quarter of the image. Review framing."
        ));
    }
    let advice = match t.goal {
        Goal::Character if views.len() < 2 => Some(
            "Few viewpoints are named. Check profile and full body coverage, outfits and expressions.",
        ),
        Goal::Object if views.len() < 2 => {
            Some("Check front, side and close-up examples. Keep the entire silhouette in frame.")
        }
        Goal::Concept if crop_loss > 0 => {
            Some("Check that both ends of the interaction survive each crop.")
        }
        Goal::Style if descriptions.len() * 2 < included => Some(
            "Many captions are missing or repeated. Describe a wider range of subjects and settings.",
        ),
        _ => None,
    };
    if let Some(s) = advice {
        out.problems.push(s.into());
    }
    out
}

/// Conservative copy warning, never a quality score or a stop decision.
pub fn copy_batch(outputs: &[(u64, PathBuf)], data: &Dataset, t: &Training) -> Vec<(u64, String)> {
    let mut candidates = outputs
        .iter()
        .filter_map(|(id, p)| Some((*id, sketch(p).ok()?)))
        .collect::<Vec<_>>();
    let mut results = vec![];
    for sample in &data.samples {
        if candidates.is_empty() {
            break;
        }
        if t.excluded.contains(&sample.path) {
            continue;
        }
        if let Ok(original) = sketch(&sample.path) {
            candidates.retain(|(id, candidate)| {
                if !similar(candidate, &original) {
                    return true;
                }
                results.push((
                    *id,
                    format!(
                        "Resembles {}. Check for overfitting against an earlier step.",
                        name(&sample.path)
                    ),
                ));
                false
            });
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finds_resized_copy_skips_exclusions_and_is_advisory() -> Result<()> {
        let d = tempfile::tempdir()?;
        for size in [128, 256] {
            image::RgbImage::from_fn(size, size, |x, y| {
                image::Rgb([((x + y) * 100 / size) as u8, 30, 50])
            })
            .save(d.path().join(format!("{size}.png")))?;
        }
        image::RgbImage::from_pixel(240, 128, image::Rgb([255u8; 3]))
            .save(d.path().join("blank.png"))?;
        let data = super::super::inspect(d.path())?;
        let mut settings = Training::default();
        let r = inspect(&data, &settings);
        assert_eq!(r.similar.len(), 1);
        assert!(!r.soft.is_empty() && !r.problems.is_empty());
        let copy = d.path().join("256.png");
        settings.excluded.insert(copy.clone());
        assert!(inspect(&data, &settings).similar.is_empty());
        assert!(copy_batch(&[(42, copy)], &data, &settings).len() == 1);
        assert_eq!(data.samples.len(), 3);
        Ok(())
    }
}
