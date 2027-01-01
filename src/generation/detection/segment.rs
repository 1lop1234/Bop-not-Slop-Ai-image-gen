//! YOLOv8n-seg COCO instance segmentation. Only the pinned ONNX graph is
//! accepted. For each surviving detection, combine the 32 prototype maps,
//! undo letterboxing, and clip to its bounding box.
use super::{Target, class_ids, image_size};
use crate::{
    generation::installer::{SEGMENT, runtime_folder},
    tagger,
};
use anyhow::{Context, Result, ensure};
use image::{GrayImage, imageops::FilterType};
use ort::session::Session;
use std::{
    fs::File,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const SIDE: usize = 640;
const PROTO: usize = 160;
const CHANNELS: usize = 32;
const ANCHORS: usize = 8400;
const LABELS: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

struct Letterbox {
    source: (u32, u32),
    width: usize,
    height: usize,
    left: usize,
    top: usize,
}
impl Letterbox {
    fn new(source: (u32, u32)) -> Self {
        let scale = SIDE as f32 / source.0.max(source.1) as f32;
        let fit = |d: u32| ((d as f32 * scale).round() as usize).clamp(1, SIDE);
        let (width, height) = (fit(source.0), fit(source.1));
        Self {
            source,
            width,
            height,
            left: (SIDE - width) / 2,
            top: (SIDE - height) / 2,
        }
    }

    fn input(&self, image: &Path) -> Result<Vec<f32>> {
        let rgb = image::ImageReader::open(image)?
            .with_guessed_format()?
            .decode()?
            .into_rgb8();
        ensure!(
            rgb.dimensions() == self.source,
            "Source changed during detection"
        );
        let resized = image::imageops::resize(
            &rgb,
            self.width as u32,
            self.height as u32,
            FilterType::Triangle,
        );
        let mut input = vec![114. / 255.; 3 * SIDE * SIDE];
        for (x, y, pixel) in resized.enumerate_pixels() {
            let pos = (y as usize + self.top) * SIDE + x as usize + self.left;
            for (c, &v) in pixel.0.iter().enumerate() {
                input[c * SIDE * SIDE + pos] = f32::from(v) / 255.;
            }
        }
        Ok(input)
    }

    fn bounds(&self, [x, y, w, h]: [f32; 4]) -> [f32; 4] {
        let u = |p: f32| ((p - self.left as f32) / self.width as f32).clamp(0., 1.);
        let v = |p: f32| ((p - self.top as f32) / self.height as f32).clamp(0., 1.);
        [u(x - w / 2.), v(y - h / 2.), u(x + w / 2.), v(y + h / 2.)]
    }

    fn silhouette(&self, c: &Candidate, masks: &[f32], cancel: &AtomicBool) -> Result<GrayImage> {
        let mut logits = vec![0.; PROTO * PROTO];
        for (plane, weight) in masks.chunks_exact(PROTO * PROTO).zip(c.weights) {
            for (logit, value) in logits.iter_mut().zip(plane) {
                *logit += weight * value;
            }
        }
        let (w, h) = self.source;
        let [x0, y0, x1, y1] = c.bounds;
        // Bilinearly sample at source pixel centers. A sigmoid probability
        // above 0.5 is equivalent to a positive interpolated logit.
        let axis = |pixel: u32, dim: u32, extent: usize, pad: usize| {
            let value = ((pixel as f32 + 0.5) * extent as f32 / dim as f32 + pad as f32)
                * PROTO as f32
                / SIDE as f32
                - 0.5;
            let value = value.clamp(0., (PROTO - 1) as f32);
            let i = value as usize;
            (i, (i + 1).min(PROTO - 1), value - i as f32)
        };
        let mut mask = GrayImage::new(w, h);
        for y in (y0 * h as f32).floor() as u32..(y1 * h as f32).ceil() as u32 {
            ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
            let (ya, yb, fy) = axis(y, h, self.height, self.top);
            for x in (x0 * w as f32).floor() as u32..(x1 * w as f32).ceil() as u32 {
                let (xa, xb, fx) = axis(x, w, self.width, self.left);
                let row =
                    |j: usize| logits[j * PROTO + xa] * (1. - fx) + logits[j * PROTO + xb] * fx;
                if row(ya) * (1. - fy) + row(yb) * fy > 0. {
                    mask[(x, y)].0[0] = 255;
                }
            }
        }
        Ok(mask)
    }
}

#[derive(Clone)]
struct Candidate {
    bounds: [f32; 4],
    score: f32,
    class_id: u32,
    weights: [f32; CHANNELS],
}

fn overlap([x0, y0, x1, y1]: [f32; 4], [u0, v0, u1, v1]: [f32; 4]) -> f32 {
    let intersection = (x1.min(u1) - x0.max(u0)).max(0.) * (y1.min(v1) - y0.max(v0)).max(0.);
    intersection / ((x1 - x0) * (y1 - y0) + (u1 - u0) * (v1 - v0) - intersection)
}

fn candidates(space: &Letterbox, data: &[f32], confidence: f32, ids: &[u32]) -> Vec<Candidate> {
    let mut all = Vec::new();
    for i in 0..ANCHORS {
        let get = |k: usize| data[k * ANCHORS + i];
        let mut class_id = 0;
        let mut score = 0.;
        for k in 0..LABELS.len() {
            let prob = get(4 + k);
            if prob > score {
                score = prob;
                class_id = k as u32;
            }
        }
        if !(confidence..=1.).contains(&score) || (!ids.is_empty() && !ids.contains(&class_id)) {
            continue;
        }
        let bounds = space.bounds(std::array::from_fn(get));
        if bounds[0] < bounds[2] && bounds[1] < bounds[3] {
            all.push(Candidate {
                bounds,
                score,
                class_id,
                weights: std::array::from_fn(|k| get(4 + LABELS.len() + k)),
            });
        }
    }
    all.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut selected: Vec<Candidate> = Vec::new();
    for candidate in all {
        if selected.iter().any(|prev| {
            prev.class_id == candidate.class_id && overlap(prev.bounds, candidate.bounds) > 0.45
        }) {
            continue;
        }
        selected.push(candidate);
        if selected.len() == 32 {
            break;
        }
    }
    selected
}

pub(super) fn predict(
    model: &Path,
    image: &Path,
    confidence: f32,
    classes: &str,
    cancel: &AtomicBool,
) -> Result<Vec<Target>> {
    ensure!(
        tagger::SUPPORTED,
        "Person segmentation requires Windows x64 or Linux glibc x64"
    );
    let names = LABELS
        .iter()
        .enumerate()
        .map(|(i, &s)| (i as u32, s.to_owned()))
        .collect();
    let ids = if classes.trim().is_empty() {
        vec![0]
    } else {
        class_ids(classes, &names)?
    };
    let space = Letterbox::new(image_size(image)?);
    let mut graph = Vec::with_capacity(SEGMENT.1 as usize);
    ensure!(
        model.symlink_metadata()?.is_file(),
        "Select the installed YOLOv8n-seg detector"
    );
    tagger::transfer(File::open(model)?, &mut graph, SEGMENT, cancel, |_| {})
        .context("Select the verified Person detector from Setup")?;
    let folder = runtime_folder(model.parent().context("Missing detector folder")?);
    tagger::open_runtime(&folder, cancel)
        .context("Install the Person detector from Setup to restore ONNX Runtime")?;
    let threads =
        std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(1).clamp(1, 6));
    let mut session = Session::builder()?
        .with_intra_threads(threads)?
        .commit_from_memory(&graph)?;
    let input = space.input(image)?;
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let result = session.run(ort::inputs![ort::value::Tensor::from_array((
        [1usize, 3, SIDE, SIDE],
        input
    ))?])?;
    ensure!(result.len() == 2, "Expected two detector outputs");
    let (a, boxes) = result[0].try_extract_tensor::<f32>()?;
    let (b, masks) = result[1].try_extract_tensor::<f32>()?;
    ensure!(
        **a == [1, (4 + LABELS.len() + CHANNELS) as i64, ANCHORS as i64]
            && **b == [1, CHANNELS as i64, PROTO as i64, PROTO as i64],
        "Unexpected segmentation output {a:?} {b:?}"
    );
    let detected = candidates(&space, boxes, confidence, &ids);
    let pixels = u64::from(space.source.0) * u64::from(space.source.1);
    ensure!(
        pixels * detected.len() as u64 <= 256 * 1024 * 1024,
        "Too many masks for this resolution. Increase confidence or reduce image size."
    );
    let mut targets = vec![];
    for c in detected {
        let mask = space.silhouette(&c, masks, cancel)?;
        if mask.contains(&255) {
            targets.push(Target {
                bounds: c.bounds,
                score: c.score,
                class_id: c.class_id,
                mask: Some(mask),
            });
        }
    }
    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unverified_graph_before_runtime_loading() -> Result<()> {
        if !tagger::SUPPORTED {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let model = dir.path().join(SEGMENT.0);
        let image = dir.path().join("image.png");
        GrayImage::new(16, 16).save(&image)?;
        std::fs::write(&model, b"not the verified graph")?;
        let error = predict(&model, &image, 0.3, "", &AtomicBool::new(false)).unwrap_err();
        ensure!(
            format!("{error:#}").contains("integrity check"),
            "Unexpected error {error:#}"
        );
        Ok(())
    }

    #[test]
    fn projection_respects_padding_silhouette_and_bounds() -> Result<()> {
        let space = Letterbox::new((320, 160));
        let bounds = space.bounds([320., 320., 320., 160.]);
        assert_eq!(bounds, [0.25, 0.25, 0.75, 0.75]);
        let mut weights = [0.; CHANNELS];
        weights[0] = 1.;
        let c = Candidate {
            bounds,
            score: 0.8,
            class_id: 0,
            weights,
        };
        let mut masks = vec![0.; CHANNELS * PROTO * PROTO];
        for row in masks[..PROTO * PROTO].chunks_exact_mut(PROTO) {
            row[..PROTO / 2].fill(-1.);
            row[PROTO / 2..].fill(1.);
        }
        let mask = space.silhouette(&c, &masks, &AtomicBool::new(false))?;
        assert_eq!(mask.iter().filter(|&&v| v > 0).count(), 80 * 80);
        assert_eq!(mask[(120, 80)].0[0], 0);
        assert_eq!(mask[(160, 80)].0[0], 255);
        assert_eq!(mask[(241, 80)].0[0], 0);
        Ok(())
    }

    #[test]
    fn suppresses_overlaps_per_class_and_filters() {
        let space = Letterbox::new((640, 640));
        let mut data = vec![0.; (4 + LABELS.len() + CHANNELS) * ANCHORS];
        for i in 0..3 {
            for (k, v) in [320., 320., 160., 160.].into_iter().enumerate() {
                data[k * ANCHORS + i] = v;
            }
        }
        data[4 * ANCHORS] = 0.6;
        data[4 * ANCHORS + 1] = 0.8;
        data[5 * ANCHORS + 2] = 0.7;
        let people = candidates(&space, &data, 0.5, &[0]);
        assert_eq!(people.len(), 1);
        assert_eq!(people[0].score, 0.8);
        assert_eq!(candidates(&space, &data, 0.5, &[]).len(), 2);
        assert!(candidates(&space, &data, 0.9, &[]).is_empty());
    }

    #[test]
    #[ignore = "Requires BOP_PERSON with pinned runtime nearby and BOP_PORTRAIT"]
    fn real_person_segmentation() -> Result<()> {
        let model = std::env::var("BOP_PERSON")?;
        let image = std::env::var("BOP_PORTRAIT")?;
        let targets = predict(
            Path::new(&model),
            Path::new(&image),
            0.3,
            "",
            &AtomicBool::new(false),
        )?;
        let person = targets.first().context("Expected a person")?;
        assert_eq!(person.class_id, 0);
        let mask = person.mask.as_ref().context("Expected a silhouette")?;
        assert_eq!(mask.dimensions(), image_size(Path::new(&image))?);
        let [x0, y0, x1, y1] = person.bounds;
        let area = (x1 - x0) * (y1 - y0) * mask.len() as f32;
        let count = mask.iter().filter(|&&p| p > 0).count() as f32;
        ensure!(
            count > area * 0.1 && count < area * 0.99,
            "Missing silhouette in person mask"
        );
        Ok(())
    }
}
