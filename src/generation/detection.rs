//! Detection only. DGL outputs scored YOLO boxes, and the optional, verified
//! segmentation model produces object silhouettes in original image space.
mod segment;

use super::image_size;
use anyhow::{Context, Result, ensure};
use image::GrayImage;
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::Path,
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::TempDir;

#[derive(Debug, Clone)]
pub struct Target {
    /// Normalized left, top, right and bottom edges in the source image.
    pub bounds: [f32; 4],
    pub score: f32,
    pub class_id: u32,
    pub mask: Option<GrayImage>,
}

pub struct Detection {
    pub command: Command,
    dir: TempDir,
    size: (u32, u32),
}

pub fn detect_targets(
    executable: &Path,
    model: &Path,
    image: &Path,
    confidence: f32,
    classes: &str,
    cancel: &AtomicBool,
) -> Result<Vec<Target>> {
    detect_at_size(executable, model, image, confidence, classes, 640, cancel)
}

pub fn detect_at_size(
    executable: &Path,
    model: &Path,
    image: &Path,
    confidence: f32,
    classes: &str,
    input_size: u32,
    cancel: &AtomicBool,
) -> Result<Vec<Target>> {
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    ensure!(
        (0.01..=1.0).contains(&confidence),
        "Choose confidence between 1% and 100%"
    );
    ensure!(
        matches!(input_size, 640 | 1024),
        "Select 640 or 1024 px for detection"
    );
    if model
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
    {
        ensure!(
            input_size == 640,
            "Person segmentation needs 640 px detection. Turn off high resolution detection for this pass."
        );
        return segment::predict(model, image, confidence, classes, cancel);
    }
    let mut detection = detector_sized(executable, model, image, confidence, input_size)?;
    let labels = if classes.trim().is_empty() {
        BTreeMap::new()
    } else {
        names(model)?
    };
    let ids = class_ids(classes, &labels)?;
    crate::runtime::run(&mut detection.command, cancel, |_| None, &mut |_, _| {})?;
    let mut targets = detection.targets()?;
    targets.retain(|t| ids.is_empty() || ids.contains(&t.class_id));
    Ok(targets)
}

// The model exporter stores the original YOLO name dictionary as a JSON
// string in SafeTensors metadata. Only read the bounded header, never tensors.
fn names(path: &Path) -> Result<BTreeMap<u32, String>> {
    let mut file = fs::File::open(path)?;
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    ensure!(len <= 4 * 1024 * 1024, "Unexpected detector metadata size");
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    let header: serde_json::Value = serde_json::from_slice(&bytes)?;
    match header["__metadata__"]["yolov8.names"].as_str() {
        Some(names) => Ok(serde_json::from_str(names)?),
        None => Ok(BTreeMap::new()),
    }
}

fn class_ids(classes: &str, names: &BTreeMap<u32, String>) -> Result<Vec<u32>> {
    ensure!(classes.len() <= 4096, "Shorten the detector class list");
    let mut ids = Vec::new();
    for name in classes.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if name == "*" || name.eq_ignore_ascii_case("all") {
            return Ok(vec![]);
        }
        let numeric = name
            .parse::<u32>()
            .ok()
            .filter(|id| names.is_empty() || names.contains_key(id));
        let id = numeric.or_else(|| {
            names.iter().find_map(|(&id, label)| label.eq_ignore_ascii_case(name).then_some(id))
        }).with_context(|| {
            format!("Unknown detector class “{name}”. Check the class name or number on the model card.")
        })?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

/// Accept only a local, converted YOLOv8 detection model. No pickle parsing,
/// downloads, externally supplied executable scripts or embedded prompts.
pub fn detector(
    executable: &Path,
    detector: &Path,
    image: &Path,
    confidence: f32,
) -> Result<Detection> {
    detector_sized(executable, detector, image, confidence, 640)
}

fn detector_sized(
    executable: &Path,
    detector: &Path,
    image: &Path,
    confidence: f32,
    input_size: u32,
) -> Result<Detection> {
    ensure!(executable.is_file(), "Choose or install an sd-cli engine");
    ensure!(
        detector.is_file()
            && detector
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors")),
        "Choose a converted YOLOv8 detection model in SafeTensors format"
    );
    ensure!(
        (0.01..=1.0).contains(&confidence),
        "Choose a detector confidence between 1% and 100%"
    );
    let size = image_size(image)?;
    let dir = tempfile::Builder::new().prefix("bop-detect-").tempdir()?;
    // Escape paths as JSON literals for DGL. Class filters stay in Rust.
    let model_path = serde_json::to_string(&std::path::absolute(detector)?)?;
    let source_path = serde_json::to_string(&std::path::absolute(image)?)?;
    let script = format!(
        r#"fn main() {{
    net = load_detector({model_path}, backend = "cpu")
    src = image::load({source_path})
    found = detections::detect(net, src, confidence = {confidence}, input_size = {input_size}, max_detections = 32)
    return found
}}
"#
    );
    fs::write(dir.path().join("detect.dgl"), script)?;
    let mut command = Command::new(std::path::absolute(executable)?);
    command.current_dir(dir.path()).args([
        "-M",
        "dgl",
        "--script",
        "detect.dgl",
        "--tensor",
        "xyxy",
        "boxes.npy",
        "--tensor",
        "scores",
        "scores.npy",
        "--tensor",
        "class_ids",
        "classes.npy",
    ]);
    Ok(Detection { command, dir, size })
}

impl Detection {
    /// Returns [left, top, right, bottom] in original image space, scaled to 0..1.
    pub fn finish(self) -> Result<Vec<[f32; 4]>> {
        Ok(self.targets()?.into_iter().map(|t| t.bounds).collect())
    }

    fn targets(self) -> Result<Vec<Target>> {
        let read = |name: &str| -> Result<Vec<u8>> {
            let path = self.dir.path().join(name);
            let metadata = path
                .symlink_metadata()
                .context("Detector returned no data")?;
            ensure!(
                metadata.is_file() && metadata.len() <= 4096,
                "Unexpected detector output"
            );
            Ok(fs::read(path)?)
        };
        let boxes = read_boxes(&read("boxes.npy")?, self.size)?;
        let scores = read("scores.npy")?;
        let classes = read("classes.npy")?;
        let scores = tensor(&scores, "<f4", 4, false)?;
        let classes = tensor(&classes, "<i8", 8, false)?;
        ensure!(
            scores.len() == 4 * boxes.len() && classes.len() == 8 * boxes.len(),
            "Detector returned inconsistent scores or classes"
        );
        let mut targets = vec![];
        for ((bounds, score), class) in boxes
            .into_iter()
            .zip(scores.chunks_exact(4))
            .zip(classes.chunks_exact(8))
        {
            let score = f32::from_le_bytes(score.try_into()?);
            ensure!((0.0..=1.0).contains(&score), "Invalid detector score");
            let class_id = u32::try_from(i64::from_le_bytes(class.try_into()?))?;
            if bounds[0] < bounds[2] && bounds[1] < bounds[3] {
                targets.push(Target {
                    bounds,
                    score,
                    class_id,
                    mask: None,
                });
            }
        }
        Ok(targets)
    }
}

// sd-cli --tensor returns little-endian, contiguous NumPy 1.0 arrays.
fn tensor<'a>(data: &'a [u8], dtype: &str, stride: usize, boxes: bool) -> Result<&'a [u8]> {
    ensure!(
        data.len() >= 10 && &data[..8] == b"\x93NUMPY\x01\x00",
        "Invalid detector format"
    );
    let header_end = 10 + usize::from(u16::from_le_bytes([data[8], data[9]]));
    ensure!(header_end <= data.len(), "Truncated detector header");
    let header = std::str::from_utf8(&data[10..header_end])?.replace(' ', "");
    let body = &data[header_end..];
    let count = body.len() / stride;
    let extra = if boxes { "4," } else { "" };
    ensure!(
        count <= 32
            && body.len().is_multiple_of(stride)
            && header.contains(&format!("'descr':'{dtype}'"))
            && header.contains("'fortran_order':False")
            && header.contains(&format!("'shape':({count},{extra})")),
        "Unexpected detector tensor"
    );
    Ok(body)
}

fn read_boxes(data: &[u8], size: (u32, u32)) -> Result<Vec<[f32; 4]>> {
    let mut boxes = Vec::new();
    for row in tensor(data, "<f4", 16, true)?.chunks_exact(16) {
        let mut b = [0.0; 4];
        for (index, raw) in row.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(raw.try_into()?);
            ensure!(v.is_finite(), "Invalid detector coordinate");
            let scale = if index % 2 == 0 { size.0 } else { size.1 };
            b[index] = (v / scale as f32).clamp(0.0, 1.0);
        }
        // Retain empty boxes until zipped with matching scores and class IDs.
        boxes.push(b);
    }
    Ok(boxes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_numeric_classes() -> Result<()> {
        let labels = BTreeMap::from([(0, String::from("face")), (1, String::from("head"))]);
        assert_eq!(class_ids("Head, 0,head", &labels)?, vec![1, 0]);
        assert!(class_ids("*", &labels)?.is_empty());
        assert!(class_ids("1, dog", &labels).is_err());
        assert!(class_ids("2", &labels).is_err());
        Ok(())
    }

    #[test]
    fn normalized_boxes_reject_invalid_data() -> Result<()> {
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 4,), }";
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for value in [-9.0f32, 25.0, 50.0, 110.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            read_boxes(&bytes, (200, 100))?,
            vec![[0.0, 0.25, 0.25, 1.0]]
        );
        for n in 0..bytes.len() {
            assert!(read_boxes(&bytes[..n], (200, 100)).is_err());
        }
        let end = bytes.len();
        bytes[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(read_boxes(&bytes, (200, 100)).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "Needs BOP_SD_CLI, BOP_DETECTOR and BOP_PORTRAIT fixtures"]
    fn detect_real_image() -> Result<()> {
        let mut detect = detector(
            Path::new(&std::env::var("BOP_SD_CLI")?),
            Path::new(&std::env::var("BOP_DETECTOR")?),
            Path::new(&std::env::var("BOP_PORTRAIT")?),
            0.3,
        )?;
        ensure!(detect.command.status()?.success(), "Detection failed");
        assert!(!detect.finish()?.is_empty());
        Ok(())
    }
}
