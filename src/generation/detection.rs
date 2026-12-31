//! DGL handles only object detection. Rust reads the resulting boxes and
//! returns editable image-relative coordinates instead of changing the image.
use super::image_size;
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

pub struct Detection {
    pub command: Command,
    dir: TempDir,
    size: (u32, u32),
}

/// Accept only a local, converted YOLOv8 detection model. No pickle parsing,
/// downloads, externally supplied executable scripts or embedded prompts.
pub fn detector(
    executable: &Path,
    detector: &Path,
    image: &Path,
    confidence: f32,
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
    // DGL specifies JSON string escaping. Retain Unicode, escape quotes,
    // control characters and Windows path separators.
    let model_path = serde_json::to_string(&std::path::absolute(detector)?)?;
    let source_path = serde_json::to_string(&std::path::absolute(image)?)?;
    let script = format!(
        r#"fn main() {{
    net = load_detector({model_path}, backend = "cpu")
    src = image::load({source_path})
    found = detections::detect(net, src, confidence = {confidence}, max_detections = 32)
    return {{boxes = found.xyxy}}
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
        "boxes",
        "boxes.npy",
    ]);
    Ok(Detection { command, dir, size })
}

impl Detection {
    /// Returns [left, top, right, bottom] in the original image, scaled to 0..1.
    pub fn finish(self) -> Result<Vec<[f32; 4]>> {
        let path = self.dir.path().join("boxes.npy");
        let metadata = path
            .symlink_metadata()
            .context("Detector returned no data")?;
        ensure!(
            metadata.is_file() && metadata.len() <= 4096,
            "Unexpected detector output"
        );
        read_boxes(&fs::read(path)?, self.size)
    }
}

// sd-cli --tensor returns a small, contiguous NumPy 1.0 array in (N, 4)
// order. Only the little-endian f32 format from this pinned binary is valid.
fn read_boxes(data: &[u8], size: (u32, u32)) -> Result<Vec<[f32; 4]>> {
    ensure!(
        data.len() >= 10 && &data[..8] == b"\x93NUMPY\x01\x00",
        "Invalid detector format"
    );
    let header_end = 10 + usize::from(u16::from_le_bytes([data[8], data[9]]));
    ensure!(header_end <= data.len(), "Truncated detector header");
    let header = std::str::from_utf8(&data[10..header_end])?.replace(' ', "");
    let body = &data[header_end..];
    let count = body.len() / 16;
    ensure!(
        count <= 32
            && body.len().is_multiple_of(16)
            && header.contains("'descr':'<f4'")
            && header.contains("'fortran_order':False")
            && header.contains(&format!("'shape':({count},4,)")),
        "Unexpected detector tensor"
    );
    let mut boxes = Vec::with_capacity(count);
    for row in body.chunks_exact(16) {
        let mut b = [0.0; 4];
        for (index, raw) in row.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(raw.try_into()?);
            ensure!(v.is_finite(), "Invalid detector coordinate");
            let scale = if index % 2 == 0 { size.0 } else { size.1 };
            b[index] = (v / scale as f32).clamp(0.0, 1.0);
        }
        if b[0] < b[2] && b[1] < b[3] {
            boxes.push(b);
        }
    }
    Ok(boxes)
}

#[cfg(test)]
mod tests {
    use super::*;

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
