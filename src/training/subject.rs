//! Optional training loss weights. Preserve alpha mattes. For opaque product
//! photos remove only a connected, near-uniform backdrop. Use a soft focus
//! weight when the border is complex, never discard a whole training example.
use anyhow::{Result, ensure};
use image::{GrayImage, ImageReader, Luma, RgbaImage, imageops, metadata::Orientation};
use std::{fs::File, io::BufReader, path::Path};

pub(super) fn estimate(
    src: &Path,
    [x, y, w, h]: [u32; 4],
    [tw, th]: [u32; 2],
    rotation: Orientation,
    focus: [f32; 2],
) -> Result<GrayImage> {
    ensure!(src.symlink_metadata()?.is_file(), "Expected a local file");
    let mut reader = ImageReader::new(BufReader::new(File::open(src)?)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(384 * 1024 * 1024);
    reader.limits(limits);
    let mut frame = reader.decode()?;
    frame.apply_orientation(rotation);
    ensure!(
        frame.width() >= x + w && frame.height() >= y + h,
        "Source changed during staging"
    );
    let relative = |f: f32, len: u32, start: u32, span: u32| {
        ((super::prepared::normalize(f) * len as f32 - start as f32) / span as f32).clamp(0., 1.)
    };
    let point = [
        relative(focus[0], frame.width(), x, w),
        relative(focus[1], frame.height(), y, h),
    ];
    let pixels = frame
        .crop_imm(x, y, w, h)
        .resize_exact(tw, th, imageops::FilterType::Triangle)
        .into_rgba8();
    estimate_pixels(&pixels, point)
}

fn estimate_pixels(pixels: &RgbaImage, [fx, fy]: [f32; 2]) -> Result<GrayImage> {
    let (w, h) = pixels.dimensions();
    let area = (w * h) as usize;
    let mut mask = GrayImage::from_fn(w, h, |x, y| Luma([pixels[(x, y)][3]]));
    let count = mask.iter().filter(|&&a| a > 16).count();
    ensure!(
        count > 0,
        "Fully transparent image has no subject. Exclude it from training."
    );
    if mask.iter().filter(|&&a| a < 245).count() > area / 100 {
        return Ok(mask);
    }
    let distance = |a: &image::Rgba<u8>, b: &image::Rgba<u8>| {
        (0..3)
            .map(|i| a[i].abs_diff(b[i]))
            .max()
            .unwrap_or_default()
    };
    let corners = [
        pixels[(0, 0)],
        pixels[(w - 1, 0)],
        pixels[(0, h - 1)],
        pixels[(w - 1, h - 1)],
    ];
    let reference = corners
        .iter()
        .find(|p| corners.iter().filter(|q| distance(p, q) < 25).count() >= 3);
    if let Some(bg) = reference {
        let mut queue = Vec::new();
        mask.fill(255);
        for x in 0..w {
            queue.push((x, 0));
            queue.push((x, h - 1));
        }
        for y in 0..h {
            queue.push((0, y));
            queue.push((w - 1, y));
        }
        let mut removed = 0;
        while let Some((x, y)) = queue.pop() {
            if mask[(x, y)][0] == 0 || distance(&pixels[(x, y)], bg) > 38 {
                continue;
            }
            mask[(x, y)][0] = 0;
            removed += 1;
            if x > 0 {
                queue.push((x - 1, y));
            }
            if x + 1 < w {
                queue.push((x + 1, y));
            }
            if y > 0 {
                queue.push((x, y - 1));
            }
            if y + 1 < h {
                queue.push((x, y + 1));
            }
        }
        if (area / 14..area * 98 / 100).contains(&removed) {
            return Ok(imageops::blur(&mask, (w.min(h) as f32 / 160.).max(1.)));
        }
    }
    Ok(GrayImage::from_fn(w, h, |x, y| {
        let r2 = (x as f32 / w as f32 - fx).powi(2) + (y as f32 / h as f32 - fy).powi(2);
        Luma([(35. + 220. * (-5. * r2).exp()) as u8])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    #[test]
    fn honors_cutouts_background_and_focal_point() -> Result<()> {
        let mut p = RgbaImage::from_pixel(128, 128, Rgba([240; 4]));
        for c in p.pixels_mut() {
            c[3] = 255;
        }
        let soft = estimate_pixels(&p, [0.1, 0.1])?;
        assert!(soft[(12, 12)][0] > soft[(100, 100)][0]);
        for x in 35..88 {
            for y in 35..88 {
                p[(x, y)] = Rgba([0, 0, 0, 255]);
            }
        }
        let m = estimate_pixels(&p, [0.5, 0.5])?;
        assert_eq!(m[(3, 3)][0], 0);
        assert_eq!(m[(50, 50)][0], 255);
        for x in 35..88 {
            for y in 35..88 {
                p[(x, y)][3] = 0;
            }
        }
        assert_eq!(estimate_pixels(&p, [0.5, 0.5])?[(50, 50)][0], 0);
        p.fill(0);
        assert!(estimate_pixels(&p, [0.5, 0.5]).is_err());
        Ok(())
    }
}
