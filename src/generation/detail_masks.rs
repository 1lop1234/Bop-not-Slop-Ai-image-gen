//! Convert scored detections into ADetailer edits in prompt order.
//! Coordinates are normalized until rasterization. An ordinary pass generates
//! masks on demand so a group photo doesn't require a canvas per face.

use super::{DetailPass, detection::Target};
use anyhow::{Result, ensure};
use image::GrayImage;

pub(super) struct DetailMask {
    pub mask: GrayImage,
    pub bbox: [f32; 4],
}

fn area([x0, y0, x1, y1]: [f32; 4]) -> f32 {
    (x1 - x0) * (y1 - y0)
}

pub(super) fn strength(pass: &DetailPass, bbox: [f32; 4]) -> f32 {
    if pass.power == 0. || pass.strength == 0. {
        return pass.strength;
    }
    // Negative powers amplify the result, possibly past the renderer limit.
    (pass.strength * (1. - area(bbox)).powf(pass.power)).clamp(0., 1.)
}

pub(super) fn dimensions(
    pass: &DetailPass,
    [x0, y0, x1, y1]: [f32; 4],
    base: (u32, u32),
) -> (u32, u32) {
    if pass.use_size {
        return (pass.width, pass.height);
    }
    let pixels = match pass.match_size.as_str() {
        "Strict" => 1024. * 1024.,
        "Free" => f64::from(base.0) * f64::from(base.1),
        _ => return base,
    };
    let aspect = f64::from(x1 - x0) * f64::from(base.0) / (f64::from(y1 - y0) * f64::from(base.1));
    let align = |side: f64| ((side / 64.).round_ties_even() * 64.).clamp(128., 2048.) as u32;
    (
        align((pixels * aspect).sqrt()),
        align((pixels / aspect).sqrt()),
    )
}

pub(super) fn prepare<'a>(
    size: (u32, u32),
    mut hits: Vec<Target>,
    pass: &'a DetailPass,
    source_mask: Option<&'a GrayImage>,
) -> Result<impl Iterator<Item = DetailMask> + 'a> {
    let (w, h) = size;
    ensure!(
        (1..=4096).contains(&w) && (1..=4096).contains(&h),
        "Unsupported detail canvas"
    );
    ensure!(
        pass.blur <= 64 && pass.dilate.unsigned_abs() <= 256,
        "Invalid detail mask kernel"
    );
    ensure!(
        source_mask.is_none_or(|m| m.dimensions() == size),
        "Source mask does not match the detail canvas"
    );
    for hit in &hits {
        let [x0, y0, x1, y1] = hit.bounds;
        ensure!(
            hit.score.is_finite()
                && hit.bounds.iter().all(|v| (0.0..=1.0).contains(v))
                && x0 < x1
                && y0 < y1
                && hit.mask.as_ref().is_none_or(|m| m.dimensions() == size),
            "Invalid detail detection"
        );
    }

    // Select by ratio, then rank. The final sort determines the order of
    // inpainting, independently of how the top detections were selected.
    hits.retain(|hit| (pass.min_ratio..=pass.max_ratio).contains(&area(hit.bounds)));
    if pass.top_k > 0 {
        let rank = |hit: &Target| {
            if pass.by_confidence {
                hit.score
            } else {
                area(hit.bounds)
            }
        };
        hits.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        hits.truncate(pass.top_k as usize);
    }
    let order = |hit: &Target| {
        let [x0, y0, x1, y1] = hit.bounds;
        match pass.sort.as_str() {
            "Left to right" => x0,
            "Center to edge" => {
                ((x0 + x1 - 1.) * w as f32).powi(2) + ((y0 + y1 - 1.) * h as f32).powi(2)
            }
            "Largest first" => -area(hit.bounds),
            _ => 0.,
        }
    };
    hits.sort_by(|a, b| order(a).total_cmp(&order(b)));

    let mut masks = hits.into_iter().filter_map(move |hit| {
        let mut mask = if let Some(mut mask) = hit.mask {
            for v in mask.iter_mut() {
                *v = if *v >= 128 { 255 } else { 0 };
            }
            mask
        } else {
            rectangle(size, hit.bounds)
        };
        offset(&mut mask, pass.offset_x, pass.offset_y);
        morphology(&mut mask, pass.dilate);
        mask.contains(&255).then_some(DetailMask {
            mask,
            bbox: hit.bounds,
        })
    });
    let merged = if pass.merge == "None" {
        None
    } else {
        let mut union = masks.by_ref().reduce(|mut a, b| {
            for (dst, src) in a.mask.iter_mut().zip(b.mask.iter()) {
                *dst |= *src;
            }
            a
        });
        // No detections, including targets fully eroded away, must never
        // become a full-canvas inpaint when inversion is enabled.
        if pass.merge == "Merge and Invert"
            && let Some(m) = &mut union
        {
            image::imageops::invert(&mut m.mask);
        }
        union
    };
    Ok(merged.into_iter().chain(masks).filter_map(move |mut item| {
        if let Some(source) = source_mask
            && !source
                .iter()
                .zip(item.mask.iter())
                .any(|(&a, &b)| a >= 128 && b != 0)
        {
            return None;
        }
        if pass.blur > 0 {
            gaussian(&mut item.mask, pass.blur);
        }
        item.mask.iter().any(|&v| v != 0).then_some(item)
    }))
}

fn rectangle((w, h): (u32, u32), [x0, y0, x1, y1]: [f32; 4]) -> GrayImage {
    let mut mask = GrayImage::new(w, h);
    // Forge's PIL rectangle includes both endpoint pixels.
    let left = (x0 * w as f32) as usize;
    let right = ((x1 * w as f32) as usize + 1).min(w as usize);
    let top = (y0 * h as f32) as usize;
    let bottom = ((y1 * h as f32) as usize + 1).min(h as usize);
    for row in mask.chunks_exact_mut(w as usize).take(bottom).skip(top) {
        row[left..right].fill(255);
    }
    mask
}

fn offset(mask: &mut GrayImage, x: i32, y: i32) {
    let (w, h) = mask.dimensions();
    // PIL wraps at the edges. Positive Y means up in the ADetailer UI.
    let dx = x.rem_euclid(w as i32) as usize;
    let dy = y.rem_euclid(h as i32) as usize;
    if dy != 0 {
        mask.rotate_left(dy * w as usize);
    }
    if dx != 0 {
        for row in mask.chunks_exact_mut(w as usize) {
            row.rotate_right(dx);
        }
    }
}

// Separable sliding windows over a binary image. Counting the foreground
// (dilate) or background (erode) avoids a quadratic kernel per pixel.
fn morphology(mask: &mut GrayImage, kernel: i32) {
    let k = kernel.unsigned_abs() as usize;
    if k < 2 {
        return;
    }
    let target = if kernel > 0 { 255 } else { 0 };
    // OpenCV anchors an even kernel one pixel closer to its right/bottom.
    let after = k - 1 - k / 2;
    lines(mask.dimensions(), mask, |src, out, _| {
        let mut count = 0;
        for i in 0..src.len() + after {
            // Values outside the image don't participate in the extrema.
            if i < src.len() {
                count += usize::from(src[i] == target);
            }
            if i >= k {
                count -= usize::from(src[i - k] == target);
            }
            if i >= after {
                out[i - after] = if count > 0 { target } else { !target };
            }
        }
    });
}

fn lines<T: Copy + Default + PartialEq>(
    size: (u32, u32),
    mask: &mut [T],
    mut filter: impl FnMut(&[T], &mut [T], bool),
) {
    let (w, h) = (size.0 as usize, size.1 as usize);
    // Adjacent rows and columns frequently match in a detector mask.
    let mut previous = Vec::with_capacity(w.max(h));
    let mut out = vec![T::default(); w.max(h)];
    let mut last_axis = false;
    let mut apply = |line: &mut [T], vertical: bool| {
        let dst = &mut out[..line.len()];
        if last_axis != vertical || previous != line {
            last_axis = vertical;
            previous.clear();
            previous.extend_from_slice(line);
            filter(line, dst, vertical);
        }
        line.copy_from_slice(dst);
    };
    for row in mask.chunks_exact_mut(w) {
        apply(row, false);
    }
    // Transpose small strips to avoid striding an entire canvas per pixel.
    const STRIP: usize = 32;
    let mut scratch = vec![T::default(); STRIP * h];
    for x in (0..w).step_by(STRIP) {
        let n = STRIP.min(w - x);
        let data = &mut scratch[..n * h];
        for (y, row) in mask.chunks_exact(w).enumerate() {
            for (col, &v) in data.chunks_exact_mut(h).zip(&row[x..]) {
                col[y] = v;
            }
        }
        for col in data.chunks_exact_mut(h) {
            apply(col, true);
        }
        for (y, row) in mask.chunks_exact_mut(w).enumerate() {
            for (col, v) in data.chunks_exact(h).zip(&mut row[x..]) {
                *v = col[y];
            }
        }
    }
}

fn gaussian(mask: &mut GrayImage, sigma: u32) {
    // Match Forge's 2.5-sigma radius and reflect the image without
    // duplicating edge pixels.
    let radius = (5 * sigma).div_ceil(2) as usize;
    // OpenCV's 8-bit path uses symmetric fixed-point weights summing to
    // 256. Quantize the cumulative distribution to conserve the total.
    let tail: Vec<f64> = (1..=radius)
        .rev()
        .map(|i| (-0.5 * (i as f64 / sigma as f64).powi(2)).exp())
        .collect();
    let total = 1. + 2. * tail.iter().sum::<f64>();
    let mut weights = vec![0; 2 * radius + 1];
    let (mut cumulative, mut prev) = (0., 0);
    for (i, k) in tail.into_iter().enumerate() {
        cumulative += k;
        let next = (cumulative * 256. / total).round_ties_even() as u32;
        weights[i] = next - prev;
        weights[2 * radius - i] = weights[i];
        prev = next;
    }
    weights[radius] = 256 - 2 * prev;
    let mut work: Vec<u16> = mask.iter().map(|&v| v as u16).collect();
    let mut padded = Vec::new();
    lines(mask.dimensions(), &mut work, |src, out, vertical| {
        let scale = |value: u32| {
            if vertical {
                ((value + 32768) >> 16) as u16
            } else {
                value as u16
            }
        };
        if src.iter().all(|&v| v == src[0]) {
            out.fill(scale(256 * u32::from(src[0])));
            return;
        }
        let end = src.len() - 1;
        let reflect = |i: usize| src[end - end.abs_diff(i % (end * 2))];
        padded.clear();
        padded.extend((1..=radius).rev().map(reflect));
        padded.extend_from_slice(src);
        padded.extend((1..=radius).map(|i| reflect(end + i)));
        let mut run_end = 0;
        for (i, v) in out.iter_mut().enumerate() {
            // Skip convolution over flat spans, especially large empty areas.
            if i >= run_end {
                run_end = i + 1;
                while run_end < padded.len() && padded[run_end] == padded[i] {
                    run_end += 1;
                }
            }
            *v = scale(if run_end - i >= weights.len() {
                256 * u32::from(padded[i])
            } else {
                weights
                    .iter()
                    .zip(&padded[i..])
                    .map(|(k, &value)| k * u32::from(value))
                    .sum()
            });
        }
    });
    for (pixel, value) in mask.iter_mut().zip(work) {
        *pixel = value as u8;
    }
}

/// Return (x, y, width, height) enclosing the padded, blurred mask.
/// Expand to the desired aspect, shifting at borders before clipping.
pub(super) fn crop(mask: &GrayImage, padding: u32, output: (u32, u32)) -> (u32, u32, u32, u32) {
    let (w, h) = mask.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (y, row) in mask.chunks_exact(w as usize).enumerate() {
        if let Some(left) = row.iter().position(|&v| v > 0) {
            let right = row.iter().rposition(|&v| v > 0).unwrap_or(left);
            x0 = x0.min(left as u32);
            x1 = x1.max(right as u32 + 1);
            y0 = y0.min(y as u32);
            y1 = y as u32 + 1;
        }
    }
    if x0 == w {
        return (0, 0, 0, 0);
    }
    let x = x0.saturating_sub(padding);
    let y = y0.saturating_sub(padding);
    let width = w.min(x1.saturating_add(padding)) - x;
    let height = h.min(y1.saturating_add(padding)) - y;
    let cw = width.max(height * output.0 / output.1).min(w);
    let ch = height.max(width * output.1 / output.0).min(h);
    (
        x.saturating_sub((cw - width) / 2).min(w - cw),
        y.saturating_sub((ch - height) / 2).min(h - ch),
        cw,
        ch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn plain() -> DetailPass {
        DetailPass {
            min_ratio: 0.,
            max_ratio: 1.,
            top_k: 0,
            sort: "None".into(),
            merge: "None".into(),
            dilate: 0,
            blur: 0,
            offset_x: 0,
            offset_y: 0,
            ..Default::default()
        }
    }

    fn target(bounds: [f32; 4], score: f32) -> Target {
        Target {
            bounds,
            score,
            class_id: 0,
            mask: None,
        }
    }

    #[test]
    fn select_by_ratio_before_rank_and_sort_in_pixel_space() -> Result<()> {
        let hits = vec![
            target([0., 0., 1., 1.], 1.),
            target([0.5, 0.25, 0.75, 0.75], 0.75),
            target([0.375, 0., 0.625, 0.25], 0.95),
            target([0., 0., 0.5, 0.5], 0.5),
        ];
        let order = |pass: &DetailPass| -> Result<Vec<_>> {
            Ok(prepare((64, 8), hits.clone(), pass, None)?
                .map(|m| m.bbox[0])
                .collect())
        };
        let mut pass = DetailPass {
            min_ratio: 0.0625,
            max_ratio: 0.25,
            top_k: 2,
            by_confidence: true,
            ..plain()
        };
        assert_eq!(order(&pass)?, [0.375, 0.5]);
        pass.by_confidence = false;
        assert_eq!(order(&pass)?, [0., 0.5]);
        pass.sort = "Center to edge".into();
        assert_eq!(order(&pass)?, [0.5, 0.]);
        pass.top_k = 0;
        assert_eq!(order(&pass)?, [0.375, 0.5, 0.]);
        pass.sort = "Largest first".into();
        assert_eq!(order(&pass)?, [0., 0.5, 0.375]);
        pass.sort = "Left to right".into();
        assert_eq!(order(&pass)?, [0., 0.375, 0.5]);
        Ok(())
    }

    #[test]
    fn morphology_matches_clipped_reference_for_both_signs_and_even_anchors() {
        let src = GrayImage::from_fn(12, 7, |x, y| {
            Luma([if (x + 3 * y) % 9 < 5 { 255 } else { 0 }])
        });
        for k in [-256_i32, -5, -4, -2, -1, 0, 1, 2, 3, 4, 9, 256] {
            let mut result = src.clone();
            morphology(&mut result, k);
            let side = k.unsigned_abs().max(1);
            let range =
                |i: u32, max: u32| i.saturating_sub(side / 2)..(i + side - side / 2).min(max);
            for (x, y, pixel) in result.enumerate_pixels() {
                let target = if k > 0 { 255 } else { 0 };
                let found =
                    range(y, 7).any(|row| range(x, 12).any(|col| src[(col, row)][0] == target));
                assert_eq!(
                    pixel[0],
                    if found { target } else { !target },
                    "at {x},{y}, k={k}"
                );
            }
        }
    }

    #[test]
    fn segmentation_wraps_right_and_up_and_filters_by_intersection() -> Result<()> {
        let mut hit = target([0., 0., 1., 1.], 1.);
        let mut shape = GrayImage::new(8, 8);
        shape[(7, 0)] = Luma([255]);
        shape[(6, 1)] = Luma([255]);
        hit.mask = Some(shape);
        let pass = DetailPass {
            offset_x: 1,
            offset_y: 1,
            ..plain()
        };
        let mut source = GrayImage::new(8, 8);
        assert_eq!(
            prepare((8, 8), vec![hit.clone()], &pass, Some(&source))?.count(),
            0
        );
        source[(0, 7)] = Luma([255]);
        let item = prepare((8, 8), vec![hit], &pass, Some(&source))?
            .next()
            .unwrap();
        assert_eq!(item.mask[(0, 7)][0], 255);
        assert_eq!(item.mask[(7, 0)][0], 255);
        assert_eq!(item.mask.iter().filter(|&&v| v > 0).count(), 2);
        Ok(())
    }

    #[test]
    fn merge_invert_never_edits_full_canvas_after_empty_detection() -> Result<()> {
        let hits = vec![
            target([0., 0., 0.25, 0.25], 1.),
            target([0.75, 0.75, 1., 1.], 1.),
        ];
        let mut pass = DetailPass {
            merge: "Merge".into(),
            ..plain()
        };
        let union = prepare((8, 8), hits.clone(), &pass, None)?.collect::<Vec<_>>();
        assert_eq!(union.len(), 1);
        assert_eq!(union[0].mask.iter().filter(|&&v| v > 0).count(), 13);
        pass.merge = "Merge and Invert".into();
        let inverted = prepare((8, 8), hits.clone(), &pass, None)?.next().unwrap();
        assert!(
            inverted
                .mask
                .iter()
                .zip(union[0].mask.iter())
                .all(|(&a, &b)| a == !b)
        );
        assert_eq!(prepare((8, 8), vec![], &pass, None)?.count(), 0);
        assert_eq!(
            prepare((8, 8), vec![target([0., 0., 1., 1.], 1.)], &pass, None)?.count(),
            0
        );
        pass.dilate = -7;
        assert_eq!(prepare((8, 8), hits, &pass, None)?.count(), 0);
        Ok(())
    }

    #[test]
    fn blur_reflects_without_repeating_edge_and_crop_contains_halo() {
        let mut mask = GrayImage::new(15, 1);
        mask[(1, 0)] = Luma([255]);
        gaussian(&mut mask, 1);
        assert_eq!(&mask.as_raw()[..5], &[124, 116, 63, 14, 1]);
        assert_eq!(mask.as_raw()[5..].iter().copied().max().unwrap(), 0);
        let mut mask = GrayImage::new(64, 48);
        mask[(12, 16)] = Luma([255]);
        gaussian(&mut mask, 1);
        assert_eq!(crop(&mask, 0, (1, 1)), (10, 14, 5, 5));
        assert_eq!(crop(&mask, 3, (2, 1)), (2, 11, 22, 11));
        let mut edge = GrayImage::new(64, 48);
        edge[(63, 47)] = Luma([255]);
        assert_eq!(crop(&edge, 3, (2, 1)), (56, 44, 8, 4));
        assert_eq!(crop(&edge, u32::MAX, (2, 1)), (0, 0, 64, 48));
    }

    #[test]
    fn dynamic_strength_and_resolution_follow_source_aspect() {
        let mut pass = DetailPass {
            match_size: "Strict".into(),
            strength: 0.5,
            power: 2.,
            use_size: false,
            ..plain()
        };
        let bbox = [0., 0., 0.5, 1.];
        let base = (1024, 512);
        assert_eq!(dimensions(&pass, bbox, base), (1024, 1024));
        assert_eq!(strength(&pass, bbox), 0.125);
        pass.power = -2.;
        assert_eq!(strength(&pass, bbox), 1.);
        pass.match_size = "Free".into();
        assert_eq!(dimensions(&pass, bbox, base), (704, 704));
        assert_eq!(dimensions(&pass, [0., 0., 0.001, 1.], base), (128, 2048));
        pass.match_size = "Off".into();
        assert_eq!(dimensions(&pass, bbox, base), base);
        pass.use_size = true;
        pass.width = 640;
        pass.height = 768;
        assert_eq!(dimensions(&pass, bbox, base), (640, 768));
    }

    #[test]
    fn malformed_input_does_not_turn_into_a_mask() {
        let mut hit = target([0., 0., 1., 1.], 1.);
        let pass = plain();
        assert!(prepare((0, 8), vec![hit.clone()], &pass, None).is_err());
        hit.mask = Some(GrayImage::new(4, 2));
        assert!(prepare((8, 8), vec![hit.clone()], &pass, None).is_err());
        hit.bounds[1] = f32::NAN;
        assert!(prepare((4, 2), vec![hit], &pass, None).is_err());
    }
}
