/// Rasterize normalized [left, top, right, bottom] regions into a binary mask.
///
/// Rows start at the top. White (255) selects a pixel. Black (0) preserves it.
/// Clip to the image before rounding lower bounds down and upper bounds up.
/// An empty selection returns a black mask.
///
/// # Errors
/// Reject dimensions outside 1..=4096, nonfinite coordinates and regions
/// without positive area inside the image.
pub fn region_mask(width: u32, height: u32, boxes: &[[f32; 4]]) -> Result<Vec<u8>, &'static str> {
    if !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
        return Err("Each mask dimension must be between 1 and 4096 pixels.");
    }
    let stride = width as usize;
    let mut pixels = vec![0; stride * height as usize];
    for region in boxes {
        if !region.iter().all(|x| x.is_finite()) {
            return Err("Region coordinates must be finite.");
        }
        let [left, top, right, bottom] = region.map(|v| v.clamp(0.0, 1.0));
        if left >= right || top >= bottom {
            return Err("Each region must cover part of the image.");
        }
        let x0 = (left * width as f32).floor() as usize;
        let y0 = (top * height as f32).floor() as usize;
        let x1 = (right * width as f32).ceil() as usize;
        let y1 = (bottom * height as f32).ceil() as usize;
        for row in pixels[y0 * stride..y1 * stride].chunks_exact_mut(stride) {
            row[x0..x1].fill(255);
        }
    }
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::region_mask;
    #[test]
    fn union_and_clipping() {
        let b = [[-0.5, 0., 0.01, 0.5], [0.25, 0., 0.5, 1.]];
        assert_eq!(
            region_mask(4, 2, &b).unwrap(),
            [255, 255, 0, 0, 0, 255, 0, 0]
        );
        assert!(region_mask(4097, 4, &[]).is_err());
        assert!(region_mask(8, 8, &[[0., 0., f32::NAN, 0.5]]).is_err());
    }
}
