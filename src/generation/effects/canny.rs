//! Native Canny guide for a detail crop. ControlNet's reference annotator
//! uses a 3x3 Sobel gradient, L1 magnitudes and thresholds of 100 / 200.
use image::GrayImage;

const LOW: i32 = 100;
const HIGH: i32 = 200;
const WEAK: u8 = 1;
const STRONG: u8 = 2;

/// Keep only three rows of gradients, regardless of the image height.
pub(super) fn edges(input: &GrayImage) -> GrayImage {
    let (width, height) = input.dimensions();
    let mut output = GrayImage::new(width, height);
    if width == 0 || height == 0 {
        return output;
    }
    let (w, h) = (width as usize, height as usize);
    let mut above = vec![Gradient::default(); w + 2];
    let mut row = above.clone();
    let mut below = above.clone();
    sobel(input.as_raw(), w, 0, &mut row[1..=w]);
    for (y, dst) in output.chunks_exact_mut(w).enumerate() {
        if y + 1 < h {
            sobel(input.as_raw(), w, y + 1, &mut below[1..=w]);
        } else {
            below.fill(Gradient::default());
        }
        for (x, v) in (1..=w).zip(dst) {
            let g = row[x];
            let m = g.magnitude;
            if m <= LOW {
                continue;
            }
            // Quantize the gradient direction into four axes. Compare tan
            // 22.5° using its fixed point value, avoiding atan per pixel.
            let dx = g.x.abs();
            let dy = g.y.abs();
            const TAN_22: i32 = 13_573;
            let peak = if dy * 32768 < dx * TAN_22 {
                m > row[x - 1].magnitude && m >= row[x + 1].magnitude
            } else if dy * 32768 > dx * (65536 + TAN_22) {
                m > above[x].magnitude && m >= below[x].magnitude
            } else if g.x.signum() == g.y.signum() {
                m > above[x - 1].magnitude && m > below[x + 1].magnitude
            } else {
                m > above[x + 1].magnitude && m > below[x - 1].magnitude
            };
            if peak {
                *v = if m > HIGH { STRONG } else { WEAK };
            }
        }
        std::mem::swap(&mut above, &mut row);
        std::mem::swap(&mut row, &mut below);
    }
    connect(&mut output, w, h);
    output
}

#[derive(Default, Clone, Copy)]
struct Gradient {
    x: i32,
    y: i32,
    magnitude: i32,
}

fn sobel(pixels: &[u8], width: usize, y: usize, dst: &mut [Gradient]) {
    let start = y * width;
    let end = pixels.len() - width;
    let sample = |row: usize, col: usize| i32::from(pixels[row + col]);
    let up = start.saturating_sub(width);
    let down = (start + width).min(end);
    for (x, g) in dst.iter_mut().enumerate() {
        let left = x.saturating_sub(1);
        let right = (x + 1).min(width - 1);
        let a = sample(down, right) - sample(up, left);
        let b = sample(up, right) - sample(down, left);
        g.x = a + b + 2 * (sample(start, right) - sample(start, left));
        g.y = a - b + 2 * (sample(down, x) - sample(up, x));
        g.magnitude = g.x.abs() + g.y.abs();
    }
}

// Hysteresis. Promote weak pixels only when an eight-connected path to a
// strong edge exists. Mark them on discovery, so each is visited once.
fn connect(mask: &mut [u8], w: usize, h: usize) {
    let mut stack = Vec::new();
    for seed in 0..mask.len() {
        if mask[seed] != STRONG {
            continue;
        }
        mask[seed] = 255;
        stack.push(seed);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let index = row * w + col;
                    if mask[index] == WEAK {
                        mask[index] = 255;
                        stack.push(index);
                    }
                }
            }
        }
    }
    for value in mask {
        if *value == WEAK {
            *value = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn tiny_and_flat_frames_have_no_spurious_border() {
        for (w, h) in [(0, 3), (5, 0), (1, 1), (1, 8), (9, 1), (8, 8)] {
            let g = GrayImage::from_pixel(w, h, Luma([140]));
            assert_eq!(edges(&g), GrayImage::new(w, h));
        }
    }

    #[test]
    fn axis_edges_are_one_pixel_wide_and_polarity_invariant() {
        for inverse in [false, true] {
            let src = GrayImage::from_fn(8, 5, |x, _| {
                Luma([if (x >= 4) ^ inverse { 255 } else { 0 }])
            });
            let expected = GrayImage::from_fn(8, 5, |x, _| Luma([if x == 3 { 255 } else { 0 }]));
            assert_eq!(edges(&src), expected);
            assert_eq!(
                edges(&image::imageops::rotate90(&src)),
                image::imageops::rotate90(&expected)
            );
        }
    }

    #[test]
    fn diagonal_suppression_matches_reference_annotator() {
        let src = GrayImage::from_fn(6, 6, |x, y| Luma([if x >= y { 255 } else { 0 }]));
        let expected = GrayImage::from_fn(6, 6, |x, y| {
            Luma([if y > 0 && x < 5 && (x == y || x + 1 == y) {
                255
            } else {
                0
            }])
        });
        assert_eq!(edges(&src), expected);
    }

    #[test]
    fn weak_edges_require_a_connected_strong_edge() {
        let faint = GrayImage::from_fn(8, 7, |x, _| Luma([if x >= 4 { 40 } else { 0 }]));
        assert_eq!(edges(&faint), GrayImage::new(8, 7));
        let mut linked = faint;
        for y in 0..2 {
            for x in 4..8 {
                linked[(x, y)] = Luma([80]);
            }
        }
        let guide = edges(&linked);
        assert_eq!(guide[(3, 6)][0], 255);
        assert!(guide.iter().all(|&v| v == 0 || v == 255));
    }
}
