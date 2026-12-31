//! BNO fox mark. Design one half on a 100 × 100 grid and mirror around x = 50.
//! Use the same vector contours for all icon sizes, with fewer cuts at 16px.
type Point = (f32, f32);

const OUTLINE: &[Point] = &[
    (0., 26.),
    (12., 28.),
    (34., 8.),
    (36., 8.),
    (35., 36.),
    (43., 54.),
    (35., 54.),
    (39., 60.),
    (22., 66.),
    (4., 89.),
    (0., 91.),
];
const EAR: &[Point] = &[(30., 19.), (18., 31.), (29., 39.)];
const EYE: &[Point] = &[(29., 46.), (10., 52.), (5., 65.), (12., 58.), (21., 56.)];
const NOSE: &[Point] = &[(0., 78.), (7., 78.), (3., 85.), (0., 86.)];

fn inside(path: &[Point], x: f32, y: f32) -> bool {
    let mut prev = path[path.len() - 1];
    let mut hit = false;
    for &next in path {
        if (prev.1 > y) != (next.1 > y)
            && x < (next.0 - prev.0) * (y - prev.1) / (next.1 - prev.1) + prev.0
        {
            hit = !hit;
        }
        prev = next;
    }
    hit
}

fn fox(x: f32, y: f32, tiny: bool) -> bool {
    inside(OUTLINE, x, y)
        && !inside(EYE, x, y)
        && !inside(EAR, x, y)
        && (!tiny || y < 85.)
        && (tiny || !inside(NOSE, x, y))
}

pub fn render(side: usize, tile: bool) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(side * side * 4);
    let n = if side < 48 { 6 } else { 3 };
    let scale = 100. / (side * n) as f32;
    for row in 0..side {
        for col in 0..side {
            let mut white = 0;
            let mut dark = 0;
            for sy in 0..n {
                let y = (row * n + sy) as f32 * scale + 0.5 * scale;
                for sx in 0..n {
                    let sample = col * n + sx;
                    let mirrored = sample.min(side * n - 1 - sample);
                    let x = 50. - (mirrored as f32 + 0.5) * scale;
                    let dx = (x - 27.).max(0.);
                    let dy = ((y - 50.).abs() - 27.).max(0.);
                    if fox(x, y, side < 20) {
                        white += 1;
                    } else if tile && dx * dx + dy * dy <= 23. * 23. {
                        dark += 1;
                    }
                }
            }
            let total = white + dark;
            let mix = |bg: usize| ((white * 255 + dark * bg) / total.max(1)) as u8;
            rgba.extend_from_slice(&[mix(11), mix(21), mix(38), (total * 255 / (n * n)) as u8]);
        }
    }
    rgba
}
