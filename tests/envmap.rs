//! Environment maps: file formats, lookups and importance sampling.
#![allow(clippy::disallowed_methods)]

use std::f64::consts::{PI, TAU};

use glam::Vec3;
use rayon::prelude::*;
use symplect3d::envmap::{EnvMap, EnvMapError, MAX_FILE_BYTES, MAX_HEADER_BYTES};

// The pictures below were written by programs other than this crate: ffmpeg wrote the
// Radiance file and the first OpenEXR files, and the OpenEXR 3.5.3 library (exrmetrics)
// compressed those again with RLE. All hold the 16 x 3 values of `reference_pixel`.
const REFERENCE_HDR: &str = "\
     233f52414449414e43450a534f4654574152453d6c6176630a5049584153504543543d696e660a464f524d4154\
     3d33322d6269745f726c655f726762650a0a2d592033202b582031360a02020010902090409080908202020010\
     10000102030405060708090a0b0c0d0e0f10403e3c3a38363432302e2c2a282624221080818283848586878889\
     8a8b8c8d8e8f908802020010850001808a00850001408a00850001208a008500018b8a00";
const REFERENCE_EXR_HALF_RLE: &str = "\
     762f3101020000006368616e6e656c730063686c69737400370000004200010000000000000001000000010000\
     0047000100000000000000010000000100000052000100000000000000010000000100000000636f6d70726573\
     73696f6e00636f6d7072657373696f6e0001000000016461746157696e646f7700626f78326900100000000000\
     0000000000000f00000002000000646973706c617957696e646f7700626f783269001000000000000000000000\
     000f000000020000006672616d65735065725365636f6e6400726174696f6e616c000800000019000000010000\
     0067616d6d6100666c6f617400040000000000803f6c696e654f72646572006c696e654f726465720001000000\
     00706978656c417370656374526174696f00666c6f617400040000000000803f73637265656e57696e646f7743\
     656e746572007632660008000000000000000000000073637265656e57696e646f77576964746800666c6f6174\
     00040000000000803f7479706500737472696e67000d0000007363616e6c696e65696d61676577726974657200\
     737472696e6700040000006c61766300bd01000000000000d5010000000000000d020000000000000000000010\
     000000ff002e80ffc00e80ff7c0e80ff7c0e800100000030000000ff000e88ff080f4007800600ff580e80fe7c\
     7f0280ff7f0280ff7f0280f87f808030bc8482820381f9808180818081800200000013000000ff003380fedc24\
     0d80fee0200d80fee41c0880";
const REFERENCE_EXR_FLOAT_RLE: &str = "\
     762f3101020000006368616e6e656c730063686c69737400370000004200020000000000000001000000010000\
     0047000200000000000000010000000100000052000200000000000000010000000100000000636f6d70726573\
     73696f6e00636f6d7072657373696f6e0001000000016461746157696e646f7700626f78326900100000000000\
     0000000000000f00000002000000646973706c617957696e646f7700626f783269001000000000000000000000\
     000f000000020000006672616d65735065725365636f6e6400726174696f6e616c000800000019000000010000\
     0067616d6d6100666c6f617400040000000000803f6c696e654f72646572006c696e654f726465720001000000\
     00706978656c417370656374526174696f00666c6f617400040000000000803f73637265656e57696e646f7743\
     656e746572007632660008000000000000000000000073637265656e57696e646f77576964746800666c6f6174\
     00040000000000803f7479706500737472696e67000d0000007363616e6c696e65696d61676577726974657200\
     737472696e6700040000006c61766300bd010000000000002d02000000000000f5020000000000000000000068\
     000000ff001f801f001f80a1c040c040c040c040c040c040c040c040c040c040c040c040c040c040c040c040bf\
     41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41bf41\
     bf41bf41bf41bf41bf41bf41bf41bf41bf01000000c00000000000004300000143000002430000034300000443\
     000005430000064300000743000008430000094300000a4300000b4300000c4300000d4300000e4300000f4300\
     008042000078420000704200006842000060420000584200005042000048420000404200003842000030420000\
     284200002042000018420000104200000842000000000000803f0000004000004040000080400000a0400000c0\
     400000e0400000004100001041000020410000304100004041000050410000604100007041020000001d000000\
     ff000980fe00003d80fe00001d80fec33d1d80fec43c1d80fec43c1280";

fn reference_pixel(x: u32, y: u32) -> Vec3 {
    let column = x as f32;
    match y {
        0 => Vec3::new(0.5, 1.0, 2.0),
        1 => Vec3::new(column, 64.0 - 2.0 * column, 128.0 + column),
        _ if x == 5 => Vec3::new(1024.0, 512.0, 256.0),
        _ => Vec3::ZERO,
    }
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn bits(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

/// A Radiance file. With `runs`, scanlines are run length encoded.
fn hdr(width: usize, rows: &[[u8; 4]], runs: bool) -> Vec<u8> {
    let height = rows.len() / width;
    let mut file =
        format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n").into_bytes();
    for line in rows.chunks(width) {
        if !runs {
            file.extend(line.iter().flatten());
            continue;
        }
        file.extend([2, 2, (width >> 8) as u8, width as u8]);
        for component in 0..4 {
            let values: Vec<u8> = line.iter().map(|p| p[component]).collect();
            let repeats = |at: usize| {
                values[at..]
                    .iter()
                    .take(127)
                    .take_while(|&&v| v == values[at])
                    .count()
            };
            let mut x = 0;
            while x < width {
                let run = repeats(x);
                if run >= 3 {
                    file.extend([128 + run as u8, values[x]]);
                    x += run;
                    continue;
                }
                let mut end = x + 1;
                while end < width && end - x < 128 && repeats(end) < 3 {
                    end += 1;
                }
                file.push((end - x) as u8);
                file.extend(&values[x..end]);
                x = end;
            }
        }
    }
    file
}

/// Pixels with runs longer than 127 and stretches without any longer than 128.
fn rgbe_pattern(width: usize, height: usize) -> Vec<[u8; 4]> {
    (0..width * height)
        .map(|i| {
            let x = i % width;
            if x < width / 2 {
                [200, 17, 3, 130]
            } else {
                [128 + (x % 101) as u8, (x * 7) as u8, (i % 251) as u8, 120]
            }
        })
        .collect()
}

/// Radiance writes `mantissa * 2^(exponent - 136)`.
fn decoded([r, g, b, e]: [u8; 4]) -> Vec3 {
    if e == 0 {
        return Vec3::ZERO;
    }
    let scale = 2f64.powi(i32::from(e) - 136);
    let value = |m: u8| (f64::from(m) * scale) as f32;
    Vec3::new(value(r), value(g), value(b))
}

const UINT: i32 = 0;
const HALF: i32 = 1;
const FLOAT: i32 = 2;

struct Exr {
    width: usize,
    height: usize,
    /// Names with types, in the order of the file.
    channels: Vec<(&'static str, i32)>,
    compression: u8,
    line_order: u8,
    origin: (i32, i32),
    version: u32,
}

impl Exr {
    fn rgb(width: usize, height: usize, kind: i32, compression: u8) -> Self {
        Self {
            width,
            height,
            channels: vec![("B", kind), ("G", kind), ("R", kind)],
            compression,
            line_order: 0,
            origin: (0, 0),
            version: 2,
        }
    }

    fn header(&self) -> Vec<u8> {
        let mut file = vec![0x76, 0x2f, 0x31, 0x01];
        file.extend(self.version.to_le_bytes());
        let mut attribute = |name: &str, kind: &str, value: &[u8]| {
            file.extend(name.bytes().chain([0]));
            file.extend(kind.bytes().chain([0]));
            file.extend((value.len() as i32).to_le_bytes());
            file.extend(value);
        };
        let mut list = Vec::new();
        for &(name, kind) in &self.channels {
            list.extend(name.bytes().chain([0]));
            for word in [kind, 0, 1, 1] {
                list.extend(word.to_le_bytes());
            }
        }
        list.push(0);
        let (left, top) = self.origin;
        let window: Vec<u8> = [
            left,
            top,
            left + self.width as i32 - 1,
            top + self.height as i32 - 1,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        attribute("channels", "chlist", &list);
        attribute("compression", "compression", &[self.compression]);
        attribute("dataWindow", "box2i", &window);
        attribute("displayWindow", "box2i", &window);
        attribute("lineOrder", "lineOrder", &[self.line_order]);
        attribute("comments", "string", b"ignored");
        file.push(0);
        file
    }

    /// `value(x, y, name)` gives each sample.
    fn write(&self, value: impl Fn(usize, usize, &str) -> f32) -> Vec<u8> {
        let mut file = self.header();
        let table = file.len();
        file.resize(table + 8 * self.height, 0);
        let mut rows: Vec<usize> = (0..self.height).collect();
        if self.line_order == 1 {
            rows.reverse();
        }
        for y in rows {
            let mut line = Vec::new();
            for &(name, kind) in &self.channels {
                for x in 0..self.width {
                    let v = value(x, y, name);
                    match kind {
                        UINT => line.extend(7u32.to_le_bytes()),
                        HALF => line.extend(half(v).to_le_bytes()),
                        _ => line.extend(v.to_le_bytes()),
                    }
                }
            }
            if self.compression == 1 {
                let packed = pack_runs(&line);
                if packed.len() < line.len() {
                    line = packed;
                }
            }
            let at = (file.len() as u64).to_le_bytes();
            file[table + 8 * y..table + 8 * y + 8].copy_from_slice(&at);
            file.extend((self.origin.1 + y as i32).to_le_bytes());
            file.extend((line.len() as i32).to_le_bytes());
            file.extend(line);
        }
        file
    }
}

/// The half nearest to `v` towards zero, for normal values and zero, and the special ones.
fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if v.is_nan() {
        return 0x7e00;
    }
    if v.is_infinite() {
        return sign | 0x7c00;
    }
    if v == 0.0 {
        return sign;
    }
    let exponent = ((bits >> 23) & 0xff) as i32 - 112;
    assert!((1..31).contains(&exponent), "{v} is not a normal half");
    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

fn pack_runs(line: &[u8]) -> Vec<u8> {
    let mut split: Vec<u8> = line.iter().step_by(2).copied().collect();
    split.extend(line.iter().skip(1).step_by(2));
    for i in (1..split.len()).rev() {
        split[i] = split[i].wrapping_sub(split[i - 1]).wrapping_add(128);
    }
    let mut packed = Vec::new();
    let mut at = 0;
    while at < split.len() {
        let run = split[at..]
            .iter()
            .take(128)
            .take_while(|&&v| v == split[at])
            .count();
        if run >= 3 {
            packed.extend([(run - 1) as u8, split[at]]);
            at += run;
        } else {
            let len = (split.len() - at).min(5);
            packed.push((-(len as i8)) as u8);
            packed.extend(&split[at..at + len]);
            at += len;
        }
    }
    packed
}

/// The direction through the point `(column, row)` of a map, counted in texels from its
/// left and top edges.
fn direction(column: f64, row: f64, width: u32, height: u32) -> Vec3 {
    let azimuth = (column / f64::from(width) - 0.5) * TAU;
    let polar = row / f64::from(height) * PI;
    Vec3::new(
        (polar.sin() * azimuth.sin()) as f32,
        polar.cos() as f32,
        (-polar.sin() * azimuth.cos()) as f32,
    )
}

/// The texel that `dir` meets.
fn texel_of(map: &EnvMap, dir: Vec3, yaw: f64) -> (u32, u32) {
    let [x, y, z] = dir.to_array().map(f64::from);
    let turns = (x.atan2(-z) - yaw) / TAU + 0.5;
    let column = (turns.rem_euclid(1.0) * f64::from(map.width())) as u32;
    let row = ((x * x + z * z).sqrt().atan2(y) / PI * f64::from(map.height())) as u32;
    (column % map.width(), row.min(map.height() - 1))
}

fn solid_angle(row: u32, width: u32, height: u32) -> f64 {
    let edge = |k: u32| (PI * f64::from(k) / f64::from(height)).cos();
    TAU / f64::from(width) * (edge(row) - edge(row + 1))
}

/// Midpoint sum of `f` over the sphere, with exact solid angles.
fn integrate(columns: u32, rows: u32, f: impl Fn(Vec3) -> [f64; 3] + Sync) -> [f64; 3] {
    let lines: Vec<[f64; 3]> = (0..rows)
        .into_par_iter()
        .map(|row| {
            let omega = solid_angle(row, columns, rows);
            let mut sum = [0.0; 3];
            for column in 0..columns {
                let dir = direction(f64::from(column) + 0.5, f64::from(row) + 0.5, columns, rows);
                for (total, value) in sum.iter_mut().zip(f(dir)) {
                    *total += value * omega;
                }
            }
            sum
        })
        .collect();
    lines.iter().fold([0.0; 3], |sum, line| {
        [sum[0] + line[0], sum[1] + line[1], sum[2] + line[2]]
    })
}

/// `n * n` stratified samples as `(u, v)`.
fn strata(n: u32) -> impl Iterator<Item = (f32, f32)> {
    (0..n * n).map(move |i| {
        (
            ((i % n) as f32 + 0.5) / n as f32,
            ((i / n) as f32 + 0.5) / n as f32,
        )
    })
}

fn map_of(width: u32, height: u32, f: impl Fn(u32, u32) -> Vec3) -> EnvMap {
    let pixels = (0..width * height)
        .map(|i| f(i % width, i / width))
        .collect();
    EnvMap::from_pixels(width, height, pixels).unwrap()
}

/// A blue sky that brightens to the horizon, dark ground and a small sun.
fn sunny_sky() -> EnvMap {
    map_of(64, 32, |x, y| {
        if (20..22).contains(&x) && (8..10).contains(&y) {
            Vec3::new(4000.0, 3500.0, 2600.0)
        } else if y < 16 {
            Vec3::new(0.1, 0.2, 0.6).lerp(Vec3::new(0.9, 0.8, 0.7), y as f32 / 15.0)
        } else {
            Vec3::new(0.08, 0.06, 0.04)
        }
    })
}

/// Varied values with a block and whole rows without light.
fn patchy() -> EnvMap {
    map_of(16, 12, |x, y| {
        if y >= 8 || (x < 6 && y < 5) {
            Vec3::ZERO
        } else {
            Vec3::splat(((x * 7 + y * 13) % 11) as f32 + 0.25)
        }
    })
}

#[test]
fn reference_encoders_are_read_exactly() {
    for (name, file) in [
        ("hdr", REFERENCE_HDR),
        ("exr half rle", REFERENCE_EXR_HALF_RLE),
        ("exr float rle", REFERENCE_EXR_FLOAT_RLE),
    ] {
        let map = EnvMap::from_bytes(&unhex(file)).unwrap();
        assert_eq!((map.width(), map.height()), (16, 3), "{name}");
        for y in 0..3 {
            for x in 0..16 {
                let texel = map.texel(x, y).unwrap();
                assert_eq!(bits(texel), bits(reference_pixel(x, y)), "{name} {x} {y}");
            }
        }
        assert!(map.texel(16, 0).is_none() && map.texel(0, 3).is_none());
    }
}

#[test]
fn radiance_scanlines_decode_flat_and_with_runs() {
    // Widths below 8 have no run length form.
    for (width, height, runs) in [
        (1, 1, false),
        (7, 3, false),
        (8, 2, false),
        (8, 2, true),
        (300, 3, true),
        (300, 3, false),
        (0x1234, 2, true),
    ] {
        let pixels = rgbe_pattern(width, height);
        let map = EnvMap::from_bytes(&hdr(width, &pixels, runs)).unwrap();
        for (i, &pixel) in pixels.iter().enumerate() {
            let texel = map.texel((i % width) as u32, (i / width) as u32).unwrap();
            assert_eq!(bits(texel), bits(decoded(pixel)), "{width} {runs} {i}");
        }
    }
    // The extremes of the exponent stay finite, and no exponent means black.
    let pixels = [[255, 255, 255, 255], [255, 128, 0, 1], [9, 9, 9, 0]];
    let map = EnvMap::from_bytes(&hdr(3, &pixels, false)).unwrap();
    for (x, &pixel) in pixels.iter().enumerate() {
        let texel = map.texel(x as u32, 0).unwrap();
        assert!(texel.is_finite());
        assert_eq!(bits(texel), bits(decoded(pixel)));
    }
}

#[test]
fn openexr_layouts_decode() {
    // Values that half and float hold exactly, with repeats that run length coding shrinks.
    let value = |x: usize, y: usize, name: &str| match name {
        "R" => (x / 16) as f32 * 0.5,
        "G" => y as f32 + 1.0,
        "B" => 1024.0 - (x % 5) as f32,
        _ => -1.0,
    };
    let mut layouts = Vec::new();
    for kind in [HALF, FLOAT] {
        for compression in [0, 1] {
            layouts.push(Exr::rgb(100, 4, kind, compression));
        }
    }
    let mut extra = Exr::rgb(100, 4, HALF, 1);
    extra.channels = vec![
        ("A", HALF),
        ("B", FLOAT),
        ("G", HALF),
        ("R", FLOAT),
        ("id", UINT),
    ];
    extra.line_order = 1;
    extra.origin = (-7, 40);
    extra.version = 0x402;
    layouts.push(extra);
    for (index, layout) in layouts.iter().enumerate() {
        let file = layout.write(value);
        let map = EnvMap::from_bytes(&file).unwrap();
        for y in 0..4 {
            for x in 0..100 {
                let expected = Vec3::new(value(x, y, "R"), value(x, y, "G"), value(x, y, "B"));
                let texel = map.texel(x as u32, y as u32).unwrap();
                assert_eq!(bits(texel), bits(expected), "layout {index} at {x} {y}");
            }
        }
    }
    // Run length coding did shrink the lines, so it was read.
    assert!(layouts[1].write(value).len() < layouts[0].write(value).len());
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Invalid,
    Unsupported,
    TooLarge,
}

#[track_caller]
fn refused(file: &[u8], kind: Kind) {
    let error = EnvMap::from_bytes(file).expect_err("the file was accepted");
    let found = match error {
        EnvMapError::Invalid(_) => Kind::Invalid,
        EnvMapError::Unsupported(_) => Kind::Unsupported,
        EnvMapError::TooLarge(_) => Kind::TooLarge,
        EnvMapError::Io(_) => panic!("{error}"),
    };
    assert_eq!(found, kind, "{error}");
}

#[test]
fn bad_radiance_files_are_errors() {
    let pixel = [128u8, 64, 32, 130];
    let text = |header: &str, data: &[u8]| [header.as_bytes(), data].concat();
    let sized = |size: &str| {
        text(
            &format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n{size}\n"),
            &pixel.repeat(4),
        )
    };
    assert!(EnvMap::from_bytes(&sized("-Y 2 +X 2")).is_ok());

    refused(b"", Kind::Unsupported);
    refused(b"P6\n1 1\n255\n", Kind::Unsupported);
    refused(b"#?RADIANCE\n\n-Y 1 +X 1\n\x80\x80\x80\x80", Kind::Invalid);
    refused(
        &text("#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n", &pixel),
        Kind::Unsupported,
    );
    refused(
        &text(
            "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n",
            &pixel,
        ),
        Kind::Invalid,
    );
    // A header that never ends, and one that ends past the limit.
    refused(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n", Kind::Invalid);
    let comment = "#".repeat(MAX_HEADER_BYTES);
    refused(
        &text(
            &format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n{comment}\n\n-Y 1 +X 1\n"),
            &pixel,
        ),
        Kind::Invalid,
    );
    for size in ["+Y 2 +X 2", "-Y 2 -X 2", "+X 2 -Y 2"] {
        refused(&sized(size), Kind::Unsupported);
    }
    for size in [
        "",
        "-Y 2",
        "-Y 2 +X",
        "-Y 2 +X 2 ",
        "-Y  2 +X 2",
        "-Y +2 +X 2",
        "-Y -2 +X 2",
        "-Y 2 +X 99999999999",
        "-Y 0 +X 2",
        "-Y 2 +X 0",
        "-Z 2 +X 2",
    ] {
        refused(&sized(size), Kind::Invalid);
    }
    // Too wide, too tall, and too many texels though each side is allowed.
    for size in [
        "-Y 1 +X 16385",
        "-Y 8193 +X 1",
        "-Y 8192 +X 16384",
        "-Y 4294967295 +X 4294967295",
    ] {
        refused(&sized(size), Kind::TooLarge);
    }
    // The largest map without its data is refused before any memory is taken for it.
    refused(&sized("-Y 4096 +X 8192"), Kind::Invalid);
    // Data after the last scanline.
    refused(&[sized("-Y 2 +X 2"), vec![0]].concat(), Kind::Invalid);
    // Run length coding from before 1991.
    let old = [pixel, [1, 1, 1, 1]].concat();
    refused(
        &text("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n", &old),
        Kind::Unsupported,
    );

    let encoded = |body: &[u8]| {
        text(
            "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n",
            &[body, &[0; 16]].concat(),
        )
    };
    // Another width in the scanline than in the header.
    refused(&encoded(&[2, 2, 0, 9, 136, 1]), Kind::Invalid);
    // A literal of no values would never finish the line.
    refused(&encoded(&[2, 2, 0, 8, 0, 0]), Kind::Invalid);
    // A run and a literal past the end of the line.
    refused(&encoded(&[2, 2, 0, 8, 137, 1]), Kind::Invalid);
    refused(&encoded(&[2, 2, 0, 8, 9, 1]), Kind::Invalid);
}

/// Position of the first chunk of a file without compression.
fn first_chunk(file: &[u8], layout: &Exr) -> usize {
    let table = layout.header().len();
    u64::from_le_bytes(file[table..table + 8].try_into().unwrap()) as usize
}

#[test]
fn bad_openexr_files_are_errors() {
    let good = |_: usize, _: usize, _: &str| 1.0;
    for kind in [HALF, FLOAT] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let file = Exr::rgb(4, 2, kind, 0).write(
                |x, _, name| {
                    if x == 3 && name == "G" {
                        bad
                    } else {
                        1.0
                    }
                },
            );
            refused(&file, Kind::Invalid);
        }
    }
    // Negative zero is zero.
    let zero = Exr::rgb(4, 2, FLOAT, 0).write(|_, _, _| -0.0);
    let zero = EnvMap::from_bytes(&zero).unwrap();
    assert_eq!(bits(zero.texel(0, 0).unwrap()), [0; 3]);

    let with = |change: fn(&mut Exr), kind: Kind| {
        let mut layout = Exr::rgb(4, 2, HALF, 0);
        change(&mut layout);
        refused(&layout.write(good), kind);
    };
    for version in [1, 3, 0x202, 0x802, 0x1002] {
        let mut layout = Exr::rgb(4, 2, HALF, 0);
        layout.version = version;
        refused(&layout.write(good), Kind::Unsupported);
    }
    for compression in 2..=9 {
        let mut layout = Exr::rgb(4, 2, HALF, 0);
        layout.compression = compression;
        refused(&layout.write(good), Kind::Unsupported);
    }
    with(|e| e.compression = 200, Kind::Invalid);
    with(|e| e.line_order = 2, Kind::Unsupported);
    with(|e| e.channels = vec![("Y", HALF)], Kind::Unsupported);
    with(
        |e| e.channels = vec![("B", HALF), ("R", HALF)],
        Kind::Unsupported,
    );
    with(
        |e| e.channels = vec![("B", UINT), ("G", HALF), ("R", HALF)],
        Kind::Unsupported,
    );
    with(
        |e| e.channels = vec![("R", HALF), ("G", HALF), ("B", HALF)],
        Kind::Invalid,
    );
    with(
        |e| e.channels = vec![("B", HALF), ("G", HALF), ("R", HALF), ("R", HALF)],
        Kind::Invalid,
    );
    with(|e| e.channels[0].1 = 3, Kind::Invalid);
    with(|e| e.width = 0, Kind::Invalid);
    with(
        |e| {
            e.channels = vec![("B", HALF), ("G", HALF), ("R", HALF)];
            const NAMES: [&str; 30] = [
                "a00", "a01", "a02", "a03", "a04", "a05", "a06", "a07", "a08", "a09", "a10", "a11",
                "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23",
                "a24", "a25", "a26", "a27", "a28", "a29",
            ];
            e.channels.extend(NAMES.map(|name| (name, HALF)));
        },
        Kind::TooLarge,
    );

    // Sizes that are only declared.
    let header_only = |width, height| {
        let mut layout = Exr::rgb(4, 2, FLOAT, 1);
        (layout.width, layout.height) = (width, height);
        layout.header()
    };
    refused(&header_only(16_385, 1), Kind::TooLarge);
    refused(&header_only(1, 8_193), Kind::TooLarge);
    refused(&header_only(16_384, 8_192), Kind::TooLarge);
    refused(&header_only(1 << 30, 1 << 30), Kind::TooLarge);
    refused(&header_only(8_192, 4_096), Kind::Invalid);

    let layout = Exr::rgb(4, 2, HALF, 0);
    let file = layout.write(good);
    let chunk = first_chunk(&file, &layout);
    let table = layout.header().len();
    let patched = |at: usize, bytes: &[u8]| {
        let mut file = file.clone();
        file[at..at + bytes.len()].copy_from_slice(bytes);
        file
    };
    // An offset outside the chunks, a wrong y and wrong lengths.
    refused(&patched(table, &0u64.to_le_bytes()), Kind::Invalid);
    refused(&patched(table, &u64::MAX.to_le_bytes()), Kind::Invalid);
    refused(&patched(chunk, &1i32.to_le_bytes()), Kind::Invalid);
    for len in [-1i32, 0, 23, 25, i32::MAX] {
        refused(&patched(chunk + 4, &len.to_le_bytes()), Kind::Invalid);
    }
    // A negative attribute length, and a data window that differs from the display window.
    let find = |name: &[u8]| file.windows(name.len()).position(|w| w == name).unwrap() + name.len();
    let channels = find(b"channels\0chlist\0");
    refused(&patched(channels, &(-1i32).to_le_bytes()), Kind::Invalid);
    let window = find(b"dataWindow\0box2i\0") + 4;
    refused(&patched(window, &1i32.to_le_bytes()), Kind::Unsupported);
    // A missing attribute.
    refused(&patched(find(b"com") - 3, b"x"), Kind::Invalid);
    let order = find(b"lineOrder\0") - 10;
    refused(&patched(order, b"x"), Kind::Invalid);

    // Runs that are too long or too short for their line.
    let layout = Exr::rgb(64, 1, HALF, 1);
    let file = layout.write(good);
    let chunk = first_chunk(&file, &layout);
    let with_data = |data: &[u8]| {
        let mut bad = file[..chunk + 4].to_vec();
        bad.extend((data.len() as i32).to_le_bytes());
        bad.extend(data);
        // Room for the size check, which runs before the chunks are read.
        bad.resize(bad.len() + 64, 0);
        bad
    };
    // 384 bytes that are all zero after the predictor: a 0, and then differences of 0.
    let zeros = |last: &[u8]| [&[0, 0, 127, 128, 127, 128][..], last].concat();
    let map = EnvMap::from_bytes(&with_data(&zeros(&[126, 128]))).unwrap();
    assert_eq!(map.texel(63, 0), Some(Vec3::ZERO));
    for (last, reason) in [
        (&[127, 128][..], "past the end"),
        (&[0x80, 1], "past the end"),
        (&[125, 128], "too few values"),
        (&[126], "ends too early"),
        (&[0x81, 1], "ends too early"),
    ] {
        let error = EnvMap::from_bytes(&with_data(&zeros(last))).unwrap_err();
        assert!(error.to_string().contains(reason), "{last:?}: {error}");
    }
}

#[test]
fn truncated_and_damaged_files_never_panic() {
    let pixels = rgbe_pattern(40, 3);
    let value = |x: usize, y: usize, _: &str| (x / 8 + y) as f32;
    let files = [
        hdr(40, &pixels, true),
        hdr(40, &pixels, false),
        Exr::rgb(12, 3, HALF, 1).write(value),
        Exr::rgb(12, 3, FLOAT, 0).write(value),
        unhex(REFERENCE_HDR),
        unhex(REFERENCE_EXR_HALF_RLE),
    ];
    for file in &files {
        assert!(EnvMap::from_bytes(file).is_ok());
        for len in 0..file.len() {
            assert!(EnvMap::from_bytes(&file[..len]).is_err(), "prefix {len}");
        }
        for at in 0..file.len() {
            for byte in [0, 1, 0x7f, 0x80, 0xff, file[at] ^ 1] {
                let mut damaged = file.clone();
                damaged[at] = byte;
                if let Ok(map) = EnvMap::from_bytes(&damaged) {
                    let (dir, radiance, pdf) = map.sample_direction(0.5, 0.5);
                    assert!(dir.is_finite() && radiance.is_finite() && pdf >= 0.0);
                }
            }
        }
    }
}

#[test]
fn values_and_files_are_checked_before_use() {
    let invalid = |result: Result<EnvMap, EnvMapError>| {
        assert!(matches!(result, Err(EnvMapError::Invalid(_))), "{result:?}");
    };
    for bad in [f32::NAN, f32::INFINITY, -1.0] {
        invalid(EnvMap::from_pixels(1, 1, vec![Vec3::new(0.0, bad, 0.0)]));
    }
    invalid(EnvMap::from_pixels(2, 2, vec![Vec3::ONE; 3]));
    invalid(EnvMap::from_pixels(0, 2, Vec::new()));
    for (width, height) in [(16_385, 1), (1, 8_193), (16_384, 8_192)] {
        assert!(matches!(
            EnvMap::from_pixels(width, height, Vec::new()),
            Err(EnvMapError::TooLarge(_))
        ));
    }

    let folder = std::env::temp_dir().join(format!("symplect3d-envmap-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    invalid(EnvMap::load(&folder));
    assert!(matches!(
        EnvMap::load(folder.join("missing.hdr")),
        Err(EnvMapError::Io(_))
    ));
    let path = folder.join("small.hdr");
    std::fs::write(&path, unhex(REFERENCE_HDR)).unwrap();
    assert_eq!(EnvMap::load(&path).unwrap().width(), 16);
    // A sparse file takes no space, and its length is checked before it is read.
    let path = folder.join("long.hdr");
    std::fs::File::create(&path)
        .unwrap()
        .set_len(MAX_FILE_BYTES + 1)
        .unwrap();
    assert!(matches!(EnvMap::load(&path), Err(EnvMapError::TooLarge(_))));
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn directions_meet_the_texels_of_their_place() {
    let map = map_of(8, 4, |x, y| Vec3::new(x as f32 + 1.0, y as f32 + 1.0, 0.0));
    let close = |dir: Vec3, x: f32, y: f32| {
        let found = map.sample(dir);
        let expected = Vec3::new(x, y, 0.0);
        assert!(found.abs_diff_eq(expected, 1e-4), "{dir}: {found}");
    };
    // The centers of the texels.
    for x in 0..8 {
        for y in 0..4 {
            let dir = direction(f64::from(x) + 0.5, f64::from(y) + 0.5, 8, 4);
            close(dir, x as f32 + 1.0, y as f32 + 1.0);
            close(dir * 7.5, x as f32 + 1.0, y as f32 + 1.0);
        }
    }
    // Forward is the middle of the picture and +X lies to its right.
    close(Vec3::NEG_Z, 4.5, 2.5);
    close(Vec3::X, 6.5, 2.5);
    close(Vec3::NEG_X, 2.5, 2.5);
    // The seam behind blends the last and the first column.
    close(Vec3::Z, 4.5, 2.5);
    close(Vec3::new(-0.0, 0.0, 1.0), 4.5, 2.5);
    close(direction(0.25, 2.0, 8, 4), 0.25 * 8.0 + 0.75, 2.5);
    close(direction(7.75, 2.0, 8, 4), 0.75 * 8.0 + 0.25, 2.5);
    // The poles stop at the outer rows.
    assert!((map.sample(Vec3::Y).y - 1.0).abs() < 1e-6);
    assert!((map.sample(Vec3::NEG_Y).y - 4.0).abs() < 1e-6);
    for dir in [Vec3::ZERO, Vec3::NAN, Vec3::new(f32::INFINITY, 0.0, 0.0)] {
        assert_eq!(map.sample(dir), Vec3::ZERO);
        assert_eq!(map.pdf(dir), 0.0);
        assert_eq!(map.luminance_irradiance(dir), 0.0);
    }

    // A quarter turn carries what was ahead to the right.
    let turned = map
        .clone()
        .with_yaw_offset(std::f32::consts::FRAC_PI_2)
        .unwrap();
    assert!(turned
        .sample(Vec3::X)
        .abs_diff_eq(map.sample(Vec3::NEG_Z), 1e-4));
    assert!(turned
        .sample(Vec3::Z)
        .abs_diff_eq(map.sample(Vec3::X), 1e-4));
    let ahead = direction(4.5, 1.5, 8, 4);
    let right = direction(6.5, 1.5, 8, 4);
    assert!((turned.pdf(right) - map.pdf(ahead)).abs() < 1e-6);
    // Whole turns change nothing, and a new offset replaces the old one.
    let back = turned.with_yaw_offset(2.0 * std::f32::consts::TAU).unwrap();
    let dir = Vec3::new(0.3, 0.4, -0.5);
    assert!(back.sample(dir).abs_diff_eq(map.sample(dir), 1e-4));
}

#[test]
fn a_constant_map_is_uniform_over_the_sphere() {
    // Weights without the solid angle of the rows would favor the poles.
    for (width, height) in [(1, 1), (2, 2), (16, 8), (7, 33), (16_384, 2), (2, 8_192)] {
        let map = map_of(width, height, |_, _| Vec3::splat(3.0));
        for (u, v) in strata(32) {
            let (dir, radiance, pdf) = map.sample_direction(u, v);
            assert!((dir.length() - 1.0).abs() < 1e-6);
            assert!(radiance.abs_diff_eq(Vec3::splat(3.0), 1e-5));
            // The density counts whole numbers of 2^-24, so it can be two of them off
            // in the row and in the column.
            let (_, row) = texel_of(&map, dir, 0.0);
            let row_share = solid_angle(row, width, height) * f64::from(width) / (4.0 * PI);
            let grid = 2.0 / f64::from(1 << 24);
            let allowed = 2e-6 + grid / row_share + grid * f64::from(width);
            assert!(
                (f64::from(pdf) * 4.0 * PI - 1.0).abs() < allowed,
                "{width} x {height}: {pdf}"
            );
        }
    }
}

#[test]
fn a_black_map_is_sampled_uniformly() {
    let map = map_of(8, 4, |_, _| Vec3::ZERO)
        .with_yaw_offset(1.3)
        .unwrap();
    let uniform = (0.25 / PI) as f32;
    let (mut mean, mut square) = (Vec3::ZERO, Vec3::ZERO);
    let n = 64;
    for (u, v) in strata(n) {
        let (dir, radiance, pdf) = map.sample_direction(u, v);
        assert_eq!(radiance, Vec3::ZERO);
        assert_eq!(pdf.to_bits(), uniform.to_bits());
        assert_eq!(map.pdf(dir).to_bits(), uniform.to_bits());
        assert!((dir.length() - 1.0).abs() < 1e-6);
        mean += dir / (n * n) as f32;
        square += dir * dir / (n * n) as f32;
    }
    assert!(mean.length() < 1e-3, "{mean}");
    assert!(square.abs_diff_eq(Vec3::splat(1.0 / 3.0), 1e-3), "{square}");
    assert_eq!(map.luminance_irradiance(Vec3::Y), 0.0);
}

#[test]
fn the_pdf_integrates_to_one() {
    for (map, yaw) in [
        (sunny_sky(), 0.0),
        (patchy(), 0.0),
        (patchy(), 2.0),
        (map_of(1, 1, |_, _| Vec3::ONE), 0.5),
        (map_of(2, 3, |x, y| Vec3::splat((x * y) as f32)), -1.0),
    ] {
        let map = map.with_yaw_offset(yaw).unwrap();
        let (columns, rows) = (map.width() * 64, map.height() * 8);
        let [total, ..] = integrate(columns, rows, |dir| [f64::from(map.pdf(dir)), 0.0, 0.0]);
        // Columns of the sum do not line up with texels that are turned.
        let tolerance = if yaw == 0.0 { 1e-6 } else { 2e-2 / 8.0 };
        assert!((total - 1.0).abs() < tolerance, "{total} at yaw {yaw}");
    }
}

#[test]
fn samples_follow_the_pdf() {
    for yaw in [0.0f32, 1.0, -2.5] {
        let map = patchy().with_yaw_offset(yaw).unwrap();
        let yaw = f64::from(yaw);
        let (width, height) = (map.width(), map.height());
        let mut counts = vec![0u32; (width * height) as usize];
        let n = 512;
        for (u, v) in strata(n) {
            let (dir, radiance, pdf) = map.sample_direction(u, v);
            assert_eq!(pdf.to_bits(), map.pdf(dir).to_bits());
            assert_eq!(bits(radiance), bits(map.sample(dir)));
            assert!(pdf > 0.0 && pdf.is_finite(), "{dir}");
            let (x, y) = texel_of(&map, dir, yaw);
            counts[(y * width + x) as usize] += 1;
        }
        let mut sum = 0.0;
        for y in 0..height {
            for x in 0..width {
                let turn = yaw / TAU * f64::from(width);
                let center =
                    direction(f64::from(x) + 0.5 + turn, f64::from(y) + 0.5, width, height);
                let expected = f64::from(map.pdf(center)) * solid_angle(y, width, height);
                let found = f64::from(counts[(y * width + x) as usize]) / f64::from(n * n);
                assert!(
                    (found - expected).abs() < 1.0 / f64::from(n),
                    "texel {x} {y}: {found} for {expected}"
                );
                sum += expected;
            }
        }
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
    }
}

/// Every `f32` below 1 next to the places where `sample_direction(u, v)` jumps to another
/// texel, found by bisection along one of the two numbers.
fn jumps(map: &EnvMap, fixed: f32, along_v: bool) -> Vec<f32> {
    let at = |t: f32| {
        let (u, v) = if along_v { (fixed, t) } else { (t, fixed) };
        texel_of(map, map.sample_direction(u, v).0, 0.0)
    };
    let last = 1.0 - f32::EPSILON / 2.0;
    let mut found = vec![0.0, last];
    let steps = 256;
    let mut low = 0.0f32;
    for i in 1..=steps {
        let high = (i as f32 / steps as f32).min(last);
        let (mut a, mut b) = (low, high);
        if at(a) != at(b) {
            while a.to_bits() + 1 < b.to_bits() {
                let middle = f32::from_bits(a.to_bits() / 2 + b.to_bits() / 2 + 1);
                let middle = middle.clamp(f32::from_bits(a.to_bits() + 1), b);
                let middle = if middle == b {
                    f32::from_bits(b.to_bits() - 1)
                } else {
                    middle
                };
                if at(middle) == at(a) {
                    a = middle;
                } else {
                    b = middle;
                }
            }
            found.extend([a, b]);
        }
        low = high;
    }
    found
}

#[test]
fn samples_at_the_edges_of_the_light_keep_their_pdf() {
    // Lone texels in the dark, so that most edges of their light border on no light.
    let lone = |width: u32, height: u32| {
        map_of(width, height, move |x, y| {
            let lit = (x == width / 3 && y == height / 3)
                || (x == width - 1 && y == height - 1)
                || (x == 0 && y == 0)
                || (x == width / 2 && y == height * 2 / 3);
            Vec3::splat(if lit { 100.0 } else { 0.0 })
        })
    };
    for (width, height) in [(64, 32), (1024, 512), (16_384, 8), (8, 8_192), (31, 17)] {
        for yaw in [0.0, 0.7] {
            let map = lone(width, height).with_yaw_offset(yaw).unwrap();
            let check = |u: f32, v: f32| {
                let (dir, radiance, pdf) = map.sample_direction(u, v);
                assert!(
                    pdf > 0.0 && pdf.is_finite(),
                    "{width} x {height} yaw {yaw}: ({u}, {v}) gives {dir} with pdf {pdf}"
                );
                assert!(radiance.is_finite() && radiance.min_element() >= 0.0);
            };
            let ends = [0.0, 0.25, 0.5, 1.0 - f32::EPSILON / 2.0];
            for u in ends {
                for v in ends {
                    check(u, v);
                }
            }
            if yaw == 0.0 {
                for fixed in ends {
                    for v in jumps(&map, fixed, true) {
                        check(fixed, v);
                    }
                    for u in jumps(&map, fixed, false) {
                        check(u, fixed);
                    }
                }
            }
        }
    }
    // Numbers outside [0, 1) count as the nearest end.
    let map = patchy();
    let same = |a: (f32, f32), b: (f32, f32)| {
        assert_eq!(
            map.sample_direction(a.0, a.1),
            map.sample_direction(b.0, b.1)
        );
    };
    let last = 1.0 - f32::EPSILON / 2.0;
    same((f32::NAN, -3.0), (0.0, 0.0));
    same((1.0, f32::INFINITY), (last, last));
}

/// The estimate of the integral of `radiance * weight` from `count` samples of the R2
/// low discrepancy sequence.
fn estimate(map: &EnvMap, count: u32, weight: impl Fn(Vec3) -> f64) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for i in 0..count {
        let place = |step: f64| (0.5 + f64::from(i) * step).fract() as f32;
        let (dir, radiance, pdf) =
            map.sample_direction(place(0.754_877_666_246_693), place(0.569_840_290_998_053));
        for (total, value) in sum.iter_mut().zip(radiance.to_array()) {
            *total += f64::from(value) * weight(dir) / f64::from(pdf) / f64::from(count);
        }
    }
    sum
}

/// The largest relative error of the three channels.
fn worst_error(found: [f64; 3], expected: [f64; 3]) -> f64 {
    (0..3).fold(0.0, |worst, c| {
        worst.max((found[c] - expected[c]).abs() / expected[c])
    })
}

/// Maps whose light is hard to find, with a name.
fn lit_maps() -> [(&'static str, EnvMap); 5] {
    let lone_sun = map_of(64, 32, |x, y| {
        Vec3::splat(if x == 40 && y == 6 { 5000.0 } else { 0.0 })
    });
    let polar_lights = map_of(32, 16, |x, y| {
        if (y == 0 && x < 4) || (y == 15 && x > 29) {
            Vec3::new(50.0, 20.0, 10.0)
        } else {
            Vec3::ZERO
        }
    });
    [
        ("sunny sky", sunny_sky()),
        ("lone sun", lone_sun),
        ("polar lights", polar_lights),
        ("patchy", patchy()),
        ("turned sky", sunny_sky().with_yaw_offset(2.2).unwrap()),
    ]
}

fn radiance_integral(map: &EnvMap, weight: impl Fn(Vec3) -> f64 + Sync) -> [f64; 3] {
    integrate(map.width() * 16, map.height() * 16, |dir| {
        map.sample(dir)
            .to_array()
            .map(|v| f64::from(v) * weight(dir))
    })
}

#[test]
fn estimates_from_4096_samples_match_the_integral() {
    for (name, map) in lit_maps() {
        let expected = radiance_integral(&map, |_| 1.0);
        let error = worst_error(estimate(&map, 4096, |_| 1.0), expected);
        assert!(error < 0.02, "{name}: {error}");
    }
}

/// A normal that turns away from a bright sun leaves few samples for the rest, so this
/// needs more of them. It would not converge at all if some light were never sampled.
#[test]
fn estimates_on_surfaces_converge_to_the_integral() {
    for (name, map) in lit_maps() {
        for normal in [Vec3::Y, Vec3::NEG_Y, Vec3::new(0.6, 0.3, -0.5).normalize()] {
            let weight = |dir: Vec3| f64::from(normal.dot(dir).max(0.0));
            let expected = radiance_integral(&map, weight);
            if expected.iter().any(|&v| v < 1e-3) {
                continue;
            }
            let error = worst_error(estimate(&map, 1 << 18, weight), expected);
            assert!(error < 0.002, "{name} {normal}: {error}");
        }
    }
}

#[test]
fn any_number_of_threads_gives_the_same_bits() {
    let file = hdr(64, &rgbe_pattern(64, 32), true);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let maps: Vec<EnvMap> = (0..threads)
                .into_par_iter()
                .map(|_| {
                    EnvMap::from_bytes(&file)
                        .unwrap()
                        .with_yaw_offset(0.9)
                        .unwrap()
                })
                .collect();
            let grid: Vec<(f32, f32)> = strata(64).collect();
            grid.par_iter()
                .enumerate()
                .map(|(i, &(u, v))| {
                    let map = &maps[i % maps.len()];
                    let (dir, radiance, pdf) = map.sample_direction(u, v);
                    let irradiance = map.luminance_irradiance(dir);
                    (
                        bits(dir),
                        bits(radiance),
                        pdf.to_bits(),
                        irradiance.to_bits(),
                    )
                })
                .collect::<Vec<_>>()
        })
    };
    let one = run(1);
    assert_eq!(one, run(4));
    assert_eq!(one, run(11));
}

#[test]
fn samples_have_the_same_bits_on_every_platform() {
    let map = patchy().with_yaw_offset(0.5).unwrap();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |value: f32| {
        hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100_0000_01b3);
    };
    for (u, v) in strata(32) {
        let (dir, radiance, pdf) = map.sample_direction(u, v);
        dir.to_array().into_iter().for_each(&mut add);
        radiance.to_array().into_iter().for_each(&mut add);
        add(pdf);
        add(map.luminance_irradiance(dir));
    }
    assert_eq!(hash, 0x543f_4fef_91d8_f21f, "{hash:#018x}");
}

#[test]
fn intensity_scales_the_light_and_not_the_pdf() {
    let map = sunny_sky();
    let double = map.clone().with_intensity(2.0).unwrap();
    for (u, v) in strata(16) {
        let (dir, radiance, pdf) = map.sample_direction(u, v);
        let (other, brighter, same) = double.sample_direction(u, v);
        assert_eq!(bits(dir), bits(other));
        assert_eq!(pdf.to_bits(), same.to_bits());
        assert_eq!(bits(brighter), bits(radiance * 2.0));
    }
    assert_eq!(double.texel(20, 8).unwrap().x, 8000.0);
    let normal = Vec3::new(0.0, 1.0, 0.0);
    assert_eq!(
        double.luminance_irradiance(normal),
        2.0 * map.luminance_irradiance(normal)
    );
    let dark = map.clone().with_intensity(0.0).unwrap();
    assert_eq!(dark.sample(Vec3::Y), Vec3::ZERO);
    for bad in [-1.0, f32::NAN, f32::INFINITY, f32::MAX] {
        assert!(map.clone().with_intensity(bad).is_err(), "{bad}");
    }
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(map.clone().with_yaw_offset(bad).is_err(), "{bad}");
    }
    assert!(map.clone().with_yaw_offset(f32::MAX).is_ok());
}

#[test]
fn luminance_irradiance_approximates_the_cosine_integral() {
    let normals = [
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::NEG_X,
        Vec3::NEG_Y,
        Vec3::NEG_Z,
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-0.5, 0.2, -0.8),
    ];
    // Light from a constant map is π times its luminance on every side.
    let white = map_of(64, 32, |_, _| Vec3::splat(2.0));
    for n in normals {
        let found = f64::from(white.luminance_irradiance(n));
        assert!((found / (2.0 * PI) - 1.0).abs() < 1e-3, "{n}: {found}");
    }
    // π times the brightest value does not fit in f32. It stays finite.
    let brightest = map_of(4, 2, |_, _| Vec3::splat(f32::MAX));
    assert_eq!(brightest.luminance_irradiance(Vec3::Y), f32::MAX);
    // A smooth map with light from one side, turned.
    let smooth = map_of(64, 32, |x, y| {
        let dir = direction(f64::from(x) + 0.5, f64::from(y) + 0.5, 64, 32);
        Vec3::new(
            1.0 + 0.8 * dir.x,
            1.0 + 0.5 * dir.y,
            1.0 - 0.6 * dir.z * dir.z,
        )
    })
    .with_yaw_offset(0.8)
    .unwrap();
    for n in normals {
        let n = n.normalize();
        let expected = integrate(512, 256, |dir| {
            let v = smooth.sample(dir).to_array().map(f64::from);
            let luminance = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
            [luminance * f64::from(n.dot(dir).max(0.0)), 0.0, 0.0]
        })[0];
        let found = f64::from(smooth.luminance_irradiance(n));
        assert!(
            (found / expected - 1.0).abs() < 0.01,
            "{n}: {found} for {expected}"
        );
    }
}

#[test]
fn a_dim_texel_beside_a_far_brighter_one_keeps_its_pdf_and_is_drawn() {
    // The running sum of the row swallows the green light: its steps are 1e-20 of the sum.
    let map = map_of(8, 1, |x, _| match x {
        0 => Vec3::X * 1e20,
        4 => Vec3::Y,
        _ => Vec3::ZERO,
    });
    let angle = PI / 8.0;
    let green = Vec3::new(angle.sin() as f32, 0.0, -angle.cos() as f32);
    assert_eq!(map.sample(green).x, 0.0);
    assert!(map.sample(green).y > 0.9);
    assert!(map.pdf(green) > 0.0);

    // The green light lies between the red light and its blur in the last column, which
    // holds the last 1/8 of the numbers for the azimuth.
    let drawn = (0..256_i32).find_map(|i| {
        let u = 0.875 + (i - 128) as f32 * f32::EPSILON / 2.0;
        let (dir, radiance, pdf) = map.sample_direction(u, 0.5);
        (radiance.x == 0.0 && radiance.y > 0.5).then_some((dir, pdf))
    });
    let (dir, pdf) = drawn.expect("the green light is never drawn");
    assert!(pdf > 0.0 && pdf == map.pdf(dir), "{pdf}");
}

#[test]
fn every_texel_is_drawn_as_often_as_its_pdf_says() {
    // All the numbers that a generator of 24 bits can give.
    const NUMBERS: u32 = 1 << 24;
    let number = |k: u32| k as f32 / NUMBERS as f32;
    // A far brighter light at one end of a single row, and of a single column.
    for (width, height) in [(4099, 1), (1, 1025)] {
        let map = map_of(width, height, |x, y| {
            if (x, y) == (0, 0) {
                Vec3::X * 1e20
            } else {
                Vec3::Y
            }
        });
        let count = width.max(height);
        // The first number whose sample lies in the texel `index` or beyond it.
        let first = |index: u32| {
            let (mut low, mut high) = (0, NUMBERS);
            while low < high {
                let middle = low.midpoint(high);
                let (u, v) = if height == 1 {
                    (number(middle), 0.5)
                } else {
                    (0.5, number(middle))
                };
                let (x, y) = texel_of(&map, map.sample_direction(u, v).0, 0.0);
                if x.max(y) < index {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low
        };
        let mut start = first(0);
        let mut sum = 0.0;
        for index in 0..count {
            let end = first(index + 1);
            let (x, y) = if height == 1 { (index, 0) } else { (0, index) };
            let center = direction(f64::from(x) + 0.5, f64::from(y) + 0.5, width, height);
            let mass = f64::from(map.pdf(center)) * solid_angle(y, width, height);
            let numbers = f64::from(end - start);
            let expected = mass * f64::from(NUMBERS);
            assert!(
                numbers > 0.0 && (numbers - expected).abs() < 0.01 + 1e-6 * expected,
                "{width} x {height}, texel {index}: {numbers} numbers for {expected}"
            );
            start = end;
            sum += mass;
        }
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
    }
}
