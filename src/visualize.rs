use image::{GrayImage, Luma};
use ndarray::Array2;
use std::path::Path;

#[allow(dead_code)]
pub fn to_u8_minmax(img: &Array2<f64>) -> GrayImage {
	let (h, w) = img.dim();
	let mut min_v = f64::INFINITY;
	let mut max_v = f64::NEG_INFINITY;
	for v in img.iter() {
		if *v < min_v {
			min_v = *v;
		}
		if *v > max_v {
			max_v = *v;
		}
	}
	let range = max_v - min_v;
	let mut out = GrayImage::new(w as u32, h as u32);
	if !range.is_finite() || range <= 0.0 {
		// Flat or invalid; fill with zeros.
		return out;
	}
	for y in 0..h {
		for x in 0..w {
			let v = img[[y, x]];
			let n = ((v - min_v) / range * 255.0).clamp(0.0, 255.0) as u8;
			out.put_pixel(x as u32, y as u32, Luma([n]));
		}
	}
	out
}

#[allow(dead_code)]
pub fn to_u8_clamped01(img: &Array2<f64>) -> GrayImage {
	let (h, w) = img.dim();
	let mut out = GrayImage::new(w as u32, h as u32);
	for y in 0..h {
		for x in 0..w {
			let v = (img[[y, x]] * 255.0).clamp(0.0, 255.0) as u8;
			out.put_pixel(x as u32, y as u32, Luma([v]));
		}
	}
	out
}

#[allow(dead_code)]
pub fn angle_to_u8(angle: &Array2<f64>) -> GrayImage {
	let (h, w) = angle.dim();
	let mut out = GrayImage::new(w as u32, h as u32);
	// Map (-pi, pi] -> [0, 255]
	let two_pi = std::f64::consts::PI * 2.0;
	for y in 0..h {
		for x in 0..w {
			let a = angle[[y, x]];
			let n = (((a + std::f64::consts::PI) / two_pi) * 255.0).clamp(0.0, 255.0) as u8;
			out.put_pixel(x as u32, y as u32, Luma([n]));
		}
	}
	out
}

#[allow(dead_code)]
pub fn save_gray(path: &Path, gray: &GrayImage) -> image::ImageResult<()> {
	gray.save(path)
}
