use ndarray::Array2;

#[derive(Clone, Copy, Debug)]
pub enum BorderMode {
	Reflect,
	Replicate,
	Zero,
}

pub fn convolve_horizontal(src: &Array2<f64>, k: &[f64], border: BorderMode) -> Array2<f64> {
	let (h, w) = src.dim();
	let len = k.len();
	let r = len / 2; // assume odd length
	let mut out = Array2::<f64>::zeros((h, w));

	for y in 0..h {
		for x in 0..w {
			let mut acc = 0.0;
			for (i, &kv) in k.iter().enumerate() {
				let dx = i as isize - r as isize;
				let xs = x as isize + dx;
				let sample = match border {
					BorderMode::Zero => {
						if xs < 0 || xs >= w as isize {
							0.0
						} else {
							src[[y, xs as usize]]
						}
					}
					BorderMode::Replicate => {
						let xs = xs.clamp(0, (w as isize) - 1) as usize;
						src[[y, xs]]
					}
					BorderMode::Reflect => {
						let xs = reflect_index(xs, w);
						src[[y, xs]]
					}
				};
				acc += kv * sample;
			}
			out[[y, x]] = acc;
		}
	}
	out
}

pub fn convolve_vertical(src: &Array2<f64>, k: &[f64], border: BorderMode) -> Array2<f64> {
	let (h, w) = src.dim();
	let len = k.len();
	let r = len / 2; // assume odd length
	let mut out = Array2::<f64>::zeros((h, w));

	for y in 0..h {
		for x in 0..w {
			let mut acc = 0.0;
			for (i, &kv) in k.iter().enumerate() {
				let dy = i as isize - r as isize;
				let ys = y as isize + dy;
				let sample = match border {
					BorderMode::Zero => {
						if ys < 0 || ys >= h as isize {
							0.0
						} else {
							src[[ys as usize, x]]
						}
					}
					BorderMode::Replicate => {
						let ys = ys.clamp(0, (h as isize) - 1) as usize;
						src[[ys, x]]
					}
					BorderMode::Reflect => {
						let ys = reflect_index(ys, h);
						src[[ys, x]]
					}
				};
				acc += kv * sample;
			}
			out[[y, x]] = acc;
		}
	}
	out
}

pub fn convolve_separable(src: &Array2<f64>, kx: &[f64], ky: &[f64], border: BorderMode) -> Array2<f64> {
	let tmp = convolve_horizontal(src, kx, border);
	convolve_vertical(&tmp, ky, border)
}

#[inline]
fn reflect_index(i: isize, len: usize) -> usize {
	if len <= 1 {
		return 0;
	}
	let mut x = i;
	let n = len as isize;
	// Reflect without repeating edge value ("mirror"/Reflect-101)
	loop {
		if x < 0 {
			x = -x;
		} else if x >= n {
			x = 2 * (n - 1) - x;
		} else {
			break;
		}
	}
	x as usize
}