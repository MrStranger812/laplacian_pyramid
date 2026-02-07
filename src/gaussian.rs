
pub fn kernel_radius_for_sigma(sigma: f64, min_radius: usize) -> usize {
    let kernel_radius = (3.0 * sigma).ceil() as usize;
    std::cmp::max(min_radius, kernel_radius)
}
pub fn gaussian_1d(sigma: f64, radius: usize) -> Vec<f64> {
    let len = 2 * radius + 1;

    if len == 1 {
        return vec![1.0];
    }
    if !(sigma > 0.0) {
        let mut k = vec![0.0; len];
        k[radius] = 1.0;
        return k;
    }

    let denom = 2.0 * sigma * sigma;
    let mut k = Vec::with_capacity(len);
    for xi in -(radius as isize)..=(radius as isize) {
        let x = xi as f64;
        let gx = (-x * x / denom).exp();
        k.push(gx);
    }
    let sum: f64 = k.iter().sum();
    if sum > 0.0 {
        for v in &mut k {
            *v /= sum;
        }
    }
    k
}
pub fn gaussian_derivative_1d(sigma: f64, radius: usize) -> Vec<f64> {
    let len = 2 * radius + 1;
    if len == 1 || !(sigma > 0.0) {
        return vec![0.0; len];
    }

    let denom = 2.0 * sigma * sigma;
    let sigma2 = sigma * sigma;
    let mut k = Vec::with_capacity(len);
    for xi in -(radius as isize)..=(radius as isize) {
        let x = xi as f64;
        let g = (-x * x / denom).exp();
        let dg = -(x / sigma2) * g; 
        k.push(dg);
    }
    k
}
