# Laplacian Pyramids in Rust – Lecture Notes

These notes explain the theory and the Rust implementation of the Laplacian pyramid in `laplacian_pyramid/src/main.rs` and its helper modules `gaussian`, `convolve`, and `visualize`.

---

## 1. Gaussian and Laplacian Pyramids – Big Picture

### 1.1 Gaussian Pyramid

A **Gaussian pyramid** is a sequence of images $G_0, G_1, \dots, G_{N-1}$ where each level is a blurred and downsampled version of the previous one:

- $G_0$ is the original image.
- To get $G_{i+1}$ from $G_i$:
  1. Blur $G_i$ with a Gaussian kernel (low-pass filter).
  2. Downsample (reduce resolution).

Intuition: higher levels keep **large-scale structures** and discard fine details.

### 1.2 Laplacian Pyramid

A **Laplacian pyramid** is built from the Gaussian pyramid by storing **band-pass (detail) images**:

- For each level $i = 0, \dots, N-2$:
  \[
  L_i = G_i - \text{Upsample}(G_{i+1})
  \]
- Final level $L_{N-1}$ is just $G_{N-1}$ (the coarsest Gaussian image).

Intuition:
- $L_i$ keeps what is **lost** when going from $G_i$ to $G_{i+1}$.
- Together, $(L_0, \dots, L_{N-1})$ can reconstruct the original image.

---

## 2. From Image File to `Array2<f64>`

The program starts in `main()` by loading an image, converting it to grayscale, and then to an `ndarray::Array2<f64>`:

```rust
use image::{DynamicImage, GrayImage};
use ndarray::Array2;

fn to_gray(img: &DynamicImage) -> GrayImage {
    img.to_luma8()
}

fn gray_to_ndarray_f64(gray: &GrayImage) -> Array2<f64> {
    let (w, h) = gray.dimensions();
    let (w, h) = (w as usize, h as usize);
    let mut out = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let v = gray.get_pixel(x as u32, y as u32)[0] as f64 / 255.0;
            out[[y, x]] = v; // values in [0,1]
        }
    }
    out
}
```

Key points:
- `GrayImage` stores u8 pixels (0–255).
- `Array2<f64>` is used for math; pixels are normalized to $[0, 1]$.

---

## 3. Gaussian Filtering in 1D (Rust Module `gaussian`)

The code uses **separable Gaussian filtering**. Instead of a full 2D kernel, we build a 1D kernel and apply it horizontally then vertically.

### 3.1 Kernel Radius

```rust
pub fn kernel_radius_for_sigma(sigma: f64, min_radius: usize) -> usize {
    let kernel_radius = (3.0 * sigma).ceil() as usize;
    std::cmp::max(min_radius, kernel_radius)
}
```

- Rough rule: $\text{radius} \approx 3\sigma$ covers most of the Gaussian’s mass.
- Ensures kernel length is odd: `len = 2 * radius + 1`.

### 3.2 Gaussian 1D Kernel

```rust
pub fn gaussian_1d(sigma: f64, radius: usize) -> Vec<f64> {
    let len = 2 * radius + 1;
    if len == 1 { return vec![1.0]; }
    if !(sigma > 0.0) {
        let mut k = vec![0.0; len];
        k[radius] = 1.0; // delta kernel
        return k;
    }

    let denom = 2.0 * sigma * sigma;
    let mut k = Vec::with_capacity(len);
    for xi in -(radius as isize)..=(radius as isize) {
        let x = xi as f64;
        let gx = (-x * x / denom).exp(); // e^{-x^2 / (2 sigma^2)}
        k.push(gx);
    }

    // Normalize to sum to 1
    let sum: f64 = k.iter().sum();
    if sum > 0.0 {
        for v in &mut k {
            *v /= sum;
        }
    }
    k
}
```

Mathematically, for $x \in [-r, r]$:
\[
G(x) = \exp\left( -\frac{x^2}{2\sigma^2} \right), \quad
k[x] = \frac{G(x)}{\sum_{u=-r}^r G(u)}.
\]

---

## 4. Separable Convolution (Module `convolve`)

### 4.1 Border Handling

The convolution uses a `BorderMode` enum:

```rust
#[derive(Clone, Copy, Debug)]
pub enum BorderMode {
    Reflect,
    Replicate,
    Zero,
}
```

In `main.rs`, we choose:

```rust
let border = convolve::BorderMode::Reflect;
```

This means when the kernel goes out of bounds, indices are **reflected** back into the image (mirror-like), avoiding artificial dark borders.

### 4.2 Horizontal Convolution

```rust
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
                    BorderMode::Zero => { /* ... */ }
                    BorderMode::Replicate => { /* ... */ }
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
```

Conceptually, for each pixel $(x, y)$:
\[
\text{out}(y, x) = \sum_{i=-r}^{r} k[i] \cdot \text{sample}(y, x+i).
\]

### 4.3 Vertical & Separable Convolution

Vertical is analogous; separable convolution is:

```rust
pub fn convolve_separable(src: &Array2<f64>, kx: &[f64], ky: &[f64], border: BorderMode) -> Array2<f64> {
    let tmp = convolve_horizontal(src, kx, border);
    convolve_vertical(&tmp, ky, border)
}
```

Mathematically:
\[
I' = K_x * (K_y * I) \approx G_\sigma * I,
\]
where $G_\sigma$ is the 2D Gaussian constructed from 1D kernels $K_x, K_y$.

---

## 5. Building the Gaussian Pyramid (`main.rs`)

### 5.1 Setup

```rust
let num_levels = 4;
let sigma = 1.0;
let border = convolve::BorderMode::Reflect;

let img = image::open("...Lenna_(test_image).png")
    .context("Failed to open image")?;
let gray = to_gray(&img);
let g0 = gray_to_ndarray_f64(&gray);

let mut gaussian_pyramid: Vec<Array2<f64>> = Vec::with_capacity(num_levels);
gaussian_pyramid.push(g0.clone());
```

- `num_levels`: how many pyramid levels $G_0\dots G_{N-1}$.
- `g0` is stored as the base of the Gaussian pyramid.

### 5.2 Build Levels

```rust
let mut current_level = g0;
let radius = gaussian::kernel_radius_for_sigma(sigma, 1);
let kernel = gaussian::gaussian_1d(sigma, radius);

for i in 1..num_levels {
    // A. Blur
    let blurred = convolve::convolve_separable(
        &current_level,
        &kernel,
        &kernel,
        border,
    );

    // B. Downsample
    let blurred_gray = f64_to_gray(&blurred);
    let (w, h) = blurred_gray.dimensions();

    let downsampled_gray = imageops::resize(
        &blurred_gray,
        w / 2,
        h / 2,
        imageops::FilterType::Triangle,
    );

    let next_level = gray_to_ndarray_f64(&downsampled_gray);

    // Save and update
    gaussian_pyramid.push(next_level.clone());
    current_level = next_level;
}
```

Interpretation for each level:
1. **Blur**: apply Gaussian low-pass filter to remove high-frequency details.
2. **Downsample**: resize to half width and height (approx. $1/4$ pixels).

Formally, if $B$ is blur and $D$ is downsample operator:
\[
G_{i+1} = D\bigl(B(G_i)\bigr).
\]

---

## 6. Building the Laplacian Pyramid

Given Gaussian levels $G_0, G_1, \dots, G_{N-1}$, we construct Laplacian levels $L_0, \dots, L_{N-1}$.

### 6.1 Core Loop

```rust
for i in 0..(num_levels - 1) {
    let g_current = &gaussian_pyramid[i];
    let g_next = &gaussian_pyramid[i + 1];

    // A. Upsample g_next to match g_current's size
    let g_next_gray = f64_to_gray(g_next);
    let (w, h) = (g_current.dim().1 as u32, g_current.dim().0 as u32);

    let upsampled_gray = imageops::resize(
        &g_next_gray,
        w,
        h,
        imageops::FilterType::Triangle,
    );
    let upsampled = gray_to_ndarray_f64(&upsampled_gray);

    // B. Laplacian: difference image
    let laplacian = g_current - &upsampled;

    // C. Visualize and save
    let l_vis = visualize::to_u8_minmax(&laplacian);
    // save_gray(...)
}
```

Mathematically, for each $i = 0, \dots, N-2$:
\[
L_i = G_i - U(G_{i+1}),
\]
where $U$ is the upsampling (interpolation) operator used by `imageops::resize`.

- `laplacian` holds real-valued differences; it can be negative.
- `to_u8_minmax` rescales $[\min, \max] \to [0, 255]$ purely for visualization.

### 6.2 Top of the Pyramid

```rust
if let Some(last_gaussian) = gaussian_pyramid.last() {
    let last_idx = num_levels - 1;
    let top_path = out_dir.join(format!("l_{}_top.png", last_idx));
    visualize::save_gray(&top_path, &f64_to_gray(last_gaussian))?;
}
```

The top level $L_{N-1}$ is simply $G_{N-1}$ (no subtraction). It stores the **very low-frequency** content.

---

## 7. Reconstruction (Conceptual)

While the provided code only **builds** the Laplacian pyramid, you can **reconstruct** $G_0$ from $(L_0, \dots, L_{N-1})$ by reversing the process:

1. Start with $G'_{N-1} = L_{N-1}$ (top Gaussian).
2. For $i = N-2, \dots, 0$:
   \[
   G'_i = L_i + U(G'_{i+1}).
   \]

If the same blur/downsample and upsample operators are used consistently, $G'_0$ will closely match the original $G_0$.

In Rust-style pseudocode:

```rust
fn reconstruct(gaussian_top: Array2<f64>, laplacians: &[Array2<f64>]) -> Array2<f64> {
    let mut current = gaussian_top;
    for (i, l) in laplacians.iter().enumerate().rev() {
        // Upsample current to l's size, then add
        let up = upsample_to_size(&current, l.dim());
        current = l + &up;
    }
    current
}
```

(Here `upsample_to_size` would use the same `imageops::resize` trick as in `main.rs`.)

---

## 8. Why Use Laplacian Pyramids?

- **Multi-scale analysis**: study image structures at different scales.
- **Compression**: store low-frequency base image + sparse high-frequency details.
- **Blending and editing**: blend images smoothly at different scales (e.g., seamless cloning, panorama blending).

Your Rust implementation provides a clear and modular example:
- `gaussian.rs`: kernel generation.
- `convolve.rs`: separable convolution and border handling.
- `visualize.rs`: mapping floating-point arrays to displayable images.
- `main.rs`: orchestration of Gaussian and Laplacian pyramid construction.

These building blocks are reusable for many other multi-scale image processing algorithms.
