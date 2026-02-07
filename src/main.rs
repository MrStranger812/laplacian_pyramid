use anyhow::{Context, Result};
use image::{imageops, DynamicImage, GrayImage};
use ndarray::Array2;
use std::{fs, path::Path};

use laplacian_pyramid::{gaussian, visualize, convolve};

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
            out[[y, x]] = v;
        }
    }
    out
}

fn f64_to_gray(img_f64: &Array2<f64>) -> GrayImage {
    visualize::to_u8_clamped01(img_f64)
}

fn main() -> Result<()> {
    // --- 1. Setup ---
    let out_dir = Path::new("pyramid_out");
    fs::create_dir_all(out_dir)?;

    let num_levels = 4;
    let sigma = 1.0;
    let border = convolve::BorderMode::Reflect;

    // --- 2. Load and Prepare G_0 ---
    let img = image::open("F:\\University\\Vernis\\Graphics\\Images\\Lenna_(test_image).png")
        .context("Failed to open image")?;
    let gray = to_gray(&img);
    let g0 = gray_to_ndarray_f64(&gray);

    // This list will hold our Gaussian Pyramid
    let mut gaussian_pyramid: Vec<Array2<f64>> = Vec::with_capacity(num_levels);
    gaussian_pyramid.push(g0.clone());

    // Save G_0 (the original)
    let g0_path = out_dir.join("g_0_original.png");
    visualize::save_gray(&g0_path, &f64_to_gray(&g0))?;
    
    println!("Saved G_0: {}", g0_path.display());

    // --- 3. Build the rest of the Gaussian Pyramid ---
    let mut current_level = g0;
    let radius = gaussian::kernel_radius_for_sigma(sigma, 1);
    let kernel = gaussian::gaussian_1d(sigma, radius);
    println!("Using Gaussian kernel (sigma={}, radius={})", sigma, radius);

    for i in 1..num_levels {
        // A. Blur
        let blurred = convolve::convolve_separable(
            &current_level, 
            &kernel, 
            &kernel, 
            border
        );

        // B. Downsample
        let blurred_gray = f64_to_gray(&blurred);
        let (w, h) = blurred_gray.dimensions();
        
        // Note: w/2 and h/2 implies integer division (floor)
        let downsampled_gray = imageops::resize(
            &blurred_gray, 
            w / 2, 
            h / 2, 
            imageops::FilterType::Triangle 
        );
        
        let next_level = gray_to_ndarray_f64(&downsampled_gray);
        
        // Save
        let g_path = out_dir.join(format!("g_{}_downsampled.png", i));
        visualize::save_gray(&g_path, &downsampled_gray)?;
        println!("Saved G_{}: {}", i, g_path.display());

        gaussian_pyramid.push(next_level.clone());
        current_level = next_level;
    }
    println!("--- Gaussian Pyramid Complete ---");
    println!("Building Laplacian Pyramid...");
    // --- 4. Build Laplacian Pyramid ---
    // A Laplacian pyramid consists of difference images L_0...L_{n-2} 
    // AND the final Gaussian image L_{n-1} (which is just G_{n-1}).
    
    for i in 0..(num_levels - 1) {
        let g_current = &gaussian_pyramid[i];
        let g_next = &gaussian_pyramid[i + 1];

        // A. Upsample g_next to match g_current's size
        // We must use the dimensions of g_current because odd-dimension downsampling
        // is lossy (e.g., 5 -> 2, but 2*2 = 4 != 5).
        let g_next_gray = f64_to_gray(g_next);
        let (w, h) = (g_current.dim().1 as u32, g_current.dim().0 as u32);
        
        let upsampled_gray = imageops::resize(
            &g_next_gray, 
            w, 
            h, 
            imageops::FilterType::Triangle
        );
        let upsampled = gray_to_ndarray_f64(&upsampled_gray);

        // B. Compute Difference (Laplacian)
        // This results in values roughly between -1.0 and 1.0
        let laplacian = g_current - &upsampled;

        // C. Visualization
        // Since Laplacian has negative values, we use `to_u8_minmax` 
        // which normalizes the range [min, max] to [0, 255] for display.
        let l_vis = visualize::to_u8_minmax(&laplacian);
        
        let l_path = out_dir.join(format!("l_{}.png", i));
        visualize::save_gray(&l_path, &l_vis)?;
        println!("Saved L_{} (visualized): {}", i, l_path.display());
    }

    // --- 5. Save the Top of the Pyramid ---
    // The last level of the Laplacian pyramid is simply the last level of the Gaussian pyramid.
    // This is required if you ever want to reconstruct the original image.
    if let Some(last_gaussian) = gaussian_pyramid.last() {
        let last_idx = num_levels - 1;
        let top_path = out_dir.join(format!("l_{}_top.png", last_idx));
        
        // This is a standard image (0.0 to 1.0), so we use clamped01
        visualize::save_gray(&top_path, &f64_to_gray(last_gaussian))?;
        println!("Saved L_{} (Top/Gaussian): {}", last_idx, top_path.display());
    }
    Ok(())
}