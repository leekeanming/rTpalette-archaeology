use anyhow::{Context, Result};
use clap::Parser;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::Serialize;
use std::{fs, path::Path};

#[derive(Parser, Debug)]
#[command(name = "rtpalette-archaeology", about = "Extract dominant colors from images")]
struct Cli {
    /// Folder containing images to scan
    #[arg(short, long, default_value = "./images")]
    input: String,

    /// Number of colors to extract per image
    #[arg(short = 'k', long, default_value_t = 6)]
    colors: usize,

    /// Output JSON file for palettes
    #[arg(short, long, default_value = "palettes.json")]
    output: String,
}

#[derive(Serialize, Debug)]
struct PaletteOut {
    filename: String,
    colors: Vec<[u8; 3]>,
}

fn is_image_extension(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()),
        Some(ext) if ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "bmp" || ext == "gif" || ext == "webp"
    )
}

fn sample_pixels(path: &Path, max_samples: usize) -> Result<Vec<[u8; 3]>> {
    let img = image::open(path).with_context(|| format!("Failed to open image: {:?}", path))?;
    let rgb = img.to_rgb8();

    // collect pixels
    let mut pixels: Vec<[u8; 3]> = rgb
        .pixels()
        .map(|p| [p[0], p[1], p[2]])
        .collect();

    // downsample if too many
    if pixels.len() > max_samples {
        let mut rng = StdRng::seed_from_u64(42);
        pixels.shuffle(&mut rng);
        pixels.truncate(max_samples);
    }

    Ok(pixels)
}

// Simple K-Means on RGB (no palette/kmeans_colors crate needed)
fn kmeans_rgb(pixels: &[[u8; 3]], k: usize, iterations: usize) -> Vec<[u8; 3]> {
    if pixels.is_empty() || k == 0 {
        return vec![];
    }

    let k = k.min(pixels.len());

    let mut rng = StdRng::seed_from_u64(42);
    let mut centroids: Vec<[f32; 3]> = pixels
        .choose_multiple(&mut rng, k)
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    let mut counts = vec![0usize; k];

    for _ in 0..iterations {
        let mut sums = vec![[0f32; 3]; k];
        counts.fill(0);

        for p in pixels {
            let pr = p[0] as f32;
            let pg = p[1] as f32;
            let pb = p[2] as f32;

            // find nearest centroid
            let mut best_i = 0usize;
            let mut best_d = f32::MAX;

            for (i, c) in centroids.iter().enumerate() {
                let dr = pr - c[0];
                let dg = pg - c[1];
                let db = pb - c[2];
                let d = dr * dr + dg * dg + db * db;

                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }

            sums[best_i][0] += pr;
            sums[best_i][1] += pg;
            sums[best_i][2] += pb;
            counts[best_i] += 1;
        }

        // update centroids
        for i in 0..k {
            if counts[i] > 0 {
                centroids[i][0] = sums[i][0] / counts[i] as f32;
                centroids[i][1] = sums[i][1] / counts[i] as f32;
                centroids[i][2] = sums[i][2] / counts[i] as f32;
            }
        }
    }

    // sort by cluster size (largest first)
    let mut idx: Vec<usize> = (0..k).collect();
    idx.sort_by_key(|&i| std::cmp::Reverse(counts[i]));

    idx.into_iter()
        .map(|i| {
            let c = centroids[i];
            [
                c[0].round().clamp(0.0, 255.0) as u8,
                c[1].round().clamp(0.0, 255.0) as u8,
                c[2].round().clamp(0.0, 255.0) as u8,
            ]
        })
        .collect()
}

fn main() -> Result<()> {
    let args = Cli::parse();

    let mut results: Vec<PaletteOut> = Vec::new();

    for entry in fs::read_dir(&args.input).with_context(|| format!("Cannot read folder: {}", args.input))? {
        let entry = entry?;
        let path = entry.path();

        if !path.is_file() || !is_image_extension(&path) {
            continue;
        }

        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let pixels = sample_pixels(&path, 10_000)?;
        let colors = kmeans_rgb(&pixels, args.colors, 12);

        results.push(PaletteOut { filename, colors });
    }

    let json = serde_json::to_string_pretty(&results)?;
    fs::write(&args.output, json)?;
    println!("Wrote {} palettes to {}", results.len(), args.output);

    Ok(())
}
