#![recursion_limit = "256"]
//! Replay Brush updates on a fixed sequence of real camera views.
use anyhow::{Result, ensure};
use brush_dataset::{
    config::LoadDataseConfig,
    load_dataset,
    scene::{Scene, SceneBatch, sample_to_tensor, view_to_sample_image},
};
use brush_render::{MainBackend, gaussian_splats::Splats};
use brush_train::{config::TrainConfig, eval::eval_stats, train::SplatTrainer};
use brush_vfs::BrushVfs;
use burn::{
    backend::{Autodiff, wgpu::WgpuDevice},
    module::AutodiffModule,
    prelude::Backend,
    tensor::Tensor,
};
use std::{env, fs, path::Path, sync::Arc};

type Model = Splats<MainBackend>;

async fn model(path: &Path, device: &WgpuDevice) -> Result<Model> {
    Ok(
        brush_serde::load_splat_from_ply(tokio::fs::File::open(path).await?, None, device.clone())
            .await?
            .splats,
    )
}

async fn save(dir: &Path, name: &str, splats: Model) -> Result<()> {
    fs::write(
        dir.join(format!("{name}.ply")),
        brush_serde::splat_to_ply(splats).await?,
    )?;
    Ok(())
}

fn rms<const D: usize>(a: Tensor<MainBackend, D>, b: Tensor<MainBackend, D>) -> f32 {
    (a - b).powi_scalar(2).mean().sqrt().into_scalar()
}

async fn score(
    dir: &Path,
    name: &str,
    scene: &Scene,
    splats: &Model,
    device: &WgpuDevice,
) -> Result<()> {
    for view in scene.views.iter() {
        let sample = eval_stats(
            splats,
            &view.camera,
            view.image.load().await?,
            view.image.is_masked(),
            device,
        )?;
        let id = view.image.path.file_stem().unwrap().to_string_lossy();
        let [h, w, _] = sample.rendered.dims();
        println!(
            "score {name} {id} {w} {h} {} {}",
            sample.psnr.into_scalar(),
            sample.ssim.into_scalar()
        );
        if name == "post101" {
            let values = sample
                .rendered
                .into_data_async()
                .await
                .into_vec::<f32>()
                .unwrap();
            let img = image::Rgb32FImage::from_raw(w as u32, h as u32, values).unwrap();
            image::DynamicImage::from(img)
                .into_rgb8()
                .save(dir.join(format!("{id}.png")))?;
        }
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let device = WgpuDevice::DefaultDevice;
    if let [mode, left, right] = args.as_slice() {
        ensure!(mode == "compare", "expected compare");
        let a = model(Path::new(left), &device).await?;
        let b = model(Path::new(right), &device).await?;
        ensure!(a.num_splats() == b.num_splats(), "point count differs");
        println!(
            "rms {} {} {} {} {}",
            rms(a.means.val(), b.means.val()),
            rms(a.log_scales.val(), b.log_scales.val()),
            rms(a.rotations_normed(), b.rotations_normed()),
            rms(a.raw_opacity.val(), b.raw_opacity.val()),
            rms(a.sh_coeffs.val(), b.sh_coeffs.val())
        );
        return Ok(());
    }
    let [mode, scene, initial, output] = args.as_slice() else {
        anyhow::bail!("expected run scene initial.ply new_output_dir")
    };
    ensure!(mode == "run", "expected run");
    let dir = Path::new(output);
    fs::create_dir(dir)?;
    let config = LoadDataseConfig {
        max_frames: None,
        max_resolution: 1024,
        eval_split_every: Some(8),
        subsample_frames: None,
        subsample_points: None,
    };
    let vfs = Arc::new(BrushVfs::from_path(Path::new(scene)).await?);
    let (_, dataset) = load_dataset(vfs, &config, &device).await?;
    let eval = dataset
        .eval
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("expected held-out views"))?;
    let mut views: Vec<_> = dataset.train.views.iter().collect();
    views.sort_by_key(|v| &v.image.path);
    ensure!(!views.is_empty() && !eval.views.is_empty(), "empty split");
    let mut batches = Vec::new();
    for view in &views {
        let rgb = view_to_sample_image(view.image.load().await?, view.image.is_masked());
        let batch = SceneBatch::<Autodiff<MainBackend>> {
            img_tensor: sample_to_tensor(&rgb, &device),
            camera: view.camera.clone(),
            alpha_is_mask: view.image.is_masked(),
        };
        ensure!(!batch.has_alpha(), "requires RGB inputs");
        batches.push(batch);
        println!(
            "train {}",
            view.image.path.file_name().unwrap().to_string_lossy()
        );
    }
    let initial = model(Path::new(initial), &device).await?;
    ensure!(initial.sh_degree() == 3, "expected SH3");
    println!("initial {}", initial.num_splats());
    MainBackend::seed(&device, 42);
    let mut splats = initial.into_autodiff();
    let config = TrainConfig {
        total_steps: 6000,
        max_splats: 150000,
        refine_every: 100,
        growth_stop_iter: 4800,
        ..TrainConfig::default()
    };
    let mut trainer = SplatTrainer::new(&config, &device, splats.clone()).await;
    for iter in 0..=100 {
        let batch = &batches[iter as usize % batches.len()];
        let (updated, _) = trainer.step(iter, batch, splats);
        if iter == 0 || iter == 99 || iter == 100 {
            save(dir, &format!("pre{}", iter + 1), updated.valid()).await?;
        }
        if iter == 100 {
            score(dir, "pre101", eval, &updated.valid(), &device).await?;
        }
        let (refined, stats) = trainer.refine_if_needed(iter, updated).await;
        if let Some(s) = stats {
            println!(
                "refine {} {} {} {}",
                iter + 1,
                s.num_added,
                s.num_pruned,
                refined.num_splats()
            );
        }
        splats = refined;
    }
    save(dir, "post101", splats.valid()).await?;
    score(dir, "post101", eval, &splats.valid(), &device).await?;
    Ok(())
}
