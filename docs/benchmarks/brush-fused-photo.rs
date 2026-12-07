//! Compare the two RGB training losses on a frozen render and its reference.
#[path = "../src/ssim.rs"]
mod ssim;

use std::{env, error::Error, path::Path};

use brush_render::MainBackend;
use brush_render_bwd::photometric::fused_rgb_loss;
use burn::{
    backend::{Autodiff, wgpu::WgpuDevice},
    tensor::Tensor,
};
use image::imageops::FilterType;

type Diff = Autodiff<MainBackend>;

fn pixels(image: &image::RgbImage, device: &WgpuDevice) -> Tensor<Diff, 3> {
    let values: Vec<f32> = image.as_raw().iter().map(|&byte| f32::from(byte) / 255.0).collect();
    Tensor::<Diff, 1>::from_floats(values.as_slice(), device)
        .reshape([image.height() as usize, image.width() as usize, 3])
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [render_path, reference_path] = args.as_slice() else {
        return Err("expected render.png reference.jpg".into());
    };
    let render = image::open(Path::new(render_path))?.into_rgb8();
    let reference = image::open(Path::new(reference_path))?
        .resize_exact(render.width(), render.height(), FilterType::Triangle)
        .into_rgb8();
    let device = WgpuDevice::DefaultDevice;
    let prediction = pixels(&render, &device).require_grad();
    let target = pixels(&reference, &device);

    let weight = 0.2;
    let l1 = (prediction.clone() - target.clone()).abs();
    let ssim = ssim::Ssim::new(11, 3, &device).ssim(prediction.clone(), target.clone());
    let original = (l1 * (1.0 - weight) - ssim * weight).mean();
    let fused = fused_rgb_loss(prediction.clone(), target, weight);
    let gradients = |loss: Tensor<Diff, 1>| {
        let backward = loss.clone().backward();
        (loss.into_scalar(), prediction.grad(&backward).unwrap())
    };
    let (base_loss, base_grad) = gradients(original);
    let (fused_loss, fused_grad) = gradients(fused);
    let diff = fused_grad - base_grad.clone();
    let max_error = diff.clone().abs().max().into_scalar();
    let error_sq = (diff.clone() * diff).sum().into_scalar();
    let base_sq = (base_grad.clone() * base_grad).sum().into_scalar();
    if !(base_sq.is_finite() && base_sq > 0.0 && error_sq.is_finite() && max_error.is_finite()
        && base_loss.is_finite() && fused_loss.is_finite()) {
        return Err("invalid gradient or loss".into());
    }
    let rel_l2 = (error_sq / base_sq).sqrt();
    println!("{base_loss:.9} {fused_loss:.9} {max_error:.12e} {rel_l2:.9e}");
    Ok(())
}
