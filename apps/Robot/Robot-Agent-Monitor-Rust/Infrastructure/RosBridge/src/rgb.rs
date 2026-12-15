use crate::{RosMessageType, messages::Image};
use anyhow::{Result, ensure};
use image::{RgbImage, imageops::FilterType};

/// Remove ROS row padding and convert the supported encodings to packed RGB.
pub fn resize_rgb(frame: &Image, width: u32, height: u32) -> Result<RgbImage> {
    frame.validate().map_err(anyhow::Error::msg)?;
    ensure!(width > 0 && height > 0, "Invalid resize dimensions");
    let channels = if frame.encoding == "rgba8" { 4 } else { 3 };
    let row_bytes = frame.width as usize * channels;
    let mut rgb = Vec::with_capacity(frame.width as usize * frame.height as usize * 3);
    for row in frame.data.chunks_exact(frame.step as usize) {
        for pixel in row[..row_bytes].chunks_exact(channels) {
            if frame.encoding == "bgr8" {
                rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            } else {
                rgb.extend_from_slice(&pixel[..3]);
            }
        }
    }
    let source = RgbImage::from_raw(frame.width, frame.height, rgb)
        .ok_or_else(|| anyhow::anyhow!("Invalid RGB frame"))?;
    if source.dimensions() == (width, height) {
        return Ok(source);
    }
    Ok(image::imageops::resize(
        &source,
        width,
        height,
        FilterType::Triangle,
    ))
}
