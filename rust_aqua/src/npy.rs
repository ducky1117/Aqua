//! Strict, pickle-free NumPy v1.0 little-endian float32 interchange.
use crate::Image;
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

pub fn write(path: impl AsRef<Path>, img: &Image) -> Result<()> {
    let dims = img
        .shape()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    let mut f = BufWriter::new(
        File::create(path.as_ref())
            .with_context(|| format!("write {}", path.as_ref().display()))?,
    );
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for x in &img.data {
        f.write_all(&x.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}
pub fn read(path: impl AsRef<Path>) -> Result<Image> {
    let mut f = BufReader::new(
        File::open(path.as_ref()).with_context(|| format!("read {}", path.as_ref().display()))?,
    );
    let mut prefix = [0; 10];
    f.read_exact(&mut prefix)?;
    ensure!(&prefix[..8] == b"\x93NUMPY\x01\x00", "expected NPY v1.0");
    let mut bytes = vec![0; u16::from_le_bytes([prefix[8], prefix[9]]) as usize];
    f.read_exact(&mut bytes)?;
    let header = std::str::from_utf8(&bytes)?;
    ensure!(
        header.contains("'<f4'") || header.contains("\"<f4\""),
        "expected little-endian float32"
    );
    ensure!(
        header.contains("False") && !header.contains("True"),
        "Fortran order unsupported"
    );
    let start = header.find("shape").context("missing shape")?;
    let shape = &header[start..];
    let lo = shape.find('(').context("missing shape tuple")?;
    let hi = shape.find(')').context("missing shape end")?;
    let dims = shape[lo + 1..hi]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        dims.len() == 2 || (dims.len() == 3 && dims[2] == 3),
        "expected [H,W] or [H,W,3]"
    );
    let count = dims
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .context("NPY shape overflow")?;
    let size = count.checked_mul(4).context("NPY size overflow")?;
    ensure!(
        size as u64 <= f.get_ref().metadata()?.len(),
        "truncated NPY payload"
    );
    let mut raw = vec![0; size];
    f.read_exact(&mut raw)?;
    let mut extra = [0];
    ensure!(f.read(&mut extra)? == 0, "trailing NPY payload");
    Image::new(
        dims[1],
        dims[0],
        if dims.len() == 3 { 3 } else { 1 },
        raw.chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
    )
}
