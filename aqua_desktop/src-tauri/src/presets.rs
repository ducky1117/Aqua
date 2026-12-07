use crate::photo::{TuneParams, validate};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Serialize, Deserialize)]
pub struct PresetEntry {
    pub name: String,
    pub builtin: bool,
    pub params: TuneParams,
}
#[derive(Serialize)]
pub struct SavePresetResult {
    pub name: String,
    pub path: String,
}
pub fn presets_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .unwrap_or_else(std::env::temp_dir)
        .join("Aqua Sea-Thru Studio")
        .join("presets")
}
pub fn builtins() -> Vec<PresetEntry> {
    [
        ("Deep Reef", 6.0, 0.45, 0.3, 0.4),
        ("Open Bluewater", 4.5, 0.85, 0.45, 0.25),
        ("Close-up Coral", 5.0, 0.25, 0.15, 0.45),
    ]
    .into_iter()
    .map(|(name, gain, blue, desat, contrast)| PresetEntry {
        name: name.into(),
        builtin: true,
        params: TuneParams {
            max_gain: gain,
            bluewater_protect: blue,
            far_desat_strength: desat,
            contrast_strength: contrast,
            ..Default::default()
        },
    })
    .collect()
}
pub fn safe_name(name: &str) -> Result<String> {
    let name = name.trim();
    ensure!(
        !name.is_empty() && name.chars().count() <= 80,
        "preset name must contain 1–80 characters"
    );
    let safe: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe = safe.trim_matches([' ', '.']).to_owned();
    ensure!(!safe.is_empty(), "empty filename");
    // Prefix also avoids every Windows reserved device name (CON, NUL, COM1, ...).
    Ok(format!("preset_{safe}.json"))
}
fn builtin(name: &str) -> bool {
    builtins()
        .iter()
        .any(|p| p.name.eq_ignore_ascii_case(name.trim()))
}
pub fn list(dir: &Path) -> Result<Vec<PresetEntry>> {
    let mut out = builtins();
    if dir.exists() {
        let mut paths = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect::<Vec<_>>();
        paths.sort();
        for p in paths {
            if p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                if let Ok(mut preset) = serde_json::from_slice::<PresetEntry>(&std::fs::read(p)?) {
                    if validate(&preset.params).is_ok() && !builtin(&preset.name) {
                        preset.builtin = false;
                        out.push(preset);
                    }
                }
            }
        }
    }
    Ok(out)
}
pub fn save(dir: &Path, name: &str, params: TuneParams) -> Result<SavePresetResult> {
    ensure!(!builtin(name), "built-in presets are read-only");
    validate(&params)?;
    let path = dir.join(safe_name(name)?);
    std::fs::create_dir_all(dir)?;
    let name = name.trim().to_owned();
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&PresetEntry {
            name: name.clone(),
            builtin: false,
            params,
        })?,
    )?;
    Ok(SavePresetResult {
        name,
        path: path.to_string_lossy().into_owned(),
    })
}
pub fn delete(dir: &Path, name: &str) -> Result<bool> {
    ensure!(!builtin(name), "built-in presets are read-only");
    let path = dir.join(safe_name(name)?);
    if !path.is_file() {
        return Ok(false);
    }
    std::fs::remove_file(path)?;
    Ok(true)
}
