//! Offline audio transcription using tinyasr (https://github.com/dkaraush/tinyasr).
//!
//! Expects a quantized `.tzf` (or `.tzf.gz`) recognizer model and `silero_vad.onnx`
//! (or `.gz`). Optionally uses `tinylid.bin` (or `.gz`) for automatic language
//! detection when a multilingual model pack is loaded and language is set to `"auto"`,
//! and `tinypar.tpar` (or `.gz`) for automatic paragraph splitting.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

/// Information about a common tinyasr regional model pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: &'static str,
    pub filename: &'static str,
    pub size_str: &'static str,
}

pub const AVAILABLE_MODELS: [ModelInfo; 5] = [
    ModelInfo {
        name: "English / Spanish / Italian / Portuguese",
        filename: "en-es-it-pt.tzf",
        size_str: "31 MB",
    },
    ModelInfo {
        name: "English / Russian / Ukrainian",
        filename: "en-ru-uk.tzf",
        size_str: "32 MB",
    },
    ModelInfo {
        name: "French / German",
        filename: "fr-de.tzf",
        size_str: "31 MB",
    },
    ModelInfo {
        name: "Chinese",
        filename: "zh.tzf",
        size_str: "36 MB",
    },
    ModelInfo {
        name: "Japanese",
        filename: "ja.tzf",
        size_str: "37 MB",
    },
];

/// Collects directories to inspect for tinyasr model files.
pub fn model_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    // 1. App standard directories
    let app_dirs = crate::paths::AppDirs::discover();
    for base in [&app_dirs.state, &app_dirs.config, &app_dirs.cache] {
        dirs.push(base.join("models").join("tinyasr"));
        dirs.push(base.join("models"));
    }

    if let Some(proj_dirs) = directories::ProjectDirs::from("me", "paolino", "zapfast") {
        dirs.push(proj_dirs.data_dir().join("models").join("tinyasr"));
        dirs.push(proj_dirs.data_dir().join("models"));
        dirs.push(proj_dirs.config_dir().join("models").join("tinyasr"));
        dirs.push(proj_dirs.config_dir().join("models"));
    }
    if let Some(proj_dirs) = directories::ProjectDirs::from("rocks", "zapfast", "ZapFast") {
        dirs.push(proj_dirs.data_dir().join("models").join("tinyasr"));
        dirs.push(proj_dirs.data_dir().join("models"));
        dirs.push(proj_dirs.config_dir().join("models").join("tinyasr"));
        dirs.push(proj_dirs.config_dir().join("models"));
    }

    // 2. Relative to current working dir / executable (portable packages)
    dirs.push(PathBuf::from("models").join("tinyasr"));
    dirs.push(PathBuf::from("models"));
    dirs.push(PathBuf::from("bin").join("tinyasr"));

    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.join("models").join("tinyasr"));
            dirs.push(parent.join("models"));
            dirs.push(parent.join("bin").join("tinyasr"));
            dirs.push(parent.join("../models").join("tinyasr"));
            dirs.push(parent.join("../models"));
            dirs.push(parent.join("../../models").join("tinyasr"));
            dirs.push(parent.join("../../models"));
        }
    }

    // 3. User standard cache / share folders
    if let Some(home) = directories::UserDirs::new() {
        let home_dir = home.home_dir();
        dirs.push(home_dir.join(".cache").join("tinyasr"));
        dirs.push(home_dir.join(".local").join("share").join("tinyasr"));
    }

    // Deduplicate preserving order
    let mut unique = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in dirs {
        if let Ok(canonical) = dir.canonicalize() {
            if seen.insert(canonical.clone()) {
                unique.push(canonical);
            }
        } else if seen.insert(dir.clone()) {
            unique.push(dir);
        }
    }
    unique
}

/// Checks whether a path looks like a tinyasr recognizer archive (`.tzf` or `.tzf.gz`).
fn is_tzf_path(path: &Path) -> bool {
    let name = match path.file_name().and_then(|n| n.to_str()) {
        Some(n) => n.to_ascii_lowercase(),
        None => return false,
    };
    name.ends_with(".tzf") || name.ends_with(".tzf.gz")
}

/// Discovers an available tinyasr `.tzf` / `.tzf.gz` model file on the local machine.
pub fn find_tinyasr_model(override_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(custom) = override_path {
        if custom.is_file() {
            return Some(custom.to_path_buf());
        }
    }

    let candidate_names = [
        "en-es-it-pt.tzf",
        "en-es-it-pt.tzf.gz",
        "en-ru-uk.tzf",
        "en-ru-uk.tzf.gz",
        "fr-de.tzf",
        "fr-de.tzf.gz",
        "zh.tzf",
        "zh.tzf.gz",
        "ja.tzf",
        "ja.tzf.gz",
    ];

    let dirs = model_search_dirs();

    // First check preferred known models
    for name in &candidate_names {
        for dir in &dirs {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    // Otherwise check for any .tzf or .tzf.gz file
    for dir in &dirs {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && is_tzf_path(&path) {
                    return Some(path);
                }
            }
        }
    }

    None
}

/// Finds a companion file (`silero_vad.onnx`, `tinylid.bin`, `tinypar.tpar`) either
/// uncompressed or gzipped, checking the ASR model's directory first.
fn find_companion_file(model_path: &Path, base_name: &str) -> Option<PathBuf> {
    let gz_name = format!("{base_name}.gz");
    if let Some(parent) = model_path.parent() {
        for name in [base_name, &gz_name] {
            let candidate = parent.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for dir in model_search_dirs() {
        for name in [base_name, &gz_name] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Returns a human-friendly name of the active tinyasr model, if found.
pub fn active_model_display_name(override_path: Option<&Path>) -> Option<String> {
    let path = find_tinyasr_model(override_path)?;
    let filename = path.file_name()?.to_string_lossy();
    let stripped = filename.strip_suffix(".gz").unwrap_or(&filename);
    let is_custom = override_path.is_some();
    for info in &AVAILABLE_MODELS {
        if stripped.eq_ignore_ascii_case(info.filename) {
            return if is_custom {
                Some(format!("Custom: {} ({})", info.name, info.size_str))
            } else {
                Some(format!("{} ({})", info.name, info.size_str))
            };
        }
    }
    if is_custom {
        Some(format!("Custom: {filename}"))
    } else {
        Some(filename.to_string())
    }
}

/// Reads a file from disk, transparently decompressing it if it ends with `.gz`.
fn read_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    if is_gz {
        let mut decoder = flate2::read::GzDecoder::new(raw.as_slice());
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .map_err(|e| format!("Could not decompress {}: {e}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

/// Converts audio from any supported format to 16,000 Hz mono f32 samples.
///
/// Tries system `ffmpeg` first if available, and falls back to in-process
/// decoding (OGG/Opus via `crate::voice` or rodio decoders) followed by
/// resampling.
pub fn decode_and_resample_to_16k(audio_path: &Path) -> Result<Vec<f32>, String> {
    // 1. Try ffmpeg conversion to temporary 16kHz WAV
    if let Ok(samples) = try_ffmpeg_conversion(audio_path) {
        if !samples.is_empty() {
            return Ok(samples);
        }
    }

    // 2. In-process fallback
    decode_in_process(audio_path)
}

fn try_ffmpeg_conversion(audio_path: &Path) -> Result<Vec<f32>, String> {
    let unique_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let converted_wav = std::env::temp_dir().join(format!("zapfast_tinyasr_{unique_id}.wav"));

    let mut cmd = Command::new("ffmpeg");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW

    let status = cmd
        .args([
            "-y",
            "-i",
            &audio_path.to_string_lossy(),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            &converted_wav.to_string_lossy(),
        ])
        .status()
        .map_err(|e| e.to_string())?;

    if !status.success() || !converted_wav.exists() {
        let _ = fs::remove_file(&converted_wav);
        return Err("ffmpeg exited with error".to_string());
    }

    let read_result = (|| {
        let mut reader = hound::WavReader::open(&converted_wav).map_err(|e| e.to_string())?;
        let audio_f32: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.unwrap_or(0) as f32 / 32_768.0)
            .collect();
        if audio_f32.is_empty() {
            return Err("Empty samples from WAV".to_string());
        }
        Ok(audio_f32)
    })();

    let _ = fs::remove_file(&converted_wav);
    read_result
}

fn decode_in_process(audio_path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(audio_path).map_err(|e| format!("Could not read audio file: {e}"))?;

    // WhatsApp voice notes are mono 48 kHz Opus in OGG
    if bytes.starts_with(b"OggS") {
        if let Ok(samples_48k) = crate::voice::decode(&bytes) {
            return Ok(resample_linear(&samples_48k, crate::voice::RATE, 16_000));
        }
    }

    // Try rodio decoder for MP3, WAV, AAC, etc.
    let file = fs::File::open(audio_path).map_err(|e| format!("Could not open audio: {e}"))?;
    let decoder = rodio::Decoder::new(std::io::BufReader::new(file))
        .map_err(|e| format!("Could not decode audio: {e}"))?;
    use rodio::Source;
    let channels = decoder.channels().get();
    let sample_rate = decoder.sample_rate().get();
    let interleaved: Vec<f32> = decoder.collect();

    let mono: Vec<f32> = if channels > 1 {
        interleaved
            .chunks_exact(usize::from(channels))
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    } else {
        interleaved
    };

    Ok(resample_linear(&mono, sample_rate, 16_000))
}

/// Linear interpolation resampler from `from_rate` to `to_rate`.
pub fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || from_rate == 0 || to_rate == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(from_rate) / f64::from(to_rate);
    let count = (samples.len() as f64 / ratio).floor() as usize;
    (0..count)
        .map(|index| {
            let pos = index as f64 * ratio;
            let left = pos.floor() as usize;
            let t = (pos - left as f64) as f32;
            let a = samples[left.min(samples.len() - 1)];
            let b = samples.get(left + 1).copied().unwrap_or(a);
            a + (b - a) * t
        })
        .collect()
}

struct CachedModels {
    asr_path: PathBuf,
    vad_path: PathBuf,
    para_path: Option<PathBuf>,
    models: tinyasr::Models,
}

struct CachedLid {
    lid_path: PathBuf,
    vad_path: PathBuf,
    model: tinyasr::lid::Model,
}

/// Cached models & process-wide lock ensuring only one transcription inference runs at a time.
static TRANSCRIBE_CACHE: Mutex<Option<CachedModels>> = Mutex::new(None);
static LID_CACHE: Mutex<Option<CachedLid>> = Mutex::new(None);

fn map_language_code(language: &str) -> String {
    let lower = language.trim().to_lowercase();
    match lower.as_str() {
        "portuguese" | "pt" | "pt-br" | "pt-pt" => "pt".to_string(),
        "spanish" | "es" => "es".to_string(),
        "english" | "en" => "en".to_string(),
        "french" | "fr" => "fr".to_string(),
        "german" | "de" => "de".to_string(),
        "italian" | "it" => "it".to_string(),
        other => other.to_string(),
    }
}

fn load_or_get_models(
    asr_path: &Path,
    vad_path: &Path,
    para_path: Option<&Path>,
    cache: &mut Option<CachedModels>,
) -> Result<(), String> {
    let same = cache.as_ref().is_some_and(|c| {
        c.asr_path == asr_path && c.vad_path == vad_path && c.para_path.as_deref() == para_path
    });
    if same {
        return Ok(());
    }

    let asr_bytes = read_maybe_gz(asr_path)?;
    let vad_bytes = read_maybe_gz(vad_path)?;
    let mut models = tinyasr::Models::load(tinyasr::Files {
        asr: &asr_bytes,
        vad: &vad_bytes,
    })
    .map_err(|e| format!("Failed to load tinyasr model: {e}"))?;

    if let Some(para) = para_path {
        if let Ok(para_bytes) = read_maybe_gz(para) {
            if let Err(e) = models.set_para(Some(&para_bytes)) {
                log::warn!("Failed to load tinypar model {}: {e}", para.display());
            }
        }
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    models.set_threads(threads.clamp(1, 8));

    *cache = Some(CachedModels {
        asr_path: asr_path.to_path_buf(),
        vad_path: vad_path.to_path_buf(),
        para_path: para_path.map(Path::to_path_buf),
        models,
    });
    Ok(())
}

fn detect_language(
    asr_path: &Path,
    vad_path: &Path,
    audio_f32: &[f32],
    langs: &[&str],
) -> Option<String> {
    if langs.is_empty() {
        return None;
    }
    if langs.len() == 1 {
        return Some(langs[0].to_string());
    }

    let lid_path = find_companion_file(asr_path, "tinylid.bin")?;
    let mut guard = LID_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let needs_load = guard
        .as_ref()
        .is_none_or(|c| c.lid_path != lid_path || c.vad_path != vad_path);
    if needs_load {
        let lid_bytes = match read_maybe_gz(&lid_path) {
            Ok(b) => b,
            Err(e) => {
                log::warn!("Failed to read tinylid model: {e}");
                return None;
            }
        };
        let mut model = match tinyasr::lid::Model::from_bytes(&lid_bytes) {
            Ok(m) => m,
            Err(e) => {
                log::warn!("Failed to load tinylid model: {e}");
                return None;
            }
        };
        if let Ok(vad_bytes) = read_maybe_gz(vad_path) {
            let _ = model.set_vad(&vad_bytes);
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        model.set_threads(threads.clamp(1, 4));
        *guard = Some(CachedLid {
            lid_path,
            vad_path: vad_path.to_path_buf(),
            model,
        });
    }

    let cached = guard.as_ref()?;
    cached.model.detect(audio_f32, langs).map(|(lang, _p)| lang)
}

/// Joins recognized `tinyasr::Word` chunks respecting `word.join` spacing.
fn join_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for word in words {
        if word.text.is_empty() {
            continue;
        }
        if !out.is_empty() && !word.join {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

/// Transcribes an audio file on disk using the detected tinyasr model.
pub fn transcribe_file(
    audio_path: &Path,
    language: &str,
    model_override: Option<&Path>,
) -> Result<String, String> {
    let mut cache_guard = TRANSCRIBE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let asr_path = find_tinyasr_model(model_override).ok_or_else(|| {
        "No tinyasr model found. Place a .tzf (or .tzf.gz) model and silero_vad.onnx in the models folder, or choose one in Settings.".to_string()
    })?;
    let vad_path = find_companion_file(&asr_path, "silero_vad.onnx").ok_or_else(|| {
        format!(
            "Missing silero_vad.onnx (or .gz) companion file needed by tinyasr. Place it next to {} or in the models folder.",
            asr_path.display()
        )
    })?;
    let para_path = find_companion_file(&asr_path, "tinypar.tpar");

    let audio_f32 = decode_and_resample_to_16k(audio_path)?;
    if audio_f32.is_empty() {
        return Err("Audio file contains no samples".to_string());
    }

    load_or_get_models(&asr_path, &vad_path, para_path.as_deref(), &mut cache_guard)?;
    let models = &cache_guard.as_ref().unwrap().models;
    let model_langs = models.langs();

    let requested = map_language_code(language);
    let lang_code = if requested.is_empty() || requested == "auto" {
        detect_language(&asr_path, &vad_path, &audio_f32, &model_langs).unwrap_or_else(|| {
            model_langs
                .iter()
                .copied()
                .find(|c| *c == "en")
                .or_else(|| model_langs.first().copied())
                .unwrap_or("en")
                .to_string()
        })
    } else {
        requested
    };

    let mut transcription =
        tinyasr::Transcription::new(models, &lang_code, tinyasr::DEFAULT_BEAM)?;
    transcription.push(&audio_f32);
    transcription.finish();

    let mut all_words = Vec::new();
    for piece in transcription {
        all_words.extend(piece);
    }

    let text = join_words(&all_words);
    clean_transcript(&text)
}

fn clean_transcript(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("No speech detected in audio".to_string());
    }
    Ok(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_transcript_valid() {
        let raw = "  Olá, tudo bem?  ";
        let cleaned = clean_transcript(raw).expect("should clean successfully");
        assert_eq!(cleaned, "Olá, tudo bem?");
    }

    #[test]
    fn test_clean_transcript_empty() {
        assert!(clean_transcript("   ").is_err());
    }

    #[test]
    fn test_join_words_spacing() {
        let words = vec![
            tinyasr::Word {
                text: "Hello".into(),
                start: 0.0,
                end: 0.3,
                join: false,
            },
            tinyasr::Word {
                text: "world!".into(),
                start: 0.3,
                end: 0.7,
                join: false,
            },
            tinyasr::Word {
                text: "ok".into(),
                start: 0.7,
                end: 0.9,
                join: true,
            },
        ];
        assert_eq!(join_words(&words), "Hello world!ok");
    }

    #[test]
    fn test_is_tzf_path() {
        assert!(is_tzf_path(Path::new("en-es-it-pt.tzf")));
        assert!(is_tzf_path(Path::new("en-es-it-pt.tzf.gz")));
        assert!(!is_tzf_path(Path::new("ggml-small.bin")));
        assert!(!is_tzf_path(Path::new("silero_vad.onnx")));
    }

    #[test]
    fn test_resample_linear_downsample() {
        let samples = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let resampled = resample_linear(&samples, 48_000, 16_000);
        assert_eq!(resampled.len(), 2);
        assert_eq!(resampled[0], 0.0);
        assert_eq!(resampled[1], 3.0);
    }
}
