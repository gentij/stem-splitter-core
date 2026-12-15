# 🎵 Stem Splitter Core

**High-performance, pure-Rust audio stem separation library powered by ONNX Runtime**

[![Crates.io](https://img.shields.io/crates/v/stem-splitter-core.svg)](https://crates.io/crates/stem-splitter-core)
[![License](https://img.shields.io/crates/l/stem-splitter-core.svg)](LICENSE-MIT)

---

## 🎧 Overview

`stem-splitter-core` is a Rust library for splitting audio tracks into isolated stems (vocals, drums, bass, and other instruments) using state-of-the-art AI models. Built entirely in Rust with ONNX Runtime, it provides:

- **No Python dependency** - Pure Rust implementation
- **High-quality separation** - Uses the Hybrid Transformer Demucs (htdemucs) model
- **Automatic model management** - Downloads and caches models with registry support
- **Fast inference** - Optimized ONNX Runtime with GPU acceleration and multi-threading
- **Progress tracking** - Built-in callbacks for download and processing progress
- **Production-ready** - Memory-safe, performant, and battle-tested

Perfect for music production tools, DJ software, karaoke apps, or any application requiring audio source separation.

---

## ✨ Features

- 🎵 **4-Stem Separation** — Isolate vocals, drums, bass, and other instruments
- 🧠 **State-of-the-art AI** — Hybrid Transformer Demucs model (htdemucs)
- 🚀 **GPU Acceleration** — CUDA, CoreML, DirectML, oneDNN, and XNNPACK support (auto-detected)
- 📦 **Model Registry** — Built-in model registry with support for multiple models
- 🎚️ **Multiple Formats** — Supports WAV, MP3, FLAC, OGG, and more via Symphonia
- 📊 **Progress Tracking** — Real-time callbacks for download and split progress
- 🔒 **Type-safe** — Strong compile-time guarantees with Rust's type system
- 💾 **Smart Caching** — Models cached in user directories with SHA-256 verification

---

## 🔧 CLI & Distribution

While `stem-splitter-core` is primarily a Rust library, this repository also provides a
first-party CLI (`stem-splitter`) and documentation for external platform packages.

### CLI

The CLI is built on top of `stem-splitter-core` and currently supports full four-stem
splits (`split`), model preparation (`prepare`, including `--refresh`), and model
listing (`list`). The selected-stem and ranged APIs are Rust-library APIs; the CLI
does not expose those options.

The CLI source lives in:

src/bin/stem-splitter.rs

### Binary availability

The GitHub release workflow does not automatically attach compiled binary
assets. For a source build, install Rust 1.98.0 (the version currently used by
CI and release jobs; `ort` rc.11 requires the flat Cargo build layout) and use
the Cargo commands below.

https://github.com/gentij/stem-splitter-core/releases

### Platform Packages

- macOS: external Homebrew formula
- Arch Linux: external AUR package (`stem-splitter-bin`)

These package channels are maintained outside this repository and may update
independently. The files in `packaging/` are reference packaging files; they do
not indicate that an artifact is attached to a GitHub release.

### Installing the CLI from Cargo

The first-party CLI is part of this Cargo package. To install the published
crate from crates.io, run:

```bash
cargo install --locked stem-splitter-core --bin stem-splitter
```

To install the checkout you are developing instead, run:

```bash
cargo install --path . --bin stem-splitter
```

---

## 📦 Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
stem-splitter-core = "1.3.0"
```

### System Requirements

- **Rust 1.89+ to build the current source** (the crate's declared `rust-version`;
  CI and release builds currently use Rust 1.98)
- **~200MB disk space** for model storage (first run only)
- **4GB+ RAM** recommended for processing

No Python runtime is required.

---

## 🚀 Quick Start

### Basic Usage

```rust
use stem_splitter_core::{split_file, SplitOptions};

fn main() -> anyhow::Result<()> {
    // Configure the split operation
    let options = SplitOptions {
        output_dir: "./output".to_string(),
        model_name: "htdemucs_ort_v1".to_string(),
        manifest_url_override: None,
    };

    // Split the audio file
    let result = split_file("song.mp3", options)?;

    // Access the separated stems
    println!("Vocals: {}", result.vocals_path);
    println!("Drums: {}", result.drums_path);
    println!("Bass: {}", result.bass_path);
    println!("Other: {}", result.other_path);

    Ok(())
}
```

Or even simpler with defaults:

```rust
use stem_splitter_core::{split_file, SplitOptions};

fn main() -> anyhow::Result<()> {
    // Use default options (htdemucs_ort_v1 model, current directory)
    let result = split_file("song.mp3", SplitOptions::default())?;
    
    println!("Vocals: {}", result.vocals_path);
    Ok(())
}
```

### With Progress Tracking

```rust
use stem_splitter_core::{split_file, SplitOptions, SplitProgress};

fn main() -> anyhow::Result<()> {
    // Set download progress callback
    stem_splitter_core::set_download_progress_callback(|downloaded, total| {
        let percent = if total > 0 {
            (downloaded as f64 / total as f64 * 100.0) as u64
        } else {
            0
        };
        if total > 0 {
            eprint!("\rDownloading model… {}% ({}/{} bytes)", percent, downloaded, total);
            if downloaded >= total {
                eprintln!();
            }
        }
    });

    // Set split progress callback
    stem_splitter_core::set_split_progress_callback(|progress| {
        match progress {
            SplitProgress::Stage(stage) => {
                eprintln!("> Stage: {}", stage);
            }
            SplitProgress::Writing { stem, percent, .. } => {
                eprintln!("Writing {}: {:.0}%", stem, percent);
            }
            SplitProgress::Finished => {
                eprintln!("Split finished!");
            }
            _ => {}
        }
    });

    let options = SplitOptions {
        output_dir: "./output".to_string(),
        ..Default::default()  // Uses htdemucs_ort_v1 by default
    };

    split_file("song.mp3", options)?;
    Ok(())
}
```

### Pre-loading Models

For applications that need to minimize latency, pre-load the model:

```rust
use stem_splitter_core::prepare_model;

fn main() -> anyhow::Result<()> {
    // Download and load model at startup
    prepare_model("htdemucs_ort_v1", None)?;
    
    // Now splitting will be instant (no download delay)
    // ... use split_file() as normal
    
    Ok(())
}
```

---

## 📖 API Reference

### `split_file(input_path: &str, opts: SplitOptions) -> Result<SplitResult>`

Main function to split an audio file into stems.

**Parameters:**
- `input_path`: Path to the audio file (supports WAV, MP3, FLAC, OGG, etc.)
- `opts`: Configuration options (see `SplitOptions`)

**Returns:**
- `SplitResult` containing paths to the separated stem files

Stems keep the flat names `<input_stem>_vocals.wav`, `_drums.wav`, `_bass.wav`,
and `_other.wav` in `output_dir`. Existing files (including same-name tracks
from another folder) are never overwritten. Choose a different output directory
to export both.

All WAVs are written to a temporary directory on the output filesystem and
finalized before any final filename is published. If publication fails, the
splitter attempts to remove the files it published for that job. The four names
are published individually, not as one filesystem transaction: a process crash
during that step can leave a subset of complete WAVs and a `.stem-splitter-*` staging folder.
Rollback uses the output paths, so don't replace files at those paths while an
export is in progress.
On Unix the staging directory is created with mode `0700`, and the final WAVs
honor the usual umask. Staging can inherit access control lists from the output
folder; choose a restricted output folder if other local users must not have access.

### `split_file_range(input_path: &str, range: Range<u64>, opts: SplitOptions) -> Result<SplitResult>`

Split only a section of an audio file. Pass `start..end` as decoded source
frames (not interleaved samples), with `start` inclusive and `end` exclusive.
For example, on a 48 kHz source, `480_000..1_200_000` selects 10–25 seconds.
The source-frame bounds are checked exactly against the decoded frame count:
`start` may be zero, `end` may equal the frame count, and `end` itself is not
included. After validation, each endpoint is mapped independently to the nearest
frame at the model rate (44.1 kHz), with an end-at-EOF selection ending at the
decoded output boundary. Empty, reversed, out-of-bounds, and selections that
map to zero output frames are rejected.

Inference runs only the contributing windows on the original track's hop
grid. Those windows keep the same surrounding audio they see in a full split;
only samples inside the selection are written. Decoding and resampling still
process the whole input, so they can affect preview latency on long tracks.
`split_file_range` uses the same filenames as `split_file`. To keep both a
four-stem range and a full export, use separate output directories or use
`extract_file` with `Stem::ALL` to get filenames that include the frame range.

### `extract_file(input_path: &str, range: Option<Range<u64>>, stems: &[Stem], opts: SplitOptions) -> Result<Vec<StemExport>>`

Export only the stems you want. Pass `None` to export from the whole track, or
`Some(start..end)` for a selection in decoded source frames, just like
`split_file_range`. This example exports only the drums from 10–25 seconds of
a 48 kHz input:

```rust
use stem_splitter_core::{extract_file, SplitOptions, Stem};

let exports = extract_file(
    "song.wav",
    Some(480_000..1_200_000),
    &[Stem::Drums],
    SplitOptions::default(),
)?;
```

The result contains the stem label and WAV path for each request, in request
order. This example writes `song_frames-480000-1200000_drums.wav`; whole-track
exports keep the usual `<input_stem>_<stem>.wav` names. Empty or repeated stem
selections are errors. Only requested files are checked and written, and
existing files are never overwritten. All requested WAVs are finalized before
any are published, with the same per-file publication and rollback behavior
as `split_file`.

Choosing a range can reduce inference work by skipping windows. Choosing
fewer stems reduces the WAVs written, not the inference work: Demucs still
computes all model stems for each contributing window. The full input is still
decoded and resampled.

### `SplitOptions`

Configuration struct for the separation process.

```rust
pub struct SplitOptions {
    /// Directory where output stems will be saved
    pub output_dir: String,
    
    /// Name of the model to use (e.g., "htdemucs_ort_v1")
    pub model_name: String,
    
    /// Optional: Override the model manifest URL
    /// (useful for custom models or specific versions)
    pub manifest_url_override: Option<String>,
}
```

**Default values:**
- `output_dir`: `"."`
- `model_name`: `"htdemucs_ort_v1"`
- `manifest_url_override`: `None`

### `SplitResult`

Result struct containing paths to the separated stems.

```rust
pub struct SplitResult {
    pub vocals_path: String,
    pub drums_path: String,
    pub bass_path: String,
    pub other_path: String,
}
```

### `prepare_model(model_name: &str, manifest_url_override: Option<&str>) -> Result<()>`

Pre-loads and caches a model for faster subsequent splits.

The process keeps one engine session. Repeating `prepare_model`, `split_file`,
`split_file_range`, or `extract_file` with the same model path, manifest, and
execution settings reuses it. Start a new process to switch models, load a
refreshed manifest, or change execution-provider or threading settings.
Provider-cache reset and probing only happen on initialization.
`refresh_model` updates the disk cache but does not replace that process's
loaded session; use a new process to load the refreshed model.

**Parameters:**
- `model_name`: Name of the model to prepare
- `manifest_url_override`: Optional URL to override the manifest location

### `ensure_model(model_name: &str, manifest_url_override: Option<&str>) -> Result<ModelHandle>`

Downloads and verifies a model, returning a handle with metadata.

**Parameters:**
- `model_name`: Name of the model to ensure
- `manifest_url_override`: Optional URL to override the manifest location

**Returns:**
- `ModelHandle` containing the manifest and local path to the model

### `refresh_model` and `refresh_and_prepare_model`

`refresh_model` checks the remote manifest even when a verified local copy
exists. If refresh fails, the previously verified model remains available.
`refresh_and_prepare_model` also preloads the refreshed model and saves the
new manifest only if preload succeeds. Use a fresh process for that operation
after the engine has already been initialized; cache refresh does not replace
an active engine.

### `set_download_progress_callback(callback: F)`

Set a callback to track model download progress.

```rust
pub fn set_download_progress_callback<F>(callback: F)
where
    F: Fn(u64, u64) + Send + 'static,
```

**Callback parameters:**
- `downloaded`: Bytes downloaded so far
- `total`: Total bytes to download (0 if unknown)

### `set_split_progress_callback(callback: F)`

Set a callback to track split processing progress.

```rust
pub fn set_split_progress_callback<F>(callback: F)
where
    F: Fn(SplitProgress) + Send + 'static,
```

**SplitProgress variants:**
- `Stage(&'static str)`: Current processing stage (e.g., "resolve_model", "read_audio", "infer")
- `Chunks { done, total, percent }`: Progress through audio chunks
- `Writing { stem, done, total, percent }`: Progress writing a specific stem
- `Finished`: Processing complete

---

## 🎯 Supported Audio Formats

The library supports a wide range of audio formats through the [Symphonia](https://github.com/pdeljanov/Symphonia) decoder:

- **WAV** - Uncompressed audio (best quality)
- **MP3** - MPEG Layer 3
- **FLAC** - Free Lossless Audio Codec
- **OGG Vorbis** - Open-source lossy format
- **AAC** - Advanced Audio Coding
- And more...

**Output Format:** All stems are saved as 16-bit PCM WAV files at 44.1kHz stereo.

---

## 🧠 Model Information

### HTDemucs-ORT (htdemucs_ort_v1)

This is the default and currently supported model:

- **Architecture:** Hybrid Transformer Demucs
- **Format:** ONNX Runtime optimized
- **Size:** ~200MB (~209MB to be precise)
- **Quality:** State-of-the-art separation quality
- **Sources:** 4 stems (drums, bass, other, vocals)
- **Sample Rate:** 44.1kHz
- **Window Size:** 343,980 samples (~7.8 seconds)
- **Hop Size:** 171,990 samples (50% overlap)
- **Origin:** Converted from [Meta's Demucs v4](https://github.com/facebookresearch/demucs)

The model is automatically downloaded from [HuggingFace](https://huggingface.co/gentij/htdemucs-ort/resolve/main/manifest.json) on first use and cached locally in your system's cache directory with SHA-256 verification.

Once the manifest and model are cached, `split` and `prepare` use the verified
local copy without contacting the server. To explicitly check for an update, run
`stem-splitter prepare --refresh`, or use `refresh_model(model_name, manifest_url_override)`
from Rust. A failed refresh leaves the previous verified model available. The
Rust function updates the disk cache; restart an already-running engine to use
the updated model.

### Model Registry

The library includes a built-in model registry (`models/registry.json`) that maps model names to their manifest URLs. This allows users to simply specify `"htdemucs_ort_v1"` without needing to remember or provide the full HuggingFace URL.

### Custom Models

You can use custom models by providing a manifest URL override:

```rust
let options = SplitOptions {
    output_dir: "./output".to_string(),
    model_name: "my_custom_model".to_string(),
    manifest_url_override: Some(
        "https://example.com/path/to/manifest.json".to_string()
    ),
};
```

---

## 🔧 Advanced Usage

### Error Handling

```rust
use stem_splitter_core::{split_file, SplitOptions};

match split_file("song.mp3", SplitOptions::default()) {
    Ok(result) => {
        println!("Success! Vocals: {}", result.vocals_path);
    }
    Err(e) => {
        eprintln!("Error during separation: {}", e);
    }
}
```

### Working with Model Handles

For advanced use cases, you can manually manage models:

```rust
use stem_splitter_core::{ensure_model, ModelHandle};

fn main() -> anyhow::Result<()> {
    // Get a handle to the model
    let handle: ModelHandle = ensure_model("htdemucs_ort_v1", None)?;
    
    // Access model metadata
    println!("Model path: {}", handle.local_path.display());
    println!("Sample rate: {}", handle.manifest.sample_rate);
    println!("Window size: {}", handle.manifest.window);
    println!("Stems: {:?}", handle.manifest.stems);
    
    Ok(())
}
```

---

## 🧪 Development

### Running Examples

The library includes two examples demonstrating key features:

#### `split_one` - Complete stem separation with progress tracking

```bash
# Split an audio file into stems
cargo run --release --example split_one -- input.mp3 ./output

# Usage: split_one <audio_file> [output_dir]
# Default output directory is ./out
```

This example demonstrates:
- Download progress callbacks
- Split progress callbacks (stages, chunks, writing)
- Custom model manifest URLs
- Complete stem separation workflow

#### `ensure_model` - Model download and caching

```bash
# Download and cache a model
cargo run --release --example ensure_model
```

This example demonstrates:
- Model download with progress tracking
- Model metadata inspection
- Model registry usage

### Running Tests

```bash
# All tests
cargo test

# Specific test
cargo test model_manager

# With output
cargo test -- --nocapture
```

#### Real-model CPU baseline

```bash
cargo test --locked --release --no-default-features --test real_model_cpu -- --ignored
```

This opt-in test runs the real HTDemucs model on CPU through the CLI. It uses a
generated stereo clip spanning two inference-window boundaries, and checks the
format, duration, and waveform of each named stem. The model's manifest revision
and SHA-256 are pinned; the first run may need to download the ~200 MB model.
The normal test suite doesn't run this check or download the model. See the
[fixture notes](tests/fixtures/README.md) for reference provenance.

### Building

```bash
# Debug build
cargo build

# Release build (optimized)
cargo build --release
```

---

## GPU Acceleration & Performance Tuning

Auto mode tries execution providers in the order below. If registration or
session setup fails, or the session fails its startup probe, auto mode tries the
next candidate. The library uses this list rather than inheriting providers
configured on the process-wide ONNX Runtime environment.

A registered provider and a passing probe mean the session is usable, not that
the provider ran any particular part of the model. Graph placement is not
reported, and ONNX Runtime can still assign some or all nodes to CPU. Provider
diagnostics therefore report the selected/registered session provider, not a
claim that every operation used hardware acceleration.

### Default Provider Order

- macOS Apple Silicon: `CoreML -> XNNPACK -> CPU`
- Linux x86_64: `CUDA -> oneDNN -> XNNPACK -> CPU`
- Linux arm64: `CUDA -> XNNPACK -> CPU`
- Windows: `CUDA -> DirectML -> oneDNN -> XNNPACK -> CPU`

Notes:
- `XNNPACK` is a fast CPU-side fallback, not a GPU backend
- `Auto` is the recommended default for most users
- Unhealthy providers are cached per machine/model for 7 days so future runs can skip known-bad paths and start faster

### Common Controls

- `STEMMER_FORCE_CPU=1` — force CPU-only mode
- `STEMMER_EP_FORCE=cpu|cuda|coreml|directml|onednn|xnnpack` — require the requested provider; fails on unavailability, registration or session setup errors, or a failed probe. It does not require every node to run on that provider.
- `STEMMER_EP_DISABLE=coreml,directml,...` — disable one or more providers from auto mode
- `DEBUG_STEMS=1` — print provider selection, fallback, and health diagnostics
- `STEMMER_EP_CACHE_BYPASS=1` — ignore remembered unhealthy providers for one run
- `STEMMER_EP_CACHE_RESET=1` — clear remembered unhealthy providers before selecting
- `STEMMER_PERF=1` — print per-window performance timing breakdowns

### Advanced Tuning

ONNX Runtime threading:
- `STEMMER_ORT_INTRA_THREADS=<n>`
- `STEMMER_ORT_INTER_THREADS=<n>`
- `STEMMER_ORT_PARALLEL=0|1`

CoreML tuning on macOS:
- `STEMMER_COREML_UNITS=all|gpu|ane|cpu`
- `STEMMER_COREML_MODEL_FORMAT=mlprogram|neuralnetwork`
- `STEMMER_COREML_SPECIALIZATION=default|fastprediction`
- `STEMMER_COREML_STATIC_INPUTS=0|1`

These advanced options are mainly useful for benchmarking or exposing expert
controls in a GUI. For most users, `Auto` is still the best choice.

### Common Examples

```bash
# Recommended: let the library auto-select the best provider
cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out

# Force CUDA on Linux/Windows NVIDIA systems
STEMMER_EP_FORCE=cuda cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out

# Force CoreML on Apple Silicon
STEMMER_EP_FORCE=coreml cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out

# Force XNNPACK for comparison testing
STEMMER_EP_FORCE=xnnpack cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out

# Force CPU-only mode for maximum stability
STEMMER_FORCE_CPU=1 cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out

# Skip CoreML and let auto mode fall through to the next provider
STEMMER_EP_DISABLE=coreml cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out

# Show provider diagnostics and timing breakdowns
DEBUG_STEMS=1 STEMMER_PERF=1 cargo run --release --bin stem-splitter -- split --input song.mp3 --output ./out
```

### Troubleshooting

- Silent stems or very low output with GPU: disable the failing provider and retry in auto mode, for example `STEMMER_EP_DISABLE=coreml`
- GPU forced for debugging but still bad output: remove `STEMMER_EP_FORCE` and let auto mode fall back
- Need to retest a previously skipped provider: use `STEMMER_EP_CACHE_BYPASS=1`
- Need to clear all remembered unhealthy providers: use `STEMMER_EP_CACHE_RESET=1`
- Need to benchmark a provider on one machine: combine `STEMMER_EP_FORCE=...` with `STEMMER_PERF=1`

---

## 🤔 FAQ

**Q: Why is the first run slow?**  
A: The model (~200MB) is downloaded on first use. Subsequent runs are instant.

**Q: Where are models stored?**  
A: Models are cached in your system's standard cache directory with SHA-256 verification for integrity.

**Q: Can I use GPU acceleration?**  
A: Auto mode tries the configured execution providers by platform and falls back
when a candidate cannot create a usable session. A selected provider or passing
probe does not prove that every operation ran on the GPU; see `GPU Acceleration &
Performance Tuning` for provider order, diagnostics, and controls.

Optional CoreML tuning (advanced, macOS):
- `STEMMER_COREML_UNITS=all|gpu|ane|cpu`
- `STEMMER_COREML_MODEL_FORMAT=mlprogram|neuralnetwork`
- `STEMMER_COREML_SPECIALIZATION=fastprediction|default`
- `STEMMER_COREML_STATIC_INPUTS=0|1`

**Q: GPU acceleration does not work on my machine. Can I skip it?**  
A: Yes. Use `STEMMER_FORCE_CPU=1` to force CPU-only mode, or `STEMMER_EP_DISABLE=...` to skip only the provider that is failing.

**Q: What's the quality compared to Python Demucs?**  
A: Identical quality - we use the same model architecture, just optimized for ONNX.

**Q: Can I use my own custom model?**  
A: Yes! Use the `manifest_url_override` option to point to your own model manifest.

**Q: Does it work offline?**  
A: Yes. Run `stem-splitter prepare` once online for the model and manifest URL you
intend to use. If upgrading from a version that cached only the model file, run
`prepare` once online to cache its manifest; the existing verified file is reused
if it matches. If the cache is removed or damaged, reconnect to restore it.

**Q: What sample rates are supported?**  
A: Input audio is automatically resampled to 44.1kHz for processing.

---

## 🗺️ Roadmap

- [x] GPU acceleration (CUDA, CoreML, DirectML, oneDNN, XNNPACK)
- [ ] Additional model support (6-stem models with guitar/piano)
- [ ] Real-time processing mode
- [ ] Streaming API support

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup

1. Clone the repository
2. Install Rust 1.98.0 to match CI: https://rustup.rs
3. Run `cargo build`
4. Run tests: `cargo test`

Maintainers: see the [release checklist](https://github.com/gentij/stem-splitter-core/blob/main/.github/RELEASING.md).

---

## 📄 License

Licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

---

## 🙏 Acknowledgments

- **Meta Research** - Original [Demucs](https://github.com/facebookresearch/demucs) model
- **[demucs.onnx](https://github.com/sevagh/demucs.onnx)** - ONNX conversion reference
- **ONNX Runtime** - High-performance inference engine
- **Symphonia** - Pure Rust audio decoding

---

## 📞 Support

- 📧 Issues: [GitHub Issues](https://github.com/gentij/stem-splitter-core/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/gentij/stem-splitter-core/discussions)
- 📚 Documentation: [docs.rs](https://docs.rs/stem-splitter-core)

---

**Made with ❤️ and 🦀 Rust**
