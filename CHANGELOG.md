# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.0]

### Added
- Export only selected stems from a whole track or a custom range with the Rust `extract_file` API. Section filenames include both source-frame endpoints.
- Split all four stems for a half-open source-frame range with the Rust `split_file_range` API.
- Refresh verified models with `refresh_model`, or use `refresh_and_prepare_model` (`stem-splitter prepare --refresh`) to refresh and preload in a fresh process.

### Changed
- Reuse one initialized engine session for matching requests in a process.
- Resample decoded input to the model rate before inference and preserve source timing in exported WAVs.
- Stage and finalize WAVs before publication, refuse to overwrite existing destinations, and roll back files published by a failed export where possible.
- Cache verified model manifests with their artifacts so prepared models can be used offline.
- Report execution-provider registration and health accurately, with fallback when automatic candidates cannot create a usable session.
- The current source declares Rust 1.89 as its minimum build toolchain; CI and release builds use Rust 1.98.

### Fixed
- Preserve the previously verified cache entry when a model refresh fails.

### Upgrading from 1.2
- Exports no longer overwrite existing WAVs. For a repeat export, choose a new output directory or move the previous files first.
- Start a new process to switch models or execution settings after the engine has initialized. Refreshing the on-disk cache does not replace a running engine.
- Selected-stem extraction reduces files written, not inference work: the model still computes all of its stems for each contributing window.
- A passing provider probe means the session is usable; it does not prove that every model node ran on an accelerator.

## [1.2.0] - 2026-04-13

### ⚡ Performance & Acceleration

This release focuses on making real-world splitting faster and making automatic
acceleration more reliable across platforms.

### Added
- `XNNPACK` execution provider support as an additional accelerated fallback
- Early execution-provider health probing during preload to reject bad providers before split work starts
- Advanced acceleration tuning controls for CoreML and ONNX Runtime threading
- Per-window performance diagnostics via `STEMMER_PERF=1`
- Successful provider probe caching to reduce repeated startup overhead on known-good configurations

### Changed
- Improved automatic execution-provider ordering by OS and architecture
- Apple Silicon now uses a more reliable `CoreML -> XNNPACK -> CPU` fallback path
- CoreML sessions now use more explicit model/tuning options and compiled model caching
- Stem writing now streams directly to output WAV files instead of building full-track accumulators in memory
- Engine inference now reuses hot-path buffers, caches input binding strategy, and minimizes session lock scope
- iSTFT reconstruction now reuses workspace buffers and accumulates directly into final output buffers

### Performance
- Up to ~40% faster end-to-end split times in internal testing, depending on hardware and provider
- Large real-world improvement observed versus older builds in downstream app integration testing
- Lower memory overhead during long splits due to streaming writes and reduced post-processing copies

### Fixed
- CoreML silent/near-silent output is now detected earlier and falls back more safely
- Model manager tests now use isolated cache/model names so the full test suite is stable across repeated runs

## [1.1.0] - 2024-11-29

### ⚡ Performance & GPU Acceleration

This release adds GPU acceleration support and significant performance improvements.

### Added
- **GPU Acceleration**: Cross-platform GPU support via ONNX Runtime execution providers
  - CUDA for NVIDIA GPUs (Linux, Windows)
  - CoreML for Apple Silicon (macOS)
  - DirectML for Windows (NVIDIA, AMD, Intel)
  - oneDNN for Intel optimizations (all platforms)
  - Automatic fallback to CPU if no GPU available
- **Parallel iSTFT Processing**: All 4 stems now processed in parallel using rayon
- **Cached FFT Planner**: FFT planners and Hann windows cached globally for reuse

### Changed
- ~14% faster processing time (1:49 vs 2:07 on test files)
- ~5x reduction in CPU usage when GPU acceleration is active
- Reduced memory allocations in hot paths

### Dependencies
- Added `rayon` for parallel processing

## [1.0.0] - 2024-10-26

### 🎉 Major Release - Complete Architecture Rewrite

This is a **major architectural change** moving from Python-based processing to pure Rust with ONNX Runtime.

### Changed
- **BREAKING**: Removed Python dependency entirely - now uses ONNX Runtime for inference
- **BREAKING**: Now uses converted HTDemucs ONNX model instead of Python-based Demucs
- Pure Rust implementation with no external language dependencies
- Significantly improved performance and reduced system requirements
- Simplified deployment - no need to install Python or Python packages

### Added
- ONNX Runtime integration for high-performance inference
- HTDemucs-ORT model (htdemucs_ort_v1) - converted from Meta's Demucs v4
- Built-in model registry for simplified model management
- Automatic model downloading with SHA-256 verification
- Progress tracking with `set_split_progress_callback()` and `SplitProgress` enum
- Model caching in system cache directories
- `prepare_model()` function for pre-loading models
- Comprehensive API documentation

### Previous Versions

Earlier versions (< 1.0.0) used a Python-based approach and are not compatible with this release.

[Unreleased]: https://github.com/gentij/stem-splitter-core/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/gentij/stem-splitter-core/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/gentij/stem-splitter-core/releases/tag/v1.2.0
[1.1.0]: https://github.com/gentij/stem-splitter-core/releases/tag/v1.1.0
[1.0.0]: https://github.com/gentij/stem-splitter-core/releases/tag/v1.0.0
