# HTDemucs CPU reference

`htdemucs_cpu_pcm16.json` records signed PCM16 samples from the real CLI on
`87738b9`, using the synthetic input in `tests/real_model_cpu.rs`. It was
captured with Rust 1.98.0 on Apple Silicon (`aarch64-apple-darwin`), the locked
`ort` 2.0.0-rc.11 / ONNX Runtime 1.23.2, and one thread each for ORT intra-op,
ORT inter-op, and Rayon. ORT parallel execution was disabled.

The model is pinned to manifest revision `e658666494d741b77fdc0e95d223d541d3dc3a36`
and the artifact's SHA-256 is verified by the test. Both JSON arrays are ordered
`[stem][region][point][channel]`, with stems in vocals, drums, bass, other order
and channels left then right. `regions` uses the anchors in `REGIONS`, with
16 samples 67 frames apart. `seams` records 17 consecutive frames around each
hop, starting eight frames before the boundary.

This is a regression reference for this implementation, not an independent
reference for Demucs separation quality. The test separately checks timing by
comparing the sum of the stems against the input near the same anchors. Do not
replace the fixture to make a surprising failure pass: inspect the waveform
change and confirm it is intended before recording a new reference.

The same test target also has an opt-in range check. It separates a 32-second
synthetic clip and a 15-second range using the same warmed CPU engine, then
compares each ranged stem sample against the corresponding full-split sample.
It also extracts just two stems across a window boundary, checks that only those
WAVs were written, and compares their samples with the full split. The ranges
use half-open decoded source frames. The test prints both elapsed times without
asserting a speedup. To avoid running the golden test concurrently with the
timing run:

```sh
cargo test --locked --release --no-default-features --test real_model_cpu -- --ignored --test-threads 1 --nocapture
```
