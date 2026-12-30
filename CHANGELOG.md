# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-31

### Fixed
- docs.rs build: the README's `LICENSE` links are now absolute URLs, so the README included as crate documentation no longer fails rustdoc's `-D warnings` with `unresolved link to LICENSE`

## [0.1.0] - 2026-12-31

### Added
- Complex-to-complex plans (`Plan`) for any length in `f32` and `f64`: Stockham mixed-radix Cooley–Tukey with codelets for radices 2, 3, 4, 5, 7, 11 and 13, Rader's algorithm for primes and Bluestein's algorithm for lengths with large prime factors
- `Planner` with `Estimate` (cost model) and `Measure` (times the candidate strategies) planning, and exportable/importable wisdom
- `execute_with_scratch` and `scratch_len` to reuse the ping-pong buffer across calls
- Real-input transforms `R2cPlan` and `C2rPlan`, and the real-to-real DCT-II/III and DST-II/III (`R2rPlan`)
- Batched/strided transforms (`PlanMany`) and N-dimensional transforms (`PlanNd`) with optional scoped-thread parallelism
- `f64x2` SIMD codelets for radices 5, 7, 11 and 13 through the safe `wide` crate; this crate contains no `unsafe`
- Benchmarks against `rustfft` (`cargo bench --bench c2c`, `--bench c2c_f32`)

[Unreleased]: https://github.com/hirosassa/fftplan/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/hirosassa/fftplan/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hirosassa/fftplan/releases/tag/v0.1.0
