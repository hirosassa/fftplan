# fftplan

[![Crates.io](https://img.shields.io/crates/v/fftplan.svg)](https://crates.io/crates/fftplan)
[![Documentation](https://docs.rs/fftplan/badge.svg)](https://docs.rs/fftplan)
[![build](https://github.com/hirosassa/fftplan/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/hirosassa/fftplan/actions/workflows/test.yaml)
[![codecov](https://codecov.io/gh/hirosassa/fftplan/branch/main/graph/badge.svg)](https://codecov.io/gh/hirosassa/fftplan)
[![License: MIT](https://img.shields.io/crates/l/fftplan.svg)](https://github.com/hirosassa/fftplan/blob/main/LICENSE)

A pure Rust FFT library with an FFTW-style **planner**: plan once for a length, then execute
many times. No C library, no bindings, and no `unsafe` in this crate.

- Complex-to-complex transforms of **any length** (`f32` and `f64`)
- Real-to-complex / complex-to-real, DCT-II/III and DST-II/III
- Batched/strided and N-dimensional transforms, with optional scoped-thread parallelism
- `Estimate` planning (cost model) and `Measure` planning (times the candidates), plus
  exportable **wisdom** so measurements are done only once
- Same sign and scaling conventions as FFTW: the forward transform uses `exp(-2πi jk/n)` and
  neither direction normalises (a forward followed by a backward transform scales by `n`)

fftplan is an independent implementation inspired by FFTW's design. It shares no code with
FFTW, which is GPL-licensed.

## Install

```sh
cargo add fftplan
```

or in `Cargo.toml`:

```toml
[dependencies]
fftplan = "0.1"
```

The minimum supported Rust version is 1.85.

## Usage

### Forward and inverse transform

```rust
use fftplan::{Complex, Direction, Plan};

let n = 8;
let forward = Plan::<f64>::new(n, Direction::Forward).unwrap();
let backward = Plan::<f64>::new(n, Direction::Backward).unwrap();

let signal: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(i as f64, 0.0)).collect();
let mut spectrum = vec![Complex::ZERO; n];
forward.execute(&signal, &mut spectrum).unwrap();

// Neither direction normalises, so divide by n after a round trip.
let mut recovered = vec![Complex::ZERO; n];
backward.execute(&spectrum, &mut recovered).unwrap();
for (x, y) in signal.iter().zip(&recovered) {
    assert!((x.re - y.re / n as f64).abs() < 1e-12);
}
```

### Reusing scratch space in a loop

`execute` allocates its ping-pong buffer on every call. In a hot loop, allocate it once:

```rust
use fftplan::{Complex, Direction, Plan};

let plan = Plan::<f32>::new(1024, Direction::Forward).unwrap();
let mut scratch = vec![Complex::ZERO; plan.scratch_len()];
let mut input = vec![Complex::new(1.0, 0.0); 1024];
let mut output = vec![Complex::ZERO; 1024];

for frame in 0..4 {
    input[0] = Complex::new(frame as f32, 0.0);
    plan.execute_with_scratch(&input, &mut output, &mut scratch).unwrap();
}
```

### Measured planning and wisdom

`Planner` with `PlannerFlags::Measure` times the candidate algorithms for each length. Save the
result so a later run can skip the measurement:

```rust
use fftplan::{Direction, Planner, PlannerFlags};

let mut planner = Planner::new(PlannerFlags::Measure);
let plan = planner.plan::<f64>(1001, Direction::Forward).unwrap();
println!("chose {}", plan.strategy());

let wisdom = planner.export_wisdom(); // persist this string however you like

let mut later = Planner::new(PlannerFlags::Estimate);
later.import_wisdom(&wisdom).unwrap();
let same = later.plan::<f64>(1001, Direction::Forward).unwrap();
assert_eq!(plan.strategy(), same.strategy());
```

### Real input

A real signal of length `n` has a conjugate-symmetric spectrum, so only `n/2 + 1` bins are
computed:

```rust
use fftplan::{C2rPlan, Complex, R2cPlan};

let n = 10;
let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();

let mut spectrum = vec![Complex::ZERO; n / 2 + 1];
R2cPlan::<f64>::new(n).unwrap().execute(&x, &mut spectrum).unwrap();

let mut back = vec![0.0; n];
C2rPlan::<f64>::new(n).unwrap().execute(&spectrum, &mut back).unwrap();
assert!((back[3] / n as f64 - x[3]).abs() < 1e-12);
```

### Multi-dimensional data

```rust
use fftplan::{Complex, Direction, PlanNd};

// Row-major 4 x 6 array; the last dimension is contiguous.
let plan = PlanNd::<f64>::new(&[4, 6], Direction::Forward).unwrap();
let mut data = vec![Complex::new(1.0, 0.0); 24];
plan.execute_inplace(&mut data).unwrap(); // or execute_inplace_parallel(&mut data, 4)
assert!((data[0].re - 24.0).abs() < 1e-12); // DC bin of a constant signal
```

### Cosine and sine transforms

```rust
use fftplan::{R2rKind, R2rPlan};

let x = [1.0_f64, 2.0, 3.0, 4.0];
let mut y = [0.0; 4];
R2rPlan::<f64>::new(4, R2rKind::Redft10).unwrap().execute(&x, &mut y).unwrap(); // DCT-II
assert!((y[0] - 20.0).abs() < 1e-12); // 2 * sum(x)
```

## Benchmarks

Complex-to-complex, forward, single thread, scratch space reused on both sides. Times are
nanoseconds per transform; the ratio is fftplan / [rustfft](https://crates.io/crates/rustfft)
(below 1.00 means fftplan is faster).

Apple M4 Max, rustc 1.101, `cargo bench`, release profile.

**`f64`**

| n | factorisation | fftplan (ns) | rustfft (ns) | ratio |
|---:|---|---:|---:|---:|
| 64 | 2⁶ | 88 | 106 | 0.83 |
| 256 | 2⁸ | 442 | 484 | 0.91 |
| 1024 | 2¹⁰ | 2 142 | 2 320 | 0.92 |
| 4096 | 2¹² | 11 498 | 11 799 | 0.97 |
| 65536 | 2¹⁶ | 252 879 | 285 563 | 0.89 |
| 360 | 2³·3²·5 | 1 024 | 1 032 | 0.99 |
| 1000 | 2³·5³ | 3 449 | 6 712 | 0.51 |
| 143 | 11·13 | 519 | 318 | 1.63 |
| 1001 | 7·11·13 | 5 039 | 4 289 | 1.17 |
| 2197 | 13³ | 12 652 | 11 698 | 1.08 |
| 1009 | prime | 10 059 | 14 101 | 0.71 |

**`f32`**

| n | factorisation | fftplan (ns) | rustfft (ns) | ratio |
|---:|---|---:|---:|---:|
| 64 | 2⁶ | 76 | 72 | 1.06 |
| 256 | 2⁸ | 334 | 314 | 1.06 |
| 1024 | 2¹⁰ | 1 476 | 1 514 | 0.97 |
| 4096 | 2¹² | 6 878 | 7 096 | 0.97 |
| 65536 | 2¹⁶ | 150 420 | 158 534 | 0.95 |
| 360 | 2³·3²·5 | 1 049 | 745 | 1.41 |
| 1000 | 2³·5³ | 4 018 | 5 618 | 0.72 |
| 143 | 11·13 | 385 | 240 | 1.60 |
| 1001 | 7·11·13 | 3 980 | 3 755 | 1.06 |
| 2197 | 13³ | 8 352 | 9 216 | 0.91 |
| 1009 | prime | 8 369 | 11 997 | 0.70 |

These are single-machine numbers and depend on the CPU. Powers of two and lengths with
large prime factors are on par or faster; small lengths built from radix 3, 5, 11 and 13 are
up to ~1.6x slower. Reproduce with:

```sh
cargo bench --bench c2c       # f64
cargo bench --bench c2c_f32   # f32
```

## Why it is fast

- **Stockham autosort stages.** Every stage reads one buffer and writes the other, so there
  is no bit-reversal pass. Each stage touches `g` contiguous elements per row, which the
  compiler vectorises.
- **Straight-line codelets** for radices 2, 3, 4, 5, 7, 11 and 13, with radix-4 stages
  preferred for powers of two. The odd radices use real/odd pairing, and for `f64` the radix
  5–13 codelets keep one complex number per `f64x2` register via the safe
  [`wide`](https://crates.io/crates/wide) crate.
- **Specialised at compile time.** The transform direction and "this stage's twiddles are
  all 1" are const generics, so the inner loops carry no direction branch and the first
  stage skips its complex multiplies. The last stage (one column) has its own loop.
- **Twiddles are precomputed per stage** in `f64` and narrowed, so `f32` plans get correctly
  rounded factors and the hot loop never calls `sin` or `cos`.
- **The right algorithm per length.** Mixed-radix Cooley–Tukey, Rader (a prime length as a
  length-`p-1` convolution) and Bluestein (any length as a power-of-two convolution) are all
  candidates. The planner picks by a cost model, or by timing the candidates (`Measure`) and
  remembering the winner as wisdom.
- **No allocation in the hot path** if you pass your own scratch buffer.

## Design notes

- This crate forbids `unsafe` (`unsafe_code = "forbid"`). The `f64` SIMD kernels go through
  `wide`, which contains the `unsafe` itself.
- Lints are strict: no `unwrap`, `expect`, indexing, `as` casts, or unchecked integer
  arithmetic outside tests. Failures are returned as `Error`.
- `benches/` also holds experiments that did **not** pay off on this machine and were not
  merged: a port of the *reflect* FFT kernel, planar (split re/im) layouts, and
  `wide`-based pair kernels. Their results are recorded in the file headers.

## Limitations

- Multi-threading exists for N-dimensional plans only, not for a single 1D transform.
- DCT/DST types I and IV are not implemented.
- Some small lengths (for example 143 = 11·13, and 360 in `f32`) are still slower than rustfft.

## License

MIT. See [LICENSE](https://github.com/hirosassa/fftplan/blob/main/LICENSE).
