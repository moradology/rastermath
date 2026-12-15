# Pointwise expression fusion benchmarks

The general VM improved all 54 median timings on this ARM64 Mac. The largest gain came from masked conditionals, which previously interpreted the entire expression per pixel. Unmasked transcendental performance improved by 10–17% with the existing native math functions.

## Reproduction

Run from the checkout with Rust 1.95.0 on `aarch64-apple-darwin`.

```sh
tools/bench-pair.sh 136e43583d7be62dfb3622ffa18b0b21bf59beb1
```

The harness builds both libraries in release mode, then alternates their order in one process on identical, reused buffers. Each sample processes 1,048,576 pixels. The tables give medians of 21 samples after three warmups. Compilation and input generation are outside the timer. The first round checks every pixel of both builds against the original scalar evaluator, comparing bits except for NaN payloads.

The expressions in [expressions.rs](expressions.rs) use one-based bands, `clip` and `**`. Finite and NaN inputs use `eval_slices`. The NaN case replaces every sixteenth pixel of the first band. The mask case uses finite bands with every sixteenth mask byte zero and calls `eval_slices_masked`.

## Median nanoseconds per pixel

Each cell gives baseline → candidate and the ratio of medians. Results describe this host and workload. Timing varies with CPU frequency, especially on short rows.

| Expression | Pixels | Finite | NaN | Explicit mask |
|---|---:|---:|---:|---:|
| NDVI | 256 | 0.2367 → 0.1860 (1.27×) | 0.1782 → 0.1524 (1.17×) | 0.2273 → 0.1958 (1.16×) |
| NDVI | 1,024 | 0.1576 → 0.1208 (1.30×) | 0.1498 → 0.1145 (1.31×) | 0.1839 → 0.1538 (1.20×) |
| NDVI | 65,536 | 0.1248 → 0.1039 (1.20×) | 0.1248 → 0.1034 (1.21×) | 0.1560 → 0.1356 (1.15×) |
| EVI | 256 | 2.1845 → 0.7931 (2.75×) | 2.1934 → 0.7960 (2.76×) | 2.4442 → 0.8259 (2.96×) |
| EVI | 1,024 | 2.0896 → 0.6898 (3.03×) | 2.0871 → 0.6889 (3.03×) | 2.3381 → 0.7153 (3.27×) |
| EVI | 65,536 | 2.0695 → 0.6915 (2.99×) | 2.0757 → 0.6930 (3.00×) | 2.3108 → 0.7110 (3.25×) |
| SAVI | 256 | 1.5778 → 0.5215 (3.02×) | 1.5865 → 0.5256 (3.02×) | 1.8136 → 0.5548 (3.27×) |
| SAVI | 1,024 | 1.4756 → 0.4164 (3.54×) | 1.5013 → 0.4165 (3.60×) | 1.7014 → 0.4449 (3.82×) |
| SAVI | 65,536 | 1.4567 → 0.4125 (3.53×) | 1.4552 → 0.4148 (3.51×) | 1.6703 → 0.4315 (3.87×) |
| Conditional | 256 | 1.9215 → 1.2415 (1.55×) | 1.8804 → 1.2519 (1.50×) | 14.3701 → 1.2877 (11.16×) |
| Conditional | 1,024 | 1.9032 → 1.1475 (1.66×) | 1.8677 → 1.1385 (1.64×) | 14.3282 → 1.1646 (12.30×) |
| Conditional | 65,536 | 1.9194 → 1.1188 (1.72×) | 1.8751 → 1.1182 (1.68×) | 14.2695 → 1.1404 (12.51×) |
| Transcendental | 256 | 5.6847 → 5.1033 (1.11×) | 5.6630 → 5.0441 (1.12×) | 13.4573 → 5.1253 (2.63×) |
| Transcendental | 1,024 | 5.8778 → 5.3462 (1.10×) | 5.8480 → 5.3076 (1.10×) | 13.4433 → 5.3159 (2.53×) |
| Transcendental | 65,536 | 6.2524 → 5.3862 (1.16×) | 6.2355 → 5.3393 (1.17×) | 13.7568 → 5.4146 (2.54×) |
| Gamma | 256 | 3.3025 → 2.9290 (1.13×) | 3.2130 → 2.8769 (1.12×) | 7.6928 → 2.9726 (2.59×) |
| Gamma | 1,024 | 3.2958 → 2.8465 (1.16×) | 3.2066 → 2.7848 (1.15×) | 7.7341 → 2.8577 (2.71×) |
| Gamma | 65,536 | 3.2893 → 2.8475 (1.16×) | 3.2048 → 2.7764 (1.15×) | 7.8039 → 2.8574 (2.73×) |
