# Releasing

## Release verification

Run the [oracle workflow](https://github.com/moradology/rastermath/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.

Run `cargo test --test spatial_oracle` to replay deterministic grids. CI regenerates focal statistics with NumPy and Sobel gradients with SciPy. NaN masks, extrema and directional derivatives must match exactly. Mean, population standard deviation and magnitude allow relative error of twice the f32 machine epsilon. Sobel masks include the center and nonzero taps.
