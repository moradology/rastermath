#!/usr/bin/env sh
# Regenerate the numexpr oracle fixture with pinned reference versions, then replay it.
set -eu
cd "$(dirname "$0")/../.."
uv run --python 3.12 --with numexpr==2.14.1 --with numpy==2.5.5 \
  python tools/oracle/numexpr_oracle.py tests/fixtures/numexpr_oracle.tsv
cargo test --test numexpr_oracle
