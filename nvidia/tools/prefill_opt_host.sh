#!/bin/sh
# Runs the Wave 13P prefill planner (cpu_share, pack_cpu_windows, the R2 cost curve) and its unit tests (module opt_tests) on their own: the two
# marked regions of src/gpumodel/prefill.rs are cut out and compiled with plain rustc, without the crate, cargo or a GPU.
# usage: nvidia/tools/prefill_opt_host.sh [outdir [test-binary args, e.g. a name filter or --nocapture]]   (default outdir: <repo>/logs/prefill-opt-host, gitignored)
set -e
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:-"$repo/logs/prefill-opt-host"}
[ $# -gt 0 ] && shift
src="$repo/nvidia/src/gpumodel/prefill.rs"
mkdir -p "$out"
{
  echo '#![allow(dead_code)]'
  sed -n '/^\/\/ host-begin/,/^\/\/ host-end/p' "$src"
  sed -n '/^\/\/ host-test-begin/,/^\/\/ host-test-end/p' "$src"
} > "$out/prefill_opt_host.rs"
rustc --edition 2024 -O --test "$out/prefill_opt_host.rs" -o "$out/prefill_opt_host"
"$out/prefill_opt_host" "$@"
