#!/usr/bin/env bash
# Closed-loop load test with oha (https://github.com/hatoo/oha), a Rust load generator.
# (A Python/httpx client tops out around 250 req/s and measures itself, not the server.)
#
#   scripts/loadtest.sh [URL] [CONCURRENCY...]
#   scripts/loadtest.sh http://localhost:8000 1 32 64
#
# No oha installed? `cargo install oha`, `brew install oha`, or `nix shell nixpkgs#oha`.
set -euo pipefail
URL="${1:-http://localhost:8000}"; shift || true
LEVELS=("${@:-1 32 64}"); read -r -a LEVELS <<< "${LEVELS[*]}"
N="${N:-2000}"
BODY='{"texts":["Hvad sker der med min pensionsopsparing, hvis jeg skifter job? Ratepension udbetales over mindst 10 år."],"input_type":"query"}'

printf "| concurrency | req/s | p50 ms | p95 ms | p99 ms | non-200 |\n|---:|---:|---:|---:|---:|---:|\n"
for c in "${LEVELS[@]}"; do
  out=$(oha -n "$N" -c "$c" --no-tui --output-format json -m POST \
        -H 'content-type: application/json' -d "$BODY" "$URL/v1/embed")
  python3 - "$c" <<PY
import json, sys
d = json.loads('''$out''')
s, p = d["summary"], d["latencyPercentiles"]
codes = d.get("statusCodeDistribution", {})
bad = sum(v for k, v in codes.items() if k != "200")
print(f"| {sys.argv[1]} | {s['requestsPerSec']:.0f} | {p['p50']*1e3:.1f} | {p['p95']*1e3:.1f} | {p['p99']*1e3:.1f} | {bad} |")
PY
done
