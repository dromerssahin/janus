#!/usr/bin/env bash
set -euo pipefail

# One-command public verification demo for Janus v0.2.0 (zero private patient data required).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OFFLINE_FLAG=""
if [[ "${JANUS_OFFLINE:-0}" == "1" ]]; then
  OFFLINE_FLAG="--offline"
fi

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[0/3] Synchronizing locked Python environment (.venv)..."
  uv sync ${OFFLINE_FLAG}
fi

if [[ -x "target/release/janus-cli" ]]; then
  CLI="target/release/janus-cli"
elif [[ -x "target/debug/janus-cli" ]]; then
  CLI="target/debug/janus-cli"
else
  cargo build --release ${OFFLINE_FLAG} -p janus-cli
  CLI="target/release/janus-cli"
fi

TMP_OUT="$(mktemp -d -t janus-public-demo-XXXXXX)"
trap 'rm -rf "$TMP_OUT"' EXIT

echo "[1/3] Auditing fictional neurovascular cohort (200 procedures, 185 patients)..."
"$CLI" audit-coherence \
  --input examples/demo_neurovascular_fictional.csv \
  --rules examples/coherence_rules_neurovascular_v2.yaml \
  --apply-derivations \
  --output "$TMP_OUT/fictional_coherence.json"

python3 -c "
import json
d = json.load(open('$TMP_OUT/fictional_coherence.json'))
assert d['raw']['rows_with_any_hard_violation'] == 0, d['raw']
assert d['post_derived']['rows_with_any_hard_violation'] == 0, d['post_derived']
print('  OK: 0/200 hard violations on fictional cohort.')
"

echo "[2/3] Running patient-grouped in-memory benchmark suite on fictional cohort..."
"$CLI" benchmark-suite \
  --config examples/benchmark_demo_neurovascular.yaml \
  --input examples/demo_neurovascular_fictional.csv \
  --rules examples/coherence_rules_neurovascular_v2.yaml \
  --patient-id-column patient_id \
  --output "$TMP_OUT/fictional_bench"

python3 -c "
import json
raw = open('$TMP_OUT/fictional_bench/benchmark_manifest.json').read()
assert 'FICT-' not in raw, 'patient_id leaked!'
m = json.loads(raw)
assert m['patient_grouped_split'] is True
print(f\"  OK: {len(m['draws'])} draws, 0 ID leaks, version={m['software_version']}.\")
"

echo "[3/3] Running UCI Breast Cancer public reproducible software demonstration (--quick)..."
.venv/bin/python examples/run_open_clinical_demo.py --quick

echo "PUBLIC DEMO COMPLETE: all checks passed with zero files written to repository."
