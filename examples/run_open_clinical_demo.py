#!/usr/bin/env python3
"""Public Reproducible Software Demonstration using UCI Breast Cancer Wisconsin (Diagnostic)
via scikit-learn (public domain, 100% offline, zero private data).

Demonstrates end-to-end Janus v0.2.0 execution outside neurosurgery on a small-N (N=150)
tabular dataset with 3 active declarative coherence rules (circular area, radius difference,
and conditional subgroup presence) and multivariable L2 logistic regression utility evaluation.
This is a software demonstration rather than an independent clinical replication of real-world
structural missingness.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer

REPO_ROOT = Path(__file__).resolve().parents[1]


def find_janus_cli() -> Path:
    for cand in (
        REPO_ROOT / "target" / "release" / "janus-cli",
        REPO_ROOT / "target" / "debug" / "janus-cli",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("janus-cli binary not found; run `cargo build --release --offline -p janus-cli` first")


def build_open_cohort(csv_path: Path, rules_path: Path, n_sub: int = 150) -> list[str]:
    ds = load_breast_cancer(as_frame=True)
    df = ds.frame.copy()
    rng = np.random.default_rng(42)
    pos_idx = rng.choice(
        df.index[df["target"] == 1].to_numpy(),
        size=int(round(n_sub * df["target"].mean())),
        replace=False,
    )
    neg_idx = rng.choice(
        df.index[df["target"] == 0].to_numpy(),
        size=n_sub - len(pos_idx),
        replace=False,
    )
    sub = df.loc[np.sort(np.concatenate([pos_idx, neg_idx]))].reset_index(drop=True)

    feat_cols = [
        "mean radius", "mean texture", "mean perimeter", "mean smoothness",
        "mean compactness", "mean concavity", "mean concave points", "mean symmetry",
        "worst radius", "worst texture", "worst perimeter", "worst area",
        "worst smoothness", "worst compactness",
    ]
    raw_names = [c.replace(" ", "_") for c in feat_cols]
    out_cols = raw_names + [
        "mean_diameter",
        "derived_circle_area",
        "derived_radius_diff",
        "tumor_tier",
        "subgroup_score",
        "diagnosis",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(out_cols)
        for _, row in sub.iterrows():
            mr = float(row["mean radius"])
            wr = float(row["worst radius"])
            mdiam = 2.0 * mr
            area = math.pi * (mdiam * 0.5) ** 2
            rdiff = wr - mr
            tier = "High" if mr >= 14.0 else "Standard"
            sub_score = f"{round(float(row['mean concavity']) * 10.0, 3):.3f}" if tier == "High" else "NA"
            diag = "Benign" if int(row["target"]) == 1 else "Malignant"
            vals = [f"{float(row[c]):.4f}" for c in feat_cols]
            w.writerow(vals + [f"{mdiam:.4f}", f"{area:.4f}", f"{rdiff:.4f}", tier, sub_score, diag])

    rules_path.write_text(
        """schema_version: "1"
contract_id: open-clinical-breast-cancer-v2
formula_rules:
  - id: derived_area_pi_r2
    target: derived_circle_area
    formula: { kind: circle_area_from_diameter, diameter_col: mean_diameter }
    tolerance: 0.05
  - id: radius_diff_formula
    target: derived_radius_diff
    formula: { kind: difference, minuend: worst_radius, subtrahend: mean_radius }
    tolerance: 0.01
conditional_presence_rules:
  - id: subgroup_score_high_tier_only
    target_col: subgroup_score
    condition_col: tumor_tier
    allowed_when_present: [High]
""",
        encoding="utf-8",
    )
    return raw_names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Skip tuned neural models for fast smoke check")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to copy aggregate benchmark_manifest.json")
    args = parser.parse_args()

    cli = find_janus_cli()
    cands = ["marginal", "row-bootstrap", "forest", "dag", "interaction-dag", "gaussian-copula", "cart-synthpop"]
    splits = [42, 101] if args.quick else [42, 101, 202, 303, 404]
    if not args.quick:
        cands.extend(["neural-ctgan-tuned", "neural-tvae-tuned"])

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        src = td_path / "open_clinical.csv"
        rules = td_path / "rules.yaml"
        cfg = td_path / "bench.yaml"
        out_dir = td_path / "bench_out"
        raw_names = build_open_cohort(src, rules, n_sub=150)

        coh_out = td_path / "coh.json"
        subprocess.run(
            [str(cli), "audit-coherence", "--input", str(src), "--rules", str(rules), "--output", str(coh_out)],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        coh = json.loads(coh_out.read_text(encoding="utf-8"))
        assert coh["rows_with_any_hard_violation"] == 0, f"Unexpected real violations: {coh}"
        assert coh["unevaluable_rule_count"] == 0, f"Unexpected unevaluable rules: {coh}"
        assert len(coh["per_rule"]) == 3, f"Expected 3 active rules, got {len(coh['per_rule'])}"

        cfg.write_text(
            f"""schema_version: "2"
protocol_id: open-software-demo-uci-breast-cancer-v020
contract_id: open-clinical-breast-cancer-v2
candidate_names: {json.dumps(cands)}
outer_split_seeds: {json.dumps(splits)}
train_proportion: 0.70
sample_count_per_draw: 100
inner_sample_seeds: [11]
min_count_suppression: 5
include_legacy_tvd: true
variable_order: {json.dumps(raw_names + ["tumor_tier", "subgroup_score", "diagnosis", "mean_diameter", "derived_circle_area", "derived_radius_diff"])}
utility_brier:
  task_name: benign_classification_multivariable_lr
  predictor: tumor_tier
  additional_predictors: []
  lr_predictors: {json.dumps(raw_names)}
  l2_lambda: 1.0
  target: diagnosis
  positive_values: [Benign]
  negative_values: [Malignant]
  alpha: 1.0
  predictor_available_before_target: true
privacy_config:
  quasi_identifiers: [mean_radius, mean_texture, tumor_tier]
  exclude_derived_columns: [mean_diameter, derived_circle_area, derived_radius_diff]
""",
            encoding="utf-8",
        )
        subprocess.run(
            [str(cli), "benchmark-suite", "--config", str(cfg), "--input", str(src), "--rules", str(rules), "--output", str(out_dir)],
            cwd=REPO_ROOT,
            check=True,
        )
        manifest_path = out_dir / "benchmark_manifest.json"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"OPEN SOFTWARE DEMO PASS | N=150 | splits={len(splits)} | candidates={len(cands)} | "
            f"rules=3 | software={m['software_version']}"
        )
        null_lr = m["real_vs_real_null_summary"]
        print(
            f"  REAL-VS-REAL NULL  LR_AUC={null_lr['lr_auc']['mean']:.3f} "
            f"RF_AUC={null_lr['rf_auc']['mean']:.3f} "
            f"TRTR_LR_AUC={null_lr['utility_lr_real_auc']['mean']:.3f} "
            f"TRTR_Brier={null_lr['utility_lr_real_brier']['mean']:.3f}"
        )
        for s in m["summaries"]:
            print(
                f"  {s['candidate_name']:18s} W1={s['wasserstein_mean_std']['mean']:.3f} "
                f"MMD2={s['rbf_mmd2']['mean']:.3f} "
                f"LR_AUC={s['forensic_lr_auc_roc']['mean']:.3f} "
                f"RF_AUC={s['forensic_rf_auc_roc']['mean']:.3f} "
                f"TSTR_AUC={s['utility_lr_synth_auc']['mean']:.3f} "
                f"RawHard={s['raw_hard_violation_rate']['mean']:.3f} "
                f"PostAlg={s['post_derived_algebraic_violation_rate']['mean']:.3f} "
                f"PostHard={s['post_derived_hard_violation_rate']['mean']:.3f} "
                f"DCR_sm={s['dcr_closer_to_train_share_size_matched']['mean']:.3f} "
                f"MIA={s['distance_mia_auc_roc']['mean']:.3f}"
            )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"Saved aggregate manifest to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
