#!/usr/bin/env python3
"""Generate a 100% fictional, parametrically simulated neurovascular cohort demo.

Creates:
  - examples/demo_neurovascular_fictional.csv (N=200 procedures, 185 fictional patients, 50 clinical variables + patient_id)
  - examples/coherence_rules_neurovascular_v2.yaml (24 hard invariants + 2 soft anatomical diagnostics)

Zero real patient data is read or referenced.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "demo_neurovascular_fictional.csv"
RULES_PATH = OUT_DIR / "coherence_rules_neurovascular_v2.yaml"

BRAND_BY_TYPE = {
    "FD": ["Derivo 2", "Surpass Evolve", "Silk Vista", "Pipeline Vantage", "FRED", "FRED X", "Derivo Mini"],
    "Braided": ["Accero", "LVIS EVO", "Leo"],
    "Laser-cut": ["Neuroform Atlas", "Acclino"],
}


def main() -> None:
    rng = np.random.default_rng(20261228)
    n_rows = 200
    # 185 fictional patients: 170 with 1 procedure, 15 with 2 procedures
    patient_ids = [f"FICT-{i:04d}" for i in range(1, 186)] + [f"FICT-{i:04d}" for i in range(1, 16)]
    rng.shuffle(patient_ids)

    base_prox = np.round(np.clip(rng.normal(3.80, 0.85, n_rows), 1.80, 6.50), 2)
    base_dist = np.round(np.clip(base_prox * rng.uniform(0.55, 0.96, n_rows), 1.20, 5.20), 2)
    # Introduce ~5% realistic proximal < distal inversions for soft diagnostic parity
    inv_idx = rng.choice(n_rows, size=10, replace=False)
    for k in inv_idx:
        base_dist[k] = round(min(5.20, base_prox[k] + rng.uniform(0.05, 0.35)), 2)

    mu_prox = round(float(np.mean(base_prox)), 5)
    mu_dist = round(float(np.mean(base_dist)), 5)

    headers = [
        "patient_id", "age_years", "sex", "aneurysm_laterality", "aneurysm_location",
        "parent_vessel_segment", "aneurysm_morphology", "aneurysm_longitudinal_diameter_mm",
        "aneurysm_transverse_diameter_mm", "aneurysm_neck_width_mm", "aneurysm_dome_height_mm",
        "treatment_group", "treatment_group_2", "stent_width_mm", "stent_length_mm",
        "stent_2_width_mm", "stent_2_length_mm", "stent_brand", "stent_type", "complication",
        "preop_transit_time", "early_postop_transit_time", "angio_followup_duration_months",
        "occlusion_level", "raymond_roy_class", "okelly_marotta_grade", "control_dsa_transit_time",
        "baseline_prox_parent_artery_diameter_mm", "postdeploy_prox_parent_artery_diameter_mm",
        "baseline_dist_parent_artery_diameter_mm", "postdeploy_dist_parent_artery_diameter_mm",
        "baseline_prox_area_mm2", "postdeploy_prox_area_mm2", "baseline_dist_area_mm2",
        "postdeploy_dist_area_mm2", "dist_area_change_proportion",
        "followup_prox_parent_artery_diameter_mm", "followup_dist_parent_artery_diameter_mm",
        "prox_diameter_change_pct", "immediate_prox_diameter_change_pct",
        "dist_diameter_change_pct", "immediate_dist_diameter_change_pct",
        "avgs_change_pct", "followup_prox_diameter_change_pct",
        "followup_dist_diameter_change_pct", "longterm_avgs_change_pct",
        "mean_centered_baseline_prox_diameter_mm", "mean_centered_baseline_dist_diameter_mm",
        "immediate_prox_diameter_change_mm", "immediate_dist_diameter_change_mm",
        "postdeploy_to_followup_prox_change_mm",
    ]

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for i in range(n_rows):
            pid = patient_ids[i]
            age = int(np.clip(round(rng.normal(55.0, 14.0)), 18, 82))
            sex = int(rng.choice([0, 1], p=[0.62, 0.38]))
            lat = str(rng.choice(["Left", "Right", "Midline"], p=[0.45, 0.39, 0.16]))
            loc = str(rng.choice(["Anterior Proximal", "Anterior Distal", "Posterior"], p=[0.68, 0.22, 0.10]))
            seg = str(rng.choice(["ICA_ophthalmic", "ICA_supraclinoid", "MCA_M1", "ACoA", "BA", "VA"], p=[0.30, 0.25, 0.18, 0.15, 0.07, 0.05]))
            morph = str(rng.choice(["Saccular", "Fusiform"], p=[0.94, 0.06]))
            d_long = round(float(np.clip(rng.lognormal(1.9, 0.5), 2.0, 28.0)), 2)
            d_trans = round(float(np.clip(d_long * rng.uniform(0.55, 1.20), 1.8, 26.0)), 2)
            neck = round(float(np.clip(d_trans * rng.uniform(0.45, 0.90), 1.2, 16.0)), 2)
            dome = round(float(np.clip(d_long * rng.uniform(0.60, 1.10), 1.5, 25.0)), 2)

            tx = str(rng.choice(["FD", "FDC", "SC"], p=[0.57, 0.20, 0.23]))
            tx2 = "FD" if tx in ("FD", "FDC") else "S"
            if tx2 == "FD":
                stype = "FD"
            else:
                stype = str(rng.choice(["Laser-cut", "Braided"], p=[0.80, 0.20]))
            brand = str(rng.choice(BRAND_BY_TYPE[stype]))
            sw = round(float(np.clip(base_prox[i] + rng.normal(0.3, 0.3), 2.0, 6.5)), 2)
            sl = int(rng.choice([15, 18, 20, 24, 25, 30, 35, 40]))
            if rng.random() < 0.14:
                s2w = f"{round(float(np.clip(sw * rng.uniform(0.75, 1.0), 2.0, 4.5)), 2):.2f}"
                s2l = str(int(rng.choice([15, 18, 20, 25, 30])))
            else:
                s2w, s2l = "NA", "NA"

            comp = str(rng.choice(
                ["No complication", "Stent malposition", "Stent occlusion", "Ischemia", "Dissection"],
                p=[0.86, 0.05, 0.03, 0.03, 0.03],
            ))
            tt_pre = int(np.clip(round(rng.normal(18.5, 3.2)), 11, 30))
            tt_early = int(np.clip(round(tt_pre + rng.normal(1.2, 2.5)), 6, 30))
            fup_mo = int(np.clip(round(rng.normal(11.0, 6.0)), 3, 35))

            has_occ = rng.random() < 0.60
            occ = str(rng.choice(["Complete", "Incomplete"], p=[0.80, 0.20])) if has_occ else "NA"
            if tx == "SC" and rng.random() < 0.90:
                rr = str(rng.choice(["Class 1", "Class 2"], p=[0.90, 0.10]))
            else:
                rr = "NA"
            if tx in ("FD", "FDC") and rng.random() < 0.50:
                okm = str(rng.choice(["Grade D", "Grade B2", "Grade B3", "Grade B1", "Grade C1"], p=[0.70, 0.12, 0.08, 0.05, 0.05]))
            else:
                okm = "NA"

            has_ctrl = rng.random() < 0.72
            tt_ctrl = int(np.clip(round(tt_pre - rng.normal(1.8, 2.8)), 9, 24)) if has_ctrl else None

            bp = float(base_prox[i])
            pp = round(float(np.clip(bp + rng.normal(0.05, 0.40), 1.9, 7.2)), 2)
            bd = float(base_dist[i])
            pd_ = round(float(np.clip(bd + rng.normal(0.10, 0.30), 1.3, 5.2)), 2)

            bpa = round(math.pi * (bp / 2.0) ** 2, 4)
            ppa = round(math.pi * (pp / 2.0) ** 2, 4)
            bda = round(math.pi * (bd / 2.0) ** 2, 4)
            pda = round(math.pi * (pd_ / 2.0) ** 2, 4)
            dist_area_prop = round((pda - bda) / bda, 6)

            is_occluded = rng.random() < 0.04
            fp = 0.0 if is_occluded else round(float(np.clip(pp + rng.normal(-0.4, 0.6), 0.5, 5.8)), 2)
            fd = 0.0 if is_occluded else round(float(np.clip(pd_ + rng.normal(-0.2, 0.5), 0.4, 4.5)), 2)

            ip_mm = round(pp - bp, 4)
            id_mm = round(pd_ - bd, 4)
            ip_pct = round((pp - bp) / bp * 100.0, 4)
            id_pct = round((pd_ - bd) / bd * 100.0, 4)
            avgs_pct = round((tt_early - tt_pre) / tt_pre * 100.0, 4)

            has_fup_change = rng.random() < 0.40
            fp_pct = f"{round((fp - bp) / bp * 100.0, 4):.4f}" if has_fup_change else "NA"
            fd_pct = f"{round((fd - bd) / bd * 100.0, 4):.4f}" if has_fup_change else "NA"
            pf_mm = f"{round(fp - pp, 4):.4f}" if has_fup_change else "NA"
            lt_avgs = f"{round((tt_ctrl - tt_pre) / tt_pre * 100.0, 4):.4f}" if (tt_ctrl is not None and rng.random() < 0.25) else "NA"

            mc_p = round(bp - mu_prox, 5)
            mc_d = round(bd - mu_dist, 5)

            w.writerow([
                pid, age, sex, lat, loc, seg, morph, d_long, d_trans, neck, dome,
                tx, tx2, sw, sl, s2w, s2l, brand, stype, comp,
                tt_pre, tt_early, fup_mo, occ, rr, okm, ("NA" if tt_ctrl is None else tt_ctrl),
                bp, pp, bd, pd_, bpa, ppa, bda, pda, dist_area_prop,
                fp, fd, ip_pct, ip_pct, id_pct, id_pct, avgs_pct,
                fp_pct, fd_pct, lt_avgs, mc_p, mc_d, ip_mm, id_mm, pf_mm,
            ])

    rules_yaml = f"""schema_version: "1"
contract_id: aneurysm-stent-hemodynamics-fictional-demo-v2

duplicate_rules:
  - id: dup_prox_diameter_change_pct
    col_a: prox_diameter_change_pct
    col_b: immediate_prox_diameter_change_pct
    tolerance: 1.0e-6
  - id: dup_dist_diameter_change_pct
    col_a: dist_diameter_change_pct
    col_b: immediate_dist_diameter_change_pct
    tolerance: 1.0e-6

formula_rules:
  - id: area_baseline_prox
    target: baseline_prox_area_mm2
    formula: {{ kind: circle_area_from_diameter, diameter_col: baseline_prox_parent_artery_diameter_mm }}
    tolerance: 0.05
  - id: area_postdeploy_prox
    target: postdeploy_prox_area_mm2
    formula: {{ kind: circle_area_from_diameter, diameter_col: postdeploy_prox_parent_artery_diameter_mm }}
    tolerance: 0.05
  - id: area_baseline_dist
    target: baseline_dist_area_mm2
    formula: {{ kind: circle_area_from_diameter, diameter_col: baseline_dist_parent_artery_diameter_mm }}
    tolerance: 0.05
  - id: area_postdeploy_dist
    target: postdeploy_dist_area_mm2
    formula: {{ kind: circle_area_from_diameter, diameter_col: postdeploy_dist_parent_artery_diameter_mm }}
    tolerance: 0.05
  - id: diff_immediate_prox_mm
    target: immediate_prox_diameter_change_mm
    formula: {{ kind: difference, minuend: postdeploy_prox_parent_artery_diameter_mm, subtrahend: baseline_prox_parent_artery_diameter_mm }}
    tolerance: 0.05
  - id: diff_immediate_dist_mm
    target: immediate_dist_diameter_change_mm
    formula: {{ kind: difference, minuend: postdeploy_dist_parent_artery_diameter_mm, subtrahend: baseline_dist_parent_artery_diameter_mm }}
    tolerance: 0.05
  - id: pct_immediate_prox
    target: immediate_prox_diameter_change_pct
    formula: {{ kind: percent_change, current: postdeploy_prox_parent_artery_diameter_mm, baseline: baseline_prox_parent_artery_diameter_mm }}
    tolerance: 0.5
  - id: pct_immediate_dist
    target: immediate_dist_diameter_change_pct
    formula: {{ kind: percent_change, current: postdeploy_dist_parent_artery_diameter_mm, baseline: baseline_dist_parent_artery_diameter_mm }}
    tolerance: 0.5
  - id: prop_dist_area_change
    target: dist_area_change_proportion
    formula: {{ kind: proportion_change, current: postdeploy_dist_area_mm2, baseline: baseline_dist_area_mm2 }}
    tolerance: 0.05
  - id: pct_avgs_change
    target: avgs_change_pct
    formula: {{ kind: percent_change, current: early_postop_transit_time, baseline: preop_transit_time }}
    tolerance: 0.5
  - id: pct_longterm_avgs_change
    target: longterm_avgs_change_pct
    formula: {{ kind: percent_change, current: control_dsa_transit_time, baseline: preop_transit_time }}
    tolerance: 0.5
    preserve_target_missing: true
  - id: pct_followup_prox
    target: followup_prox_diameter_change_pct
    formula: {{ kind: percent_change, current: followup_prox_parent_artery_diameter_mm, baseline: baseline_prox_parent_artery_diameter_mm }}
    tolerance: 0.5
    preserve_target_missing: true
  - id: pct_followup_dist
    target: followup_dist_diameter_change_pct
    formula: {{ kind: percent_change, current: followup_dist_parent_artery_diameter_mm, baseline: baseline_dist_parent_artery_diameter_mm }}
    tolerance: 0.5
    preserve_target_missing: true
  - id: diff_postdeploy_to_followup_prox_mm
    target: postdeploy_to_followup_prox_change_mm
    formula: {{ kind: difference, minuend: followup_prox_parent_artery_diameter_mm, subtrahend: postdeploy_prox_parent_artery_diameter_mm }}
    tolerance: 0.05
    preserve_target_missing: true
  - id: mc_baseline_prox
    target: mean_centered_baseline_prox_diameter_mm
    formula: {{ kind: mean_centered, raw_col: baseline_prox_parent_artery_diameter_mm, center_offset: {mu_prox} }}
    tolerance: 0.05
  - id: mc_baseline_dist
    target: mean_centered_baseline_dist_diameter_mm
    formula: {{ kind: mean_centered, raw_col: baseline_dist_parent_artery_diameter_mm, center_offset: {mu_dist} }}
    tolerance: 0.05

mapping_rules:
  - id: map_tx_to_tx2
    source_col: treatment_group
    target_col: treatment_group_2
    allowed_map:
      FD: [FD]
      FDC: [FD]
      SC: [S]
  - id: map_tx_to_stent_type
    source_col: treatment_group
    target_col: stent_type
    allowed_map:
      FD: [FD]
      FDC: [FD]
      SC: [Braided, Laser-cut]
  - id: map_stent_brand_to_type
    source_col: stent_brand
    target_col: stent_type
    allowed_map:
      Accero: [Braided]
      Acclino: [Laser-cut]
      Derivo 2: [FD]
      Derivo Mini: [FD]
      FRED: [FD]
      FRED X: [FD]
      LVIS EVO: [Braided]
      Leo: [Braided]
      Neuroform Atlas: [Laser-cut]
      Pipeline Vantage: [FD]
      Silk Vista: [FD]
      Surpass Evolve: [FD]

conditional_presence_rules:
  - id: raymond_roy_sc_only
    target_col: raymond_roy_class
    condition_col: treatment_group
    allowed_when_present: [SC]
  - id: okelly_marotta_fd_or_fdc
    target_col: okelly_marotta_grade
    condition_col: treatment_group
    allowed_when_present: [FD, FDC]

missing_parity_rules:
  - id: stent_2_width_length_parity
    col_a: stent_2_width_mm
    col_b: stent_2_length_mm

conditional_equality_rules:
  - id: followup_prox_occlusion_consistency
    trigger_col: followup_prox_parent_artery_diameter_mm
    trigger_value: 0.0
    target_col: followup_prox_diameter_change_pct
    expected_value: -100.0
    tolerance: 0.05
    bidirectional: true
  - id: followup_dist_occlusion_consistency
    trigger_col: followup_dist_parent_artery_diameter_mm
    trigger_value: 0.0
    target_col: followup_dist_diameter_change_pct
    expected_value: -100.0
    tolerance: 0.05
    bidirectional: true

soft_plausibility_rules:
  - id: soft_aneurysm_long_gte_trans
    col_a: aneurysm_longitudinal_diameter_mm
    col_b: aneurysm_transverse_diameter_mm
    operator: gte
  - id: soft_baseline_prox_gte_dist
    col_a: baseline_prox_parent_artery_diameter_mm
    col_b: baseline_dist_parent_artery_diameter_mm
    operator: gte
"""
    RULES_PATH.write_text(rules_yaml, encoding="utf-8")
    print(f"Wrote {CSV_PATH.name} ({n_rows} rows, {len(set(patient_ids))} fictional patients, {len(headers)} cols) and {RULES_PATH.name}")


if __name__ == "__main__":
    main()
