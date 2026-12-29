#!/usr/bin/env python3
"""Thin Python bridge for training and sampling CTGAN/TVAE models in Janus.

Decision & Rationale:
- Keeps neural model execution (PyTorch/ctgan) behind a narrow, study-agnostic
  CLI boundary invoked by `janus-cli generate --generator neural-ctgan`.
- Preserves Janus's Rust core free of Python/LibTorch runtime dependencies.
- Enforces deterministic seeding across Python, NumPy, PyTorch, and CTGAN/TVAE,
  and emits a complete JSON manifest with hyperparameters, epochs, seed,
  dataset fingerprint, and environment versions.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import inspect
import json
import math
import os
import platform
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

# Prevent Linux OpenMP/BLAS thread oversubscription and fork deadlocks.
for _omp_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_omp_var, "1")

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import torch
import ctgan
from ctgan import CTGAN, TVAE

_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def set_deterministic_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for deterministic execution."""
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True avoids crashing on ops without deterministic kernels while
    # still enforcing deterministic algorithms wherever PyTorch supports them.
    torch.use_deterministic_algorithms(True, warn_only=True)


def _set_model_random_state(model: CTGAN | TVAE, seed: int) -> None:
    """Apply a deterministic random state to a CTGAN/TVAE synthesizer."""
    if not hasattr(model, "set_random_state"):
        return
    if seed < (1 << 32):
        model.set_random_state(seed)
    else:
        model.set_random_state(
            (np.random.RandomState(seed=seed & 0xFFFFFFFF), torch.Generator().manual_seed(seed))
        )


def sha256_file(path: Path) -> str:
    """Compute a prefixed SHA-256 fingerprint of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def sha256_canonical_json(value: Any) -> str:
    """Compute a prefixed SHA-256 fingerprint over canonical JSON."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def is_missing_token(raw: Any) -> bool:
    """Return True if raw represents a missing value (None, blank, or case-insensitive 'NA')."""
    if raw is None:
        return True
    if isinstance(raw, float) and math.isnan(raw):
        return True
    trimmed = str(raw).strip()
    return trimmed == "" or trimmed.upper() == "NA"


def _validate_seed(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return int(value)


def _scalar_to_token(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float value in input rows: {value!r}")
        return str(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"Unsupported cell value type in input rows: {type(value).__name__}")


def _try_parse_finite_float(token: str) -> float | None:
    s = token.strip()
    if not s or "_" in s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _unique_indicator_name(col: str, existing: set[str]) -> str:
    candidate = f"__janus_missing_{col}"
    suffix = 1
    while candidate in existing:
        candidate = f"__janus_missing_{col}_{suffix}"
        suffix += 1
    existing.add(candidate)
    return candidate


def _parse_stdio_table(
    raw_columns: Any,
    raw_rows: Any,
) -> tuple[list[str], list[list[str]]]:
    if not isinstance(raw_rows, list) or len(raw_rows) == 0:
        raise ValueError("'rows' must be a non-empty list")

    first = raw_rows[0]
    if isinstance(first, dict):
        if raw_columns is None:
            columns = [str(k) for k in first.keys()]
        else:
            if not isinstance(raw_columns, list) or not all(
                isinstance(c, str) and c != "" for c in raw_columns
            ):
                raise ValueError("'columns' must be a non-empty list of non-empty strings")
            columns = list(raw_columns)
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("'columns' must be non-empty and contain unique names")
        expected_keys = set(columns)
        matrix: list[list[str]] = []
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, dict):
                raise ValueError(f"rows[{idx}] must be an object matching row 0")
            if set(row.keys()) != expected_keys:
                raise ValueError(f"rows[{idx}] keys do not match expected columns {columns}")
            matrix.append([_scalar_to_token(row[c]) for c in columns])
        return columns, matrix

    if isinstance(first, list):
        if not isinstance(raw_columns, list) or not raw_columns or not all(
            isinstance(c, str) and c != "" for c in raw_columns
        ):
            raise ValueError("'columns' is required as a list of non-empty strings when rows are lists")
        columns = list(raw_columns)
        if len(set(columns)) != len(columns):
            raise ValueError("'columns' must contain unique names")
        matrix = []
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, list):
                raise ValueError(f"rows[{idx}] must be a list matching row 0")
            if len(row) != len(columns):
                raise ValueError(
                    f"rows[{idx}] length {len(row)} does not match columns length {len(columns)}"
                )
            matrix.append([_scalar_to_token(cell) for cell in row])
        return columns, matrix

    raise ValueError("'rows' must be a list of lists or a list of objects")


def _prepare_stdio_dataframe(
    columns: list[str],
    matrix: list[list[str]],
    configured_discrete: list[str] | None,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, str], set[str]]:
    """Build an in-memory DataFrame for CTGAN/TVAE preserving missingness semantics.

    - Discrete columns preserve missing tokens ("" or case-insensitive "NA") as explicit "NA"
      with object dtype so pandas never coerces "NA" to NaN.
    - All-missing columns are treated as discrete with category ["NA"].
    - Numeric columns with both observed numeric values and missing values use a companion
      discrete indicator column `__janus_missing_<col>` ("1"/"0") and fill missing positions
      internally with the training median only for CTGAN/TVAE model fitting.
    - Tracks `int_cols` so decoded synthetic integer columns avoid spurious `.0` suffixes.
    """
    if configured_discrete is not None:
        if not isinstance(configured_discrete, list) or not all(
            isinstance(c, str) for c in configured_discrete
        ):
            raise ValueError("discrete_columns must be a list of column names")
        unknown = [c for c in configured_discrete if c not in columns]
        if unknown:
            raise ValueError(f"Configured discrete_columns not found in dataset: {unknown}")
        configured_set = set(configured_discrete)
    else:
        configured_set = None

    used_names = set(columns)
    series_map: dict[str, pd.Series] = {}
    public_discrete: list[str] = []
    fit_discrete: list[str] = []
    indicator_for_col: dict[str, str] = {}
    int_cols: set[str] = set()

    for col_idx, col in enumerate(columns):
        raw_col = [row[col_idx] for row in matrix]
        missing_flags = [is_missing_token(val) for val in raw_col]
        observed = [val.strip() for val, is_miss in zip(raw_col, missing_flags) if not is_miss]

        if not observed:
            series_map[col] = pd.Series(["NA"] * len(raw_col), dtype=object)
            public_discrete.append(col)
            fit_discrete.append(col)
            continue

        if configured_set is not None and col in configured_set:
            discrete_vals = ["NA" if is_miss else val for val, is_miss in zip(raw_col, missing_flags)]
            series_map[col] = pd.Series(discrete_vals, dtype=object)
            public_discrete.append(col)
            fit_discrete.append(col)
            continue

        parsed_floats = [_try_parse_finite_float(tok) for tok in observed]
        is_numeric = all(v is not None for v in parsed_floats)

        if not is_numeric:
            if configured_set is not None:
                raise ValueError(
                    f"Non-discrete column '{col}' contains non-numeric observed values"
                )
            discrete_vals = ["NA" if is_miss else val for val, is_miss in zip(raw_col, missing_flags)]
            series_map[col] = pd.Series(discrete_vals, dtype=object)
            public_discrete.append(col)
            fit_discrete.append(col)
            continue

        all_int = all(_INT_LITERAL_RE.fullmatch(tok) is not None for tok in observed)
        if all_int:
            observed_ints = [int(tok) for tok in observed]
            if not all(_INT64_MIN <= v <= _INT64_MAX for v in observed_ints):
                all_int = False

        if all_int:
            int_cols.add(col)
            observed_ints = [int(tok) for tok in observed]
            fill_int = int(round(statistics.median(observed_ints)))
            numeric_vals: list[int] = []
            for val, is_miss in zip(raw_col, missing_flags):
                numeric_vals.append(fill_int if is_miss else int(val.strip()))
            series_map[col] = pd.Series(numeric_vals, dtype="int64")
        else:
            observed_floats = [float(v) for v in parsed_floats if v is not None]
            fill_float = float(statistics.median(observed_floats))
            float_vals: list[float] = []
            for val, is_miss in zip(raw_col, missing_flags):
                if is_miss:
                    float_vals.append(fill_float)
                else:
                    parsed = _try_parse_finite_float(val)
                    assert parsed is not None
                    float_vals.append(parsed)
            series_map[col] = pd.Series(float_vals, dtype="float64")

        if any(missing_flags):
            ind_col = _unique_indicator_name(col, used_names)
            indicator_for_col[col] = ind_col
            series_map[ind_col] = pd.Series(
                ["1" if is_miss else "0" for is_miss in missing_flags],
                dtype=object,
            )
            fit_discrete.append(ind_col)

    return pd.DataFrame(series_map), public_discrete, fit_discrete, indicator_for_col, int_cols


def _decode_sampled_rows(
    synthetic_df: pd.DataFrame,
    columns: list[str],
    public_discrete_set: set[str],
    indicator_for_col: dict[str, str],
    int_cols: set[str] | None = None,
) -> list[dict[str, str]]:
    """Convert sampled DataFrame rows back to string dicts, restoring 'NA' and integer formatting."""
    records: list[dict[str, str]] = []
    n_rows = len(synthetic_df)
    int_set = int_cols or set()
    for row_idx in range(n_rows):
        row_out: dict[str, str] = {}
        for col in columns:
            ind_col = indicator_for_col.get(col)
            if ind_col is not None and str(synthetic_df.at[row_idx, ind_col]).strip() == "1":
                row_out[col] = "NA"
                continue

            val = synthetic_df.at[row_idx, col]
            if val is None or pd.isna(val):
                row_out[col] = "NA"
            elif col in public_discrete_set:
                text = str(val)
                row_out[col] = "NA" if is_missing_token(text) else text
            elif isinstance(val, (bool, np.bool_)):
                row_out[col] = "true" if bool(val) else "false"
            elif isinstance(val, (int, np.integer)):
                row_out[col] = str(int(val))
            elif isinstance(val, (float, np.floating)):
                fval = float(val)
                if not math.isfinite(fval):
                    row_out[col] = "NA"
                elif col in int_set:
                    row_out[col] = str(int(round(fval)))
                else:
                    row_out[col] = str(fval)
            else:
                row_out[col] = str(val)
        records.append(row_out)
    return records


def load_tabular(path: Path) -> pd.DataFrame:
    """Load a CSV or Parquet tabular dataset without study-specific assumptions."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format '{path.suffix}'; expected .csv or .parquet")


def resolve_discrete_columns(df: pd.DataFrame, configured: list[str] | None) -> list[str]:
    """Use configured discrete columns or auto-detect non-numeric columns."""
    if configured is not None:
        missing = [c for c in configured if c not in df.columns]
        if missing:
            raise ValueError(f"Configured discrete_columns not found in dataset: {missing}")
        return list(configured)
    discrete: list[str] = []
    for col in df.columns:
        dtype = df[col].dtype
        if (
            pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            discrete.append(str(col))
    return discrete


def _gpu_kwarg(cls: Any, use_cuda: bool) -> dict[str, bool]:
    """Pass enable_gpu when supported by ctgan>=0.13, falling back to deprecated cuda."""
    params = inspect.signature(cls.__init__).parameters
    if "enable_gpu" in params:
        return {"enable_gpu": use_cuda}
    return {"cuda": use_cuda}


def _categorical_jsd_py(real_vals: list[str], synth_vals: list[str]) -> float:
    """Base-2 Jensen-Shannon divergence in [0, 1] between two discrete token lists."""
    if not real_vals or not synth_vals:
        return 0.0
    keys = set(real_vals) | set(synth_vals)
    nr, ns = float(len(real_vals)), float(len(synth_vals))
    rc: dict[str, int] = {}
    sc: dict[str, int] = {}
    for v in real_vals:
        rc[v] = rc.get(v, 0) + 1
    for v in synth_vals:
        sc[v] = sc.get(v, 0) + 1
    jsd = 0.0
    for k in keys:
        p = rc.get(k, 0) / nr
        q = sc.get(k, 0) / ns
        m = 0.5 * (p + q)
        if p > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            jsd += 0.5 * q * math.log2(q / m)
    return float(max(0.0, min(1.0, jsd)))


def _classify_raw_columns(
    columns: list[str],
    matrix: list[list[str]],
    configured_discrete: list[str] | None,
) -> tuple[list[str], set[str], dict[str, list[bool]], dict[str, np.ndarray], dict[str, str]]:
    """Inspect raw string matrix strictly without median pre-imputation."""
    if configured_discrete is not None:
        unknown = [c for c in configured_discrete if c not in columns]
        if unknown:
            raise ValueError(f"Configured discrete_columns not found in dataset: {unknown}")
        configured_set: set[str] | None = set(configured_discrete)
    else:
        configured_set = None

    used_names = set(columns)
    public_discrete: list[str] = []
    int_cols: set[str] = set()
    missing_masks: dict[str, list[bool]] = {}
    obs_numeric: dict[str, np.ndarray] = {}
    indicator_for_col: dict[str, str] = {}

    for col_idx, col in enumerate(columns):
        raw_col = [row[col_idx] for row in matrix]
        mflags = [is_missing_token(val) for val in raw_col]
        missing_masks[col] = mflags
        observed = [val.strip() for val, is_miss in zip(raw_col, mflags) if not is_miss]

        if not observed or (configured_set is not None and col in configured_set):
            public_discrete.append(col)
            continue

        parsed = [_try_parse_finite_float(tok) for tok in observed]
        if not all(v is not None for v in parsed):
            if configured_set is not None:
                raise ValueError(f"Non-discrete column '{col}' contains non-numeric observed values")
            public_discrete.append(col)
            continue

        obs_arr = np.full(len(raw_col), np.nan, dtype=float)
        for r_idx, (val, is_miss) in enumerate(zip(raw_col, mflags)):
            if not is_miss:
                fv = _try_parse_finite_float(val)
                assert fv is not None
                obs_arr[r_idx] = fv
        obs_numeric[col] = obs_arr
        if all(_INT_LITERAL_RE.fullmatch(tok) is not None for tok in observed):
            obs_ints = [int(tok) for tok in observed]
            if all(_INT64_MIN <= v <= _INT64_MAX for v in obs_ints):
                int_cols.add(col)
        if any(mflags):
            indicator_for_col[col] = _unique_indicator_name(col, used_names)

    return public_discrete, int_cols, missing_masks, obs_numeric, indicator_for_col


def _inner_validation_score_raw(
    columns: list[str],
    inner_tr_matrix: list[list[str]],
    inner_va_matrix: list[list[str]],
    decoded_val_synth: list[dict[str, str]],
    public_discrete: list[str],
) -> float:
    """Lower-is-better validation score on raw (un-imputed) inner_va rows.

    Combines standardized 1D Wasserstein-1 on observed numeric values (scaled by inner_tr SD)
    with base-2 categorical JSD across discrete columns AND missingness indicators of numeric
    columns (preventing all-NA collapse from going unpenalized).
    """
    disc_set = set(public_discrete)
    w_scores: list[float] = []
    jsd_scores: list[float] = []
    for col_idx, col in enumerate(columns):
        va_raw = [row[col_idx] for row in inner_va_matrix]
        sy_raw = [row[col] for row in decoded_val_synth]
        if col in disc_set:
            va_toks = ["NA" if is_missing_token(x) else str(x).strip() for x in va_raw]
            sy_toks = ["NA" if is_missing_token(x) else str(x).strip() for x in sy_raw]
            jsd_scores.append(_categorical_jsd_py(va_toks, sy_toks))
        else:
            tr_obs = [
                v for r in inner_tr_matrix if not is_missing_token(r[col_idx])
                and (v := _try_parse_finite_float(r[col_idx])) is not None
            ]
            va_obs = [
                v for x in va_raw if not is_missing_token(x)
                and (v := _try_parse_finite_float(x)) is not None
            ]
            sy_obs = [
                v for x in sy_raw if not is_missing_token(x)
                and (v := _try_parse_finite_float(x)) is not None
            ]
            # Always evaluate missingness shift via indicator JSD when any NA exists in tr/va/synth.
            va_miss = ["1" if is_missing_token(x) else "0" for x in va_raw]
            sy_miss = ["1" if is_missing_token(x) else "0" for x in sy_raw]
            if "1" in va_miss or "1" in sy_miss or len(tr_obs) < len(inner_tr_matrix):
                jsd_scores.append(_categorical_jsd_py(va_miss, sy_miss))
            if va_obs and sy_obs:
                sd = float(np.std(tr_obs, ddof=1)) if len(tr_obs) >= 2 else 1.0
                raw_w = float(scipy_stats.wasserstein_distance(va_obs, sy_obs))
                w_scores.append(raw_w / sd if sd > 1e-12 else (0.0 if raw_w <= 1e-12 else raw_w))
            elif va_obs and not sy_obs:
                # Penalize complete collapse to NA on an observed numeric validation column.
                w_scores.append(5.0)
    parts: list[float] = []
    if w_scores:
        parts.append(float(np.mean(w_scores)))
    if jsd_scores:
        parts.append(float(np.mean(jsd_scores)))
    return float(sum(parts))


def _fit_and_sample_gaussian_copula(
    columns: list[str],
    matrix: list[list[str]],
    configured_discrete: list[str] | None,
    n_samples: int,
    fit_seed: int,
    sample_seeds: list[int],
) -> tuple[dict[int, list[dict[str, str]]], dict[str, Any], list[str]]:
    """Pairwise-complete rank-normal Gaussian copula strictly on observed numeric marginals.

    Zero median pre-imputation: missing numeric entries remain NaN in the latent Gaussian matrix
    during rank transformation and pairwise correlation estimation, and are restored via explicit
    binary missingness indicator dimensions.
    """
    public_discrete, int_cols, missing_masks, obs_numeric, indicator_for_col = _classify_raw_columns(
        columns, matrix, configured_discrete
    )
    disc_set = set(public_discrete)
    n_rows = len(matrix)
    rng_fit = np.random.default_rng(fit_seed)

    # Build ordered latent columns: for numeric columns with missingness, include indicator too.
    latent_specs: list[dict[str, Any]] = []
    col_idx_map = {c: i for i, c in enumerate(columns)}
    for col in columns:
        if col in disc_set:
            s = [
                "NA" if is_missing_token(matrix[r][col_idx_map[col]]) else matrix[r][col_idx_map[col]].strip()
                for r in range(n_rows)
            ]
            uniq = list(dict.fromkeys(s))
            counts = np.array([s.count(c) for c in uniq], dtype=float)
            probs = counts / float(n_rows)
            cdf_hi = np.cumsum(probs)
            cdf_lo = np.concatenate(([0.0], cdf_hi[:-1]))
            c_map = {c: idx for idx, c in enumerate(uniq)}
            u = np.array(
                [rng_fit.uniform(cdf_lo[c_map[val]], cdf_hi[c_map[val]]) for val in s],
                dtype=float,
            )
            z = scipy_stats.norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))
            latent_specs.append({"kind": "discrete", "col": col, "z": z, "cats": uniq, "cdf_hi": cdf_hi})
        else:
            ind_col = indicator_for_col.get(col)
            if ind_col is not None:
                m_toks = ["1" if m else "0" for m in missing_masks[col]]
                uniq = list(dict.fromkeys(m_toks))
                counts = np.array([m_toks.count(c) for c in uniq], dtype=float)
                probs = counts / float(n_rows)
                cdf_hi = np.cumsum(probs)
                cdf_lo = np.concatenate(([0.0], cdf_hi[:-1]))
                c_map = {c: idx for idx, c in enumerate(uniq)}
                u = np.array(
                    [rng_fit.uniform(cdf_lo[c_map[val]], cdf_hi[c_map[val]]) for val in m_toks],
                    dtype=float,
                )
                z_ind = scipy_stats.norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))
                latent_specs.append({"kind": "indicator", "col": ind_col, "z": z_ind, "cats": uniq, "cdf_hi": cdf_hi})
            arr = obs_numeric[col]
            obs_mask = np.isfinite(arr)
            obs_vals = arr[obs_mask]
            ranks = scipy_stats.rankdata(obs_vals, method="average")
            u_obs = np.clip((ranks - 0.5) / float(len(obs_vals)), 1e-6, 1.0 - 1e-6)
            z_num = np.full(n_rows, np.nan, dtype=float)
            z_num[obs_mask] = scipy_stats.norm.ppf(u_obs)
            latent_specs.append({"kind": "numeric", "col": col, "z": z_num, "sorted_obs": np.sort(obs_vals)})

    n_dims = len(latent_specs)
    z_mat = np.column_stack([sp["z"] for sp in latent_specs])
    if n_dims == 1:
        chol = np.array([[1.0]])
    else:
        corr = np.eye(n_dims, dtype=float)
        for a in range(n_dims):
            za = z_mat[:, a]
            for b in range(a + 1, n_dims):
                zb = z_mat[:, b]
                ok = np.isfinite(za) & np.isfinite(zb)
                if int(np.sum(ok)) >= 3:
                    va, vb = za[ok], zb[ok]
                    if np.std(va) > 1e-12 and np.std(vb) > 1e-12:
                        r = float(np.corrcoef(va, vb)[0, 1])
                        if math.isfinite(r):
                            corr[a, b] = r
                            corr[b, a] = r
        # Shrinkage + eigenvalue floor guarantees strict positive definiteness on small N.
        corr = 0.95 * corr + 0.05 * np.eye(n_dims)
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.clip(eigvals, 1e-6, None)
        corr_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d_inv = np.diag(1.0 / np.sqrt(np.diag(corr_psd)))
        corr_psd = d_inv @ corr_psd @ d_inv
        chol = np.linalg.cholesky(corr_psd)

    draws: dict[int, list[dict[str, str]]] = {}
    for s_seed in sample_seeds:
        rng = np.random.default_rng(s_seed)
        g = rng.standard_normal((n_samples, n_dims)) @ chol.T
        u_gen = np.clip(scipy_stats.norm.cdf(g), 1e-6, 1.0 - 1e-6)
        raw_out: dict[str, list[Any]] = {}
        for j, sp in enumerate(latent_specs):
            if sp["kind"] in ("discrete", "indicator"):
                idxs = np.searchsorted(sp["cdf_hi"], u_gen[:, j], side="right")
                idxs = np.clip(idxs, 0, len(sp["cats"]) - 1)
                raw_out[sp["col"]] = [sp["cats"][int(k)] for k in idxs]
            else:
                raw_out[sp["col"]] = np.quantile(sp["sorted_obs"], u_gen[:, j]).tolist()
        records: list[dict[str, str]] = []
        for r_idx in range(n_samples):
            row_d: dict[str, str] = {}
            for col in columns:
                ind_col = indicator_for_col.get(col)
                if ind_col is not None and raw_out[ind_col][r_idx] == "1":
                    row_d[col] = "NA"
                elif col in disc_set:
                    tok = str(raw_out[col][r_idx])
                    row_d[col] = "NA" if is_missing_token(tok) else tok
                else:
                    fv = float(raw_out[col][r_idx])
                    if not math.isfinite(fv):
                        row_d[col] = "NA"
                    elif col in int_cols:
                        row_d[col] = str(int(round(fv)))
                    else:
                        row_d[col] = f"{fv:.6f}"
            records.append(row_d)
        draws[s_seed] = records

    params = {
        "model_type": "gaussian-copula",
        "epochs": 1,
        "shrinkage": 0.95,
        "correlation_estimator": "pairwise_complete_observed_only",
        "median_preimputation": False,
        "n_columns": len(columns),
        "n_latent_dims": n_dims,
        "cuda": False,
    }
    return draws, params, public_discrete


def _fit_and_sample_cart_synthpop(
    columns: list[str],
    matrix: list[list[str]],
    configured_discrete: list[str] | None,
    n_samples: int,
    fit_seed: int,
    sample_seeds: list[int],
    variable_order: list[str] | None = None,
    min_samples_leaf: int = 5,
    max_depth: int = 5,
) -> tuple[dict[int, list[dict[str, str]]], dict[str, Any], list[str]]:
    """Sequential CART conditional synthesizer (Nowok et al. synthpop order).

    For every numeric column with missingness, its binary missingness indicator is synthesized
    FIRST, and the numeric DecisionTreeRegressor is fit STRICTLY on observed (non-missing) rows
    so imputed medians never enter regression targets or leaf sampling pools.
    """
    public_discrete, int_cols, missing_masks, obs_numeric, indicator_for_col = _classify_raw_columns(
        columns, matrix, configured_discrete
    )
    disc_set = set(public_discrete)
    if variable_order is not None:
        if len(variable_order) != len(columns) or set(variable_order) != set(columns):
            raise ValueError("variable_order must be an exact permutation of columns")
        ordered_cols = list(variable_order)
    else:
        ordered_cols = list(columns)

    n_rows = len(matrix)
    leaf_size = max(1, min(min_samples_leaf, n_rows))
    col_idx_map = {c: i for i, c in enumerate(columns)}

    # Expand ordered_cols so missingness indicators strictly precede their numeric column.
    synth_steps: list[dict[str, Any]] = []
    for col in ordered_cols:
        if col in disc_set:
            vals = [
                "NA" if is_missing_token(matrix[r][col_idx_map[col]]) else matrix[r][col_idx_map[col]].strip()
                for r in range(n_rows)
            ]
            synth_steps.append({"kind": "discrete", "col": col, "vals": vals})
        else:
            ind_col = indicator_for_col.get(col)
            if ind_col is not None:
                m_vals = ["1" if m else "0" for m in missing_masks[col]]
                synth_steps.append({"kind": "indicator", "col": ind_col, "vals": m_vals})
            arr = obs_numeric[col]
            obs_vals = arr[np.isfinite(arr)]
            obs_med = float(np.median(obs_vals)) if len(obs_vals) > 0 else 0.0
            synth_steps.append({
                "kind": "numeric",
                "col": col,
                "arr": arr,
                "obs_mask": np.isfinite(arr),
                "obs_median": obs_med,
                "ind_col": ind_col,
            })

    cat_maps: dict[str, dict[str, int]] = {}
    x_train_cols: list[np.ndarray] = []
    models: list[dict[str, Any]] = []

    for j, step in enumerate(synth_steps):
        col = step["col"]
        if step["kind"] in ("discrete", "indicator"):
            s = step["vals"]
            uniq = sorted(set(s))
            cmap = {v: idx for idx, v in enumerate(uniq)}
            cat_maps[col] = cmap
            y_enc = np.array([cmap[v] for v in s], dtype=float)
            y_raw = np.array(s, dtype=object)
            if j == 0 or len(uniq) <= 1:
                models.append({"kind": "marginal_cat", "col": col, "y_raw": y_raw})
            else:
                x_mat = np.column_stack(x_train_cols)
                tree = DecisionTreeClassifier(
                    min_samples_leaf=leaf_size,
                    max_depth=max_depth,
                    random_state=fit_seed + j,
                )
                tree.fit(x_mat, y_enc.astype(int))
                leaf_ids = tree.apply(x_mat)
                leaf_pools = {int(lid): y_raw[leaf_ids == lid] for lid in np.unique(leaf_ids)}
                models.append({
                    "kind": "tree_cat",
                    "col": col,
                    "tree": tree,
                    "leaf_pools": leaf_pools,
                    "fallback": y_raw,
                })
            x_train_cols.append(y_enc)
        else:
            arr = step["arr"]
            obs_mask = step["obs_mask"]
            obs_vals = arr[obs_mask]
            # For downstream predictors only, pair median placeholder with the already-present indicator.
            x_pred = np.where(obs_mask, arr, step["obs_median"])
            if j == 0 or len(obs_vals) < max(2, leaf_size) or len(set(obs_vals.tolist())) <= 1:
                models.append({
                    "kind": "marginal_num",
                    "col": col,
                    "obs_vals": obs_vals,
                    "obs_median": step["obs_median"],
                    "ind_col": step["ind_col"],
                })
            else:
                x_mat_obs = np.column_stack([xc[obs_mask] for xc in x_train_cols])
                eff_leaf = max(1, min(leaf_size, len(obs_vals)))
                tree_r = DecisionTreeRegressor(
                    min_samples_leaf=eff_leaf,
                    max_depth=max_depth,
                    random_state=fit_seed + j,
                )
                tree_r.fit(x_mat_obs, obs_vals)
                leaf_ids = tree_r.apply(x_mat_obs)
                leaf_pools = {int(lid): obs_vals[leaf_ids == lid] for lid in np.unique(leaf_ids)}
                models.append({
                    "kind": "tree_num",
                    "col": col,
                    "tree": tree_r,
                    "leaf_pools": leaf_pools,
                    "fallback": obs_vals,
                    "obs_median": step["obs_median"],
                    "ind_col": step["ind_col"],
                })
            x_train_cols.append(x_pred)

    draws: dict[int, list[dict[str, str]]] = {}
    for s_seed in sample_seeds:
        rng = np.random.default_rng(s_seed)
        synth_vals: dict[str, list[Any]] = {}
        x_synth_cols: list[np.ndarray] = []
        for spec in models:
            col = spec["col"]
            kind = spec["kind"]
            if kind == "marginal_cat":
                idxs = rng.integers(0, len(spec["y_raw"]), size=n_samples)
                drawn = spec["y_raw"][idxs].tolist()
                synth_vals[col] = drawn
                cmap = cat_maps[col]
                x_synth_cols.append(np.array([cmap[v] for v in drawn], dtype=float))
            elif kind == "tree_cat":
                x_s = np.column_stack(x_synth_cols)
                pred_leaves = spec["tree"].apply(x_s)
                drawn = [
                    spec["leaf_pools"].get(int(lid), spec["fallback"])[
                        int(rng.integers(0, len(spec["leaf_pools"].get(int(lid), spec["fallback"]))))
                    ]
                    for lid in pred_leaves
                ]
                synth_vals[col] = drawn
                cmap = cat_maps[col]
                x_synth_cols.append(np.array([cmap[v] for v in drawn], dtype=float))
            elif kind == "marginal_num":
                obs_v = spec["obs_vals"]
                drawn_arr = obs_v[rng.integers(0, len(obs_v), size=n_samples)]
                ind_col = spec["ind_col"]
                miss_flags = [tok == "1" for tok in synth_vals[ind_col]] if ind_col else [False] * n_samples
                synth_vals[col] = [None if mf else float(v) for mf, v in zip(miss_flags, drawn_arr)]
                x_synth_cols.append(
                    np.array([spec["obs_median"] if mf else float(v) for mf, v in zip(miss_flags, drawn_arr)], dtype=float)
                )
            else:
                x_s = np.column_stack(x_synth_cols)
                pred_leaves = spec["tree"].apply(x_s)
                drawn_num = [
                    float(
                        spec["leaf_pools"].get(int(lid), spec["fallback"])[
                            int(rng.integers(0, len(spec["leaf_pools"].get(int(lid), spec["fallback"]))))
                        ]
                    )
                    for lid in pred_leaves
                ]
                ind_col = spec["ind_col"]
                miss_flags = [tok == "1" for tok in synth_vals[ind_col]] if ind_col else [False] * n_samples
                synth_vals[col] = [None if mf else v for mf, v in zip(miss_flags, drawn_num)]
                x_synth_cols.append(
                    np.array([spec["obs_median"] if mf else v for mf, v in zip(miss_flags, drawn_num)], dtype=float)
                )

        records: list[dict[str, str]] = []
        for r_idx in range(n_samples):
            row_d: dict[str, str] = {}
            for col in columns:
                val = synth_vals[col][r_idx]
                if val is None:
                    row_d[col] = "NA"
                elif col in disc_set:
                    tok = str(val)
                    row_d[col] = "NA" if is_missing_token(tok) else tok
                elif col in int_cols:
                    row_d[col] = str(int(round(float(val))))
                else:
                    fv = float(val)
                    row_d[col] = f"{fv:.6f}" if math.isfinite(fv) else "NA"
            records.append(row_d)
        draws[s_seed] = records

    params = {
        "model_type": "cart-synthpop",
        "epochs": 1,
        "min_samples_leaf": leaf_size,
        "max_depth": max_depth,
        "indicator_before_numeric": True,
        "numeric_fit_observed_only": True,
        "clinical_variable_order_used": variable_order is not None,
        "cuda": False,
    }
    return draws, params, public_discrete


def _fit_and_sample_tuned_neural(
    model_type: str,
    columns: list[str],
    matrix: list[list[str]],
    configured_discrete: list[str] | None,
    cfg: dict[str, Any],
    fit_seed: int,
    sample_seeds: list[int],
    n_samples: int,
    row_groups: list[str] | None = None,
) -> tuple[dict[int, list[dict[str, str]]], dict[str, Any], list[str]]:
    """Small-N hyperparameter selection strictly inside training rows with patient-grouped
    80/20 inner split and fold-specific preprocessing (zero inner-split leakage)."""
    base_type = "ctgan" if model_type == "ctgan-tuned" else "tvae"
    epochs = int(cfg.get("epochs", 300))
    inner_epochs = int(cfg.get("inner_epochs", min(epochs, 100)))
    if inner_epochs <= 0:
        inner_epochs = 1
    rng = np.random.default_rng(fit_seed)
    n_rows = len(matrix)

    inner_group_overlap = 0
    if row_groups is not None and len(row_groups) == n_rows and len(set(row_groups)) >= 2:
        unique_groups = sorted(set(row_groups))
        rng.shuffle(unique_groups)
        n_tr_g = max(1, min(len(unique_groups) - 1, int(round(0.8 * len(unique_groups)))))
        tr_gset = set(unique_groups[:n_tr_g])
        va_gset = set(unique_groups[n_tr_g:])
        inner_group_overlap = len(tr_gset & va_gset)
        inner_tr_idx = [i for i, g in enumerate(row_groups) if g in tr_gset]
        inner_va_idx = [i for i, g in enumerate(row_groups) if g in va_gset]
        tuning_protocol = "patient_grouped_80_20_inner_split"
    else:
        perm = rng.permutation(n_rows).tolist()
        n_inner_tr = max(2, min(n_rows - 1, int(round(0.8 * n_rows))))
        inner_tr_idx = perm[:n_inner_tr]
        inner_va_idx = perm[n_inner_tr:] if n_rows >= 3 else perm[:n_inner_tr]
        tuning_protocol = "row_80_20_inner_split"

    inner_tr_matrix = [matrix[i] for i in inner_tr_idx]
    inner_va_matrix = [matrix[i] for i in inner_va_idx]
    # Fit preprocessing strictly inside inner_tr (never touching inner_va!).
    tr_fit_df, tr_pub_disc, tr_fit_disc, tr_ind_map, tr_int_cols = _prepare_stdio_dataframe(
        columns, inner_tr_matrix, configured_discrete
    )
    tr_pub_disc_set = set(tr_pub_disc)

    if base_type == "ctgan":
        raw_grid = [
            {"batch_size": 20, "pac": 2, "generator_dim": [64, 64], "discriminator_dim": [64, 64], "embedding_dim": 64},
            {"batch_size": 20, "pac": 5, "generator_dim": [64, 64], "discriminator_dim": [64, 64], "embedding_dim": 64},
            {"batch_size": 30, "pac": 5, "generator_dim": [128, 128], "discriminator_dim": [128, 128], "embedding_dim": 64},
            {"batch_size": 40, "pac": 5, "generator_dim": [128, 128], "discriminator_dim": [128, 128], "embedding_dim": 64},
        ]
    else:
        raw_grid = [
            {"batch_size": 16, "compress_dims": [64, 64], "decompress_dims": [64, 64], "embedding_dim": 32, "loss_factor": 1},
            {"batch_size": 16, "compress_dims": [64, 64], "decompress_dims": [64, 64], "embedding_dim": 64, "loss_factor": 2},
            {"batch_size": 32, "compress_dims": [64, 64], "decompress_dims": [64, 64], "embedding_dim": 64, "loss_factor": 2},
            {"batch_size": 32, "compress_dims": [128, 128], "decompress_dims": [128, 128], "embedding_dim": 64, "loss_factor": 2},
        ]

    trials: list[dict[str, Any]] = []
    best_score = float("inf")
    best_cand: dict[str, Any] = raw_grid[0]

    for idx, cand in enumerate(raw_grid):
        trial_cfg = dict(cand)
        trial_cfg["model_type"] = base_type
        trial_cfg["epochs"] = inner_epochs
        trial_cfg["cuda"] = False
        if base_type == "ctgan":
            pac = int(trial_cfg["pac"])
            step = math.lcm(pac, 2)
            max_b = max(step, (len(tr_fit_df) // step) * step)
            trial_cfg["batch_size"] = max(step, (min(int(trial_cfg["batch_size"]), max_b) // step) * step)
        else:
            trial_cfg["batch_size"] = max(2, min(int(trial_cfg["batch_size"]), len(tr_fit_df)))

        set_deterministic_seeds(fit_seed + idx * 17)
        model, eff = build_model(base_type, trial_cfg, fit_seed + idx * 17)
        model.fit(tr_fit_df, discrete_columns=tr_fit_disc)
        set_deterministic_seeds(fit_seed + idx * 17)
        _set_model_random_state(model, fit_seed + idx * 17)
        val_synth_df = model.sample(max(len(inner_va_matrix), 20))
        decoded_val = _decode_sampled_rows(val_synth_df, columns, tr_pub_disc_set, tr_ind_map, tr_int_cols)
        score = _inner_validation_score_raw(columns, inner_tr_matrix, inner_va_matrix, decoded_val, tr_pub_disc)
        trials.append({"trial": idx, "score": score, "params": eff})
        if score < best_score:
            best_score = score
            best_cand = dict(cand)

    # Final refit on complete outer training fold using fold-specific preprocessing.
    full_fit_df, full_pub_disc, full_fit_disc, full_ind_map, full_int_cols = _prepare_stdio_dataframe(
        columns, matrix, configured_discrete
    )
    full_pub_disc_set = set(full_pub_disc)
    final_cfg = dict(best_cand)
    final_cfg["model_type"] = base_type
    final_cfg["epochs"] = epochs
    final_cfg["cuda"] = bool(cfg.get("cuda", False))
    if base_type == "ctgan":
        pac = int(final_cfg["pac"])
        step = math.lcm(pac, 2)
        max_b = max(step, (n_rows // step) * step)
        final_cfg["batch_size"] = max(step, (min(int(final_cfg["batch_size"]), max_b) // step) * step)
    else:
        final_cfg["batch_size"] = max(2, min(int(final_cfg["batch_size"]), n_rows))

    set_deterministic_seeds(fit_seed)
    final_model, effective_params = build_model(base_type, final_cfg, fit_seed)
    final_model.fit(full_fit_df, discrete_columns=full_fit_disc)
    draws: dict[int, list[dict[str, str]]] = {}
    for s_seed in sample_seeds:
        set_deterministic_seeds(s_seed)
        _set_model_random_state(final_model, s_seed)
        sampled_df = final_model.sample(n_samples)
        draws[s_seed] = _decode_sampled_rows(
            sampled_df, columns, full_pub_disc_set, full_ind_map, full_int_cols
        )

    effective_params["model_type"] = model_type
    effective_params["tuning_protocol"] = tuning_protocol
    effective_params["inner_objective"] = "mean_std_w1_plus_cat_and_missing_jsd"
    effective_params["inner_epochs"] = inner_epochs
    effective_params["n_configs_evaluated"] = len(raw_grid)
    effective_params["inner_train_rows"] = len(inner_tr_matrix)
    effective_params["inner_val_rows"] = len(inner_va_matrix)
    effective_params["inner_group_overlap"] = inner_group_overlap
    effective_params["inner_best_score"] = best_score
    effective_params["inner_tuning_trials"] = trials
    return draws, effective_params, full_pub_disc


def build_model(model_type: str, cfg: dict[str, Any], seed: int) -> tuple[CTGAN | TVAE, dict[str, Any]]:
    """Instantiate CTGAN or TVAE with explicit hyperparameters and deterministic seed."""
    epochs = int(cfg.get("epochs", 300))
    batch_size = int(cfg.get("batch_size", 500))
    embedding_dim = int(cfg.get("embedding_dim", 128))
    cuda_requested = bool(cfg.get("cuda", False))
    use_cuda = cuda_requested and torch.cuda.is_available()

    if epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    if model_type == "ctgan":
        generator_dim = tuple(int(x) for x in cfg.get("generator_dim", [256, 256]))
        discriminator_dim = tuple(int(x) for x in cfg.get("discriminator_dim", [256, 256]))
        generator_lr = float(cfg.get("generator_lr", 2e-4))
        discriminator_lr = float(cfg.get("discriminator_lr", 2e-4))
        discriminator_steps = int(cfg.get("discriminator_steps", 1))
        pac = int(cfg.get("pac", 10))
        if pac <= 0 or batch_size % pac != 0:
            raise ValueError(
                f"CTGAN requires pac > 0 and batch_size ({batch_size}) divisible by pac ({pac})"
            )

        model = CTGAN(
            embedding_dim=embedding_dim,
            generator_dim=generator_dim,
            discriminator_dim=discriminator_dim,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            batch_size=batch_size,
            discriminator_steps=discriminator_steps,
            epochs=epochs,
            pac=pac,
            verbose=False,
            **_gpu_kwarg(CTGAN, use_cuda),
        )
        effective_params = {
            "model_type": "ctgan",
            "epochs": epochs,
            "batch_size": batch_size,
            "embedding_dim": embedding_dim,
            "generator_dim": list(generator_dim),
            "discriminator_dim": list(discriminator_dim),
            "generator_lr": generator_lr,
            "discriminator_lr": discriminator_lr,
            "discriminator_steps": discriminator_steps,
            "pac": pac,
            "cuda": use_cuda,
        }
    elif model_type == "tvae":
        compress_dims = tuple(int(x) for x in cfg.get("compress_dims", [128, 128]))
        decompress_dims = tuple(int(x) for x in cfg.get("decompress_dims", [128, 128]))
        l2scale = float(cfg.get("l2scale", 1e-5))
        loss_factor = int(cfg.get("loss_factor", 2))

        model = TVAE(
            embedding_dim=embedding_dim,
            compress_dims=compress_dims,
            decompress_dims=decompress_dims,
            l2scale=l2scale,
            batch_size=batch_size,
            epochs=epochs,
            loss_factor=loss_factor,
            verbose=False,
            **_gpu_kwarg(TVAE, use_cuda),
        )
        effective_params = {
            "model_type": "tvae",
            "epochs": epochs,
            "batch_size": batch_size,
            "embedding_dim": embedding_dim,
            "compress_dims": list(compress_dims),
            "decompress_dims": list(decompress_dims),
            "l2scale": l2scale,
            "loss_factor": loss_factor,
            "cuda": use_cuda,
        }
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'; expected 'ctgan' or 'tvae'")

    _set_model_random_state(model, seed)

    return model, effective_params


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Janus neural generator bridge (CTGAN / TVAE via ctgan)."
    )
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="Read JSON request from stdin and emit manifest + multi-seed draws as JSON to stdout without writing files",
    )
    parser.add_argument("--input", required=False, default=None, type=Path, help="Training dataset (.csv or .parquet)")
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON hyperparameter config")
    parser.add_argument("--output-samples", required=False, default=None, type=Path, help="Output CSV path for synthetic samples")
    parser.add_argument("--output-model", type=Path, default=None, help="Optional output path for saved model (.pkl)")
    parser.add_argument("--output-manifest", required=False, default=None, type=Path, help="Output JSON path for run manifest")
    parser.add_argument("--model-type", choices=["ctgan", "tvae"], default=None, help="Override model_type")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic seed")
    parser.add_argument("--n-samples", type=int, default=None, help="Override number of synthetic rows to sample")
    args = parser.parse_args(argv)
    if args.stdio:
        forbidden = [
            flag
            for flag, val in (
                ("--input", args.input),
                ("--output-samples", args.output_samples),
                ("--output-model", args.output_model),
                ("--output-manifest", args.output_manifest),
            )
            if val is not None
        ]
        if forbidden:
            parser.error(f"cannot combine --stdio with file arguments: {', '.join(forbidden)}")
    else:
        missing = [
            flag
            for flag, val in (
                ("--input", args.input),
                ("--output-samples", args.output_samples),
                ("--output-manifest", args.output_manifest),
            )
            if val is None
        ]
        if missing:
            parser.error(
                f"the following arguments are required unless --stdio is set: {', '.join(missing)}"
            )
    return args


def _apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    if args.model_type is not None:
        cfg["model_type"] = args.model_type
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.n_samples is not None:
        cfg["n_samples"] = args.n_samples


def _build_manifest_payload(
    *,
    model_type: str,
    effective_params: dict[str, Any],
    seed: int,
    n_samples: int,
    dataset_fingerprint: str,
    training_rows: int,
    training_columns: list[str],
    discrete_columns: list[str],
    samples_fingerprint: str,
    artifacts: list[str],
) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "model_type": model_type,
        "hyperparameters": effective_params,
        "epochs": effective_params["epochs"],
        "seed": seed,
        "n_samples": n_samples,
        "training_dataset_fingerprint": dataset_fingerprint,
        "training_rows": training_rows,
        "training_columns": training_columns,
        "discrete_columns": discrete_columns,
        "samples_fingerprint": samples_fingerprint,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "ctgan_version": getattr(ctgan, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "artifacts": artifacts,
    }


def _run_stdio_mode(args: argparse.Namespace) -> int:
    payload = json.load(sys.stdin)
    if not isinstance(payload, dict):
        raise ValueError("stdin payload must be a JSON object")

    cfg: dict[str, Any] = {}
    if args.config is not None:
        with args.config.open("r", encoding="utf-8") as f:
            file_cfg = json.load(f)
        if not isinstance(file_cfg, dict):
            raise ValueError("--config file must contain a JSON object")
        cfg.update(file_cfg)

    raw_cfg = payload.get("config")
    if raw_cfg is not None:
        if not isinstance(raw_cfg, dict):
            raise ValueError("'config' in stdin payload must be a JSON object")
        cfg.update(raw_cfg)

    _apply_cli_overrides(cfg, args)

    columns, matrix = _parse_stdio_table(payload.get("columns"), payload.get("rows"))

    raw_fit_seed = payload.get("fit_seed")
    if raw_fit_seed is None:
        raw_fit_seed = cfg.get("fit_seed")
    if raw_fit_seed is None:
        raw_fit_seed = cfg.get("seed")
    if raw_fit_seed is None:
        raw_fit_seed = 42
    fit_seed = _validate_seed(raw_fit_seed, "fit_seed")

    raw_sample_seeds = payload.get("sample_seeds")
    if raw_sample_seeds is None:
        raw_sample_seeds = cfg.get("sample_seeds")
    if raw_sample_seeds is None:
        raw_sample_seeds = [fit_seed]
    if not isinstance(raw_sample_seeds, list) or len(raw_sample_seeds) == 0:
        raise ValueError("sample_seeds must be a non-empty list of integers")
    sample_seeds = [_validate_seed(s, "sample_seeds[]") for s in raw_sample_seeds]

    raw_n_samples = payload.get("n_samples")
    if raw_n_samples is None:
        raw_n_samples = cfg.get("n_samples")
    if raw_n_samples is None:
        raw_n_samples = len(matrix)
    if isinstance(raw_n_samples, bool) or not isinstance(raw_n_samples, int) or raw_n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {raw_n_samples!r}")
    n_samples = int(raw_n_samples)

    model_type = str(cfg.get("model_type") or "ctgan").lower()
    configured_discrete = cfg.get("discrete_columns")
    row_groups = payload.get("row_groups")
    if row_groups is not None and (
        not isinstance(row_groups, list) or len(row_groups) != len(matrix)
    ):
        raise ValueError("row_groups must be a list aligned 1-to-1 with rows")
    variable_order = payload.get("variable_order")
    if variable_order is not None and (
        not isinstance(variable_order, list)
        or not all(isinstance(c, str) for c in variable_order)
    ):
        raise ValueError("variable_order must be a list of column names")
    dataset_fingerprint = sha256_canonical_json({"columns": columns, "rows": matrix})

    draws: dict[str, list[dict[str, str]]] = {}
    with contextlib.redirect_stdout(sys.stderr):
        set_deterministic_seeds(fit_seed)
        if model_type == "gaussian-copula":
            raw_draws, effective_params, public_discrete = _fit_and_sample_gaussian_copula(
                columns, matrix, configured_discrete, n_samples, fit_seed, sample_seeds
            )
            for s_seed in sample_seeds:
                draws[str(s_seed)] = raw_draws[s_seed]
        elif model_type == "cart-synthpop":
            raw_draws, effective_params, public_discrete = _fit_and_sample_cart_synthpop(
                columns,
                matrix,
                configured_discrete,
                n_samples,
                fit_seed,
                sample_seeds,
                variable_order=variable_order,
            )
            for s_seed in sample_seeds:
                draws[str(s_seed)] = raw_draws[s_seed]
        elif model_type in ("ctgan-tuned", "tvae-tuned"):
            raw_draws, effective_params, public_discrete = _fit_and_sample_tuned_neural(
                model_type,
                columns,
                matrix,
                configured_discrete,
                cfg,
                fit_seed,
                sample_seeds,
                n_samples,
                row_groups=row_groups,
            )
            for s_seed in sample_seeds:
                draws[str(s_seed)] = raw_draws[s_seed]
        else:
            fit_df, public_discrete, fit_discrete, indicator_for_col, int_cols = _prepare_stdio_dataframe(
                columns, matrix, configured_discrete
            )
            public_discrete_set = set(public_discrete)
            model, effective_params = build_model(model_type, cfg, fit_seed)
            model.fit(fit_df, discrete_columns=fit_discrete)
            for s_seed in sample_seeds:
                set_deterministic_seeds(s_seed)
                _set_model_random_state(model, s_seed)
                synthetic_df = model.sample(n_samples)
                draws[str(s_seed)] = _decode_sampled_rows(
                    synthetic_df,
                    columns,
                    public_discrete_set,
                    indicator_for_col,
                    int_cols,
                )
        effective_params["seed"] = fit_seed
        effective_params["fit_seed"] = fit_seed
        effective_params["sample_seeds"] = sample_seeds
        effective_params["n_samples"] = n_samples
        effective_params["discrete_columns"] = public_discrete

    samples_fingerprint = sha256_canonical_json(draws)
    manifest = _build_manifest_payload(
        model_type=model_type,
        effective_params=effective_params,
        seed=fit_seed,
        n_samples=n_samples,
        dataset_fingerprint=dataset_fingerprint,
        training_rows=len(matrix),
        training_columns=columns,
        discrete_columns=public_discrete,
        samples_fingerprint=samples_fingerprint,
        artifacts=[],
    )

    sys.stdout.write(json.dumps({"manifest": manifest, "draws": draws}))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stdio:
        return _run_stdio_mode(args)

    cfg: dict[str, Any] = {}
    if args.config is not None:
        with args.config.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

    _apply_cli_overrides(cfg, args)

    model_type = str(cfg.get("model_type", "ctgan")).lower()
    seed = int(cfg.get("seed", 42))

    set_deterministic_seeds(seed)

    df = load_tabular(args.input)
    if df.empty:
        raise ValueError("Training dataset is empty")

    n_samples = int(cfg.get("n_samples", len(df)))
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {n_samples}")

    discrete_columns = resolve_discrete_columns(df, cfg.get("discrete_columns"))
    dataset_fingerprint = sha256_file(args.input)

    model, effective_params = build_model(model_type, cfg, seed)
    effective_params["seed"] = seed
    effective_params["n_samples"] = n_samples
    effective_params["discrete_columns"] = discrete_columns

    model.fit(df, discrete_columns=discrete_columns)

    # Re-seed before sampling so sampling is deterministic given the trained model and seed.
    set_deterministic_seeds(seed)
    _set_model_random_state(model, seed)
    synthetic_df = model.sample(n_samples)

    args.output_samples.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(args.output_samples, index=False)
    samples_fingerprint = sha256_file(args.output_samples)

    artifacts = [args.output_samples.name, args.output_manifest.name]
    if args.output_model is not None:
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output_model))
        artifacts.append(args.output_model.name)

    manifest = _build_manifest_payload(
        model_type=model_type,
        effective_params=effective_params,
        seed=seed,
        n_samples=n_samples,
        dataset_fingerprint=dataset_fingerprint,
        training_rows=int(len(df)),
        training_columns=[str(c) for c in df.columns],
        discrete_columns=discrete_columns,
        samples_fingerprint=samples_fingerprint,
        artifacts=artifacts,
    )

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
