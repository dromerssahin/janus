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
import datetime
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import ctgan
from ctgan import CTGAN, TVAE


def set_deterministic_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for deterministic execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True avoids crashing on ops without deterministic kernels while
    # still enforcing deterministic algorithms wherever PyTorch supports them.
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path) -> str:
    """Compute a prefixed SHA-256 fingerprint of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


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
            cuda=use_cuda,
            verbose=False,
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
            cuda=use_cuda,
            verbose=False,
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

    if hasattr(model, "set_random_state"):
        model.set_random_state(seed)

    return model, effective_params


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Janus neural generator bridge (CTGAN / TVAE via ctgan)."
    )
    parser.add_argument("--input", required=True, type=Path, help="Training dataset (.csv or .parquet)")
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON hyperparameter config")
    parser.add_argument("--output-samples", required=True, type=Path, help="Output CSV path for synthetic samples")
    parser.add_argument("--output-model", type=Path, default=None, help="Optional output path for saved model (.pkl)")
    parser.add_argument("--output-manifest", required=True, type=Path, help="Output JSON path for run manifest")
    parser.add_argument("--model-type", choices=["ctgan", "tvae"], default=None, help="Override model_type")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic seed")
    parser.add_argument("--n-samples", type=int, default=None, help="Override number of synthetic rows to sample")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config is not None:
        with args.config.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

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
    if hasattr(model, "set_random_state"):
        model.set_random_state(seed)
    synthetic_df = model.sample(n_samples)

    args.output_samples.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(args.output_samples, index=False)
    samples_fingerprint = sha256_file(args.output_samples)

    artifacts = [args.output_samples.name, args.output_manifest.name]
    if args.output_model is not None:
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output_model))
        artifacts.append(args.output_model.name)

    manifest = {
        "schema_version": "1",
        "model_type": model_type,
        "hyperparameters": effective_params,
        "epochs": effective_params["epochs"],
        "seed": seed,
        "n_samples": n_samples,
        "training_dataset_fingerprint": dataset_fingerprint,
        "training_rows": int(len(df)),
        "training_columns": [str(c) for c in df.columns],
        "discrete_columns": discrete_columns,
        "samples_fingerprint": samples_fingerprint,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "ctgan_version": getattr(ctgan, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "artifacts": artifacts,
    }

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
