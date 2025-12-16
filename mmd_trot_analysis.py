#!/usr/bin/env python3
"""
MMD-based divergence analysis for trot samples saved every N epochs.

Supports the case where you only have 2 generated samples per epoch.

Inputs
- Real dataset:
    Either:
      (A) <real_root>/trot/*.npy   (if real_root is dataset root), or
      (B) <real_root>/*.npy        (if real_root already points to the trot folder)

- Generated samples:
    <gen_root>/*.npy
    Filenames must contain an epoch number and "trot", e.g.:
      epoch1000_trot_0.npy
      epoch_1000_trot_1.npy

Each .npy is expected to be a motion array shaped (T, D).

Outputs (in out_dir)
- mmd_trot_results.csv
- mmd_trot_results.json
- summary.json
- mmd_trot_vs_epoch.png
"""

from __future__ import annotations

import os
import re
import glob
import json
import math
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# Feature extraction
# ----------------------------
def featurize_sequence(x: np.ndarray) -> np.ndarray:
    """
    Convert a motion sequence (T, D) into a fixed-length feature vector.

    Default features:
      - per-channel mean over time
      - per-channel std over time
      - per-channel mean absolute velocity
      - per-channel std of velocity

    Output dimension = 4 * D
    """
    if x.ndim != 2:
        raise ValueError(f"Expected (T, D), got {x.shape}")
    x = x.astype(np.float64)

    mu = x.mean(axis=0)
    sd = x.std(axis=0)

    if x.shape[0] >= 2:
        v = np.diff(x, axis=0)
        v_mu = np.mean(np.abs(v), axis=0)
        v_sd = np.std(v, axis=0)
    else:
        v_mu = np.zeros_like(mu)
        v_sd = np.zeros_like(sd)

    feat = np.concatenate([mu, sd, v_mu, v_sd], axis=0)
    return feat.astype(np.float64)


def load_features(npy_paths: List[str], max_samples: Optional[int], seed: int) -> np.ndarray:
    if len(npy_paths) == 0:
        raise ValueError("No .npy files found for the provided paths.")
    rng = np.random.default_rng(seed)
    paths = np.array(npy_paths, dtype=object)

    if max_samples is not None and len(paths) > max_samples:
        idx = rng.choice(len(paths), size=max_samples, replace=False)
        paths = paths[idx]

    feats = []
    for p in paths:
        x = np.load(p)
        feats.append(featurize_sequence(x))
    return np.stack(feats, axis=0)


# ----------------------------
# RBF kernel + MMD (quadratic)
# ----------------------------
def _pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A2 = np.sum(A * A, axis=1, keepdims=True)
    B2 = np.sum(B * B, axis=1, keepdims=True).T
    return A2 + B2 - 2.0 * (A @ B.T)


def median_heuristic_sigma(X: np.ndarray, Y: np.ndarray, cap: int = 1000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    Z = np.vstack([X, Y])
    if Z.shape[0] > cap:
        idx = rng.choice(Z.shape[0], size=cap, replace=False)
        Z = Z[idx]

    D2 = _pairwise_sq_dists(Z, Z)
    iu = np.triu_indices(D2.shape[0], k=1)
    vals = D2[iu]
    vals = vals[np.isfinite(vals)]
    med = np.median(vals) if vals.size else 1.0

    # RBF kernel: exp(-||x-y||^2 / (2*sigma^2))
    sigma = math.sqrt(max(med, 1e-12) / 2.0)
    return max(sigma, 1e-6)


def mmd_rbf_unbiased_quadratic(X: np.ndarray, Y: np.ndarray, sigma: float) -> Tuple[float, float]:
    """
    Exact unbiased MMD^2 (quadratic-time). Returns (MMD, MMD^2).

    Requires at least 2 samples in each set (OK for your case with 2 gen samples).
    """
    n, m = X.shape[0], Y.shape[0]
    if n < 2 or m < 2:
        raise ValueError("Need at least 2 samples in each set for unbiased MMD (quadratic).")

    gamma = 1.0 / (2.0 * sigma * sigma)

    Kxx = np.exp(-gamma * _pairwise_sq_dists(X, X))
    Kyy = np.exp(-gamma * _pairwise_sq_dists(Y, Y))
    Kxy = np.exp(-gamma * _pairwise_sq_dists(X, Y))

    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / (n * (n - 1))
    term_yy = Kyy.sum() / (m * (m - 1))
    term_xy = Kxy.mean()

    mmd2 = float(term_xx + term_yy - 2.0 * term_xy)
    # Unbiased estimator can be slightly negative due to finite sample noise
    mmd2_clamped = float(max(mmd2, 0.0))
    mmd = float(math.sqrt(mmd2_clamped))
    return mmd, mmd2


def bootstrap_ci_quadratic_mmd(
    X: np.ndarray,
    Y: np.ndarray,
    sigma: float,
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    """
    Bootstrap CI for MMD using the quadratic unbiased estimator.

    Works with 2 samples in Y (your case), but the CI will be wide.
    """
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)

    n = X.shape[0]
    m = Y.shape[0]

    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)  # bootstrap resample X
        iy = rng.integers(0, m, size=m)  # bootstrap resample Y (m can be 2)
        xb = X[ix]
        yb = Y[iy]
        # still requires >=2 in each; if you ever have m==1, this will fail
        mmd, _mmd2 = mmd_rbf_unbiased_quadratic(xb, yb, sigma=sigma)
        stats[b] = mmd

    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


# ----------------------------
# File discovery
# ----------------------------
def resolve_real_trot_paths(real_root: str) -> List[str]:
    """
    Accept either:
      - dataset root containing trot/*.npy
      - direct trot folder containing *.npy
    """
    cand1 = glob.glob(os.path.join(real_root, "trot", "*.npy"))
    cand2 = glob.glob(os.path.join(real_root, "*.npy"))

    if len(cand1) > 0:
        return sorted(cand1)
    if len(cand2) > 0:
        return sorted(cand2)

    raise ValueError(
        "Could not find real .npy files. Expected either:\n"
        f"  {os.path.join(real_root, 'trot', '*.npy')}\n"
        f"or\n"
        f"  {os.path.join(real_root, '*.npy')}\n"
    )


# Matches both epoch1000_trot_*.npy and epoch_1000_trot_*.npy (also allows extra prefixes)
EPOCH_RE = re.compile(r".*epoch[_-]?(\d+).*trot.*\.npy$", re.IGNORECASE)

def find_generated_by_epoch(gen_root: str) -> Dict[int, List[str]]:
    paths = glob.glob(os.path.join(gen_root, "*.npy"))
    by_epoch: Dict[int, List[str]] = {}
    for p in paths:
        name = os.path.basename(p)
        m = EPOCH_RE.match(name)
        if not m:
            continue
        ep = int(m.group(1))
        by_epoch.setdefault(ep, []).append(p)
    return dict(sorted(by_epoch.items(), key=lambda kv: kv[0]))


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_root", type=str, required=True, help="Dataset root (contains trot/) OR direct trot folder")
    ap.add_argument("--gen_root", type=str, required=True, help="Generated samples folder containing *.npy with epoch and trot in name")
    ap.add_argument("--out_dir", type=str, default="./mmd_trot_out", help="Output directory")

    ap.add_argument("--max_real", type=int, default=1000, help="Max real samples to use (subsampled)")
    ap.add_argument("--max_gen", type=int, default=None, help="Max generated samples per epoch to use (subsampled). Default: use all found.")
    ap.add_argument("--boot", type=int, default=500, help="Bootstrap replicates for CI (quadratic MMD)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed")
    ap.add_argument("--standardize", action="store_true", help="Z-score features using real-feature mean/std")
    ap.add_argument("--sigma_cap", type=int, default=1000, help="Cap sample count used for median sigma heuristic")
    ap.add_argument("--min_gen_per_epoch", type=int, default=2, help="Skip epochs with fewer than this many generated samples (default 2)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    real_paths = resolve_real_trot_paths(args.real_root)
    gen_by_epoch = find_generated_by_epoch(args.gen_root)

    if len(gen_by_epoch) == 0:
        raise ValueError(
            f"No generated files matched. Ensure filenames contain 'epoch' + digits and 'trot'. Folder: {args.gen_root}"
        )

    # Load real features once
    Xr = load_features(real_paths, max_samples=args.max_real, seed=args.seed)

    # Optional standardization
    if args.standardize:
        mu = Xr.mean(axis=0, keepdims=True)
        sd = Xr.std(axis=0, keepdims=True) + 1e-8
        Xr = (Xr - mu) / sd
    else:
        mu = None
        sd = None

    # Choose sigma once using the first usable epoch
    sigma = None
    first_usable_ep = None
    for ep, gen_paths in gen_by_epoch.items():
        if len(gen_paths) >= args.min_gen_per_epoch:
            Xg_tmp = load_features(gen_paths, max_samples=args.max_gen, seed=args.seed + ep)
            if args.standardize:
                Xg_tmp = (Xg_tmp - mu) / sd
            sigma = median_heuristic_sigma(Xr, Xg_tmp, cap=args.sigma_cap, seed=args.seed)
            first_usable_ep = ep
            break

    if sigma is None:
        raise ValueError(f"All epochs have fewer than {args.min_gen_per_epoch} generated trot samples.")

    rows = []
    skipped = []

    for ep, gen_paths in gen_by_epoch.items():
        if len(gen_paths) < args.min_gen_per_epoch:
            skipped.append((ep, len(gen_paths)))
            continue

        Xg = load_features(gen_paths, max_samples=args.max_gen, seed=args.seed + ep)
        if args.standardize:
            Xg = (Xg - mu) / sd

        # Exact unbiased quadratic MMD point estimate
        mmd, mmd2 = mmd_rbf_unbiased_quadratic(Xr, Xg, sigma=sigma)

        # Bootstrap CI (quadratic)
        # Note: with only 2 gen samples, CI can be wide; that's expected.
        ci_lo, ci_hi = bootstrap_ci_quadratic_mmd(Xr, Xg, sigma=sigma, n_boot=args.boot, seed=args.seed + 123)

        rows.append({
            "epoch": ep,
            "n_real": int(Xr.shape[0]),
            "n_gen": int(Xg.shape[0]),
            "mmd": float(mmd),
            "mmd_ci_lo": float(ci_lo),
            "mmd_ci_hi": float(ci_hi),
            "mmd2_unclamped": float(mmd2),
            "sigma_rbf": float(sigma),
            "feature_dim": int(Xr.shape[1]),
            "standardize": bool(args.standardize),
        })

    if len(rows) == 0:
        raise ValueError("No epochs were processed. Check your generated filenames and sample counts.")

    df = pd.DataFrame(rows).sort_values("epoch")

    # Write results
    csv_path = os.path.join(args.out_dir, "mmd_trot_results.csv")
    json_path = os.path.join(args.out_dir, "mmd_trot_results.json")
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)

    # Plot
    fig = plt.figure(figsize=(9, 4.8))
    ax = fig.add_subplot(111)

    x = df["epoch"].to_numpy(dtype=float)
    y = df["mmd"].to_numpy(dtype=float)
    ylo = df["mmd_ci_lo"].to_numpy(dtype=float)
    yhi = df["mmd_ci_hi"].to_numpy(dtype=float)

    ax.plot(x, y, marker="o")
    mask = np.isfinite(ylo) & np.isfinite(yhi)
    if mask.any():
        ax.fill_between(x[mask], ylo[mask], yhi[mask], alpha=0.2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MMD (RBF)")
    ax.set_title("Trot divergence vs epoch (MMD with 95% bootstrap CI)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    plot_path = os.path.join(args.out_dir, "mmd_trot_vs_epoch.png")
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    # Summary
    best = df.loc[df["mmd"].idxmin()]
    last = df.iloc[-1]
    summary = {
        "first_usable_epoch_for_sigma": int(first_usable_ep),
        "sigma_rbf": float(sigma),
        "feature_dim": int(df["feature_dim"].iloc[0]),
        "standardize": bool(df["standardize"].iloc[0]),
        "n_real_used": int(df["n_real"].iloc[0]),
        "boot_replicates": int(args.boot),
        "best_epoch_by_mmd": int(best["epoch"]),
        "best_mmd": float(best["mmd"]),
        "last_epoch": int(last["epoch"]),
        "last_mmd": float(last["mmd"]),
        "skipped_epochs": [{"epoch": int(e), "n_gen": int(k)} for (e, k) in skipped],
    }

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Wrote:")
    print("  ", csv_path)
    print("  ", json_path)
    print("  ", plot_path)
    print("  ", summary_path)

    if skipped:
        print("\nSkipped epochs (insufficient generated samples):")
        for ep, k in skipped:
            print(f"  epoch {ep}: n_gen={k}")

    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
