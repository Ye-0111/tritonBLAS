"""Pure-Python evaluation metrics and YAML loader for tritonBLAS NV benchmarks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def percentile(values: Sequence[float], p: float) -> float:
    """Compute percentile p in [0, 100] with linear interpolation (matches numpy.percentile)."""
    if not values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return (1.0 - frac) * sorted_vals[lo] + frac * sorted_vals[hi]


def selection_loss_pct(t_selected: float, t_best: float) -> float:
    """Relative slowdown (%) of the selected config vs oracle best in the candidate pool."""
    if t_best <= 0.0:
        raise ValueError(f"t_best must be positive, got {t_best}")
    return ((float(t_selected) - float(t_best)) / float(t_best)) * 100.0


def relative_throughput_pct(t_ref: float, t_impl: float) -> float:
    """Relative throughput (%) compared to reference (e.g. cuBLASLt): t_ref / t_impl * 100."""
    if t_impl <= 0.0:
        return 0.0
    return (float(t_ref) / float(t_impl)) * 100.0


def break_even_calls(
    first_autotune_s: float,
    first_model_s: float,
    steady_model_ms: float,
    steady_autotune_ms: float,
) -> Optional[float]:
    """Return number of repeated calls needed for autotune to amortize its extra first-call cost.

    Returns None when the model's steady-state latency is <= autotune's (autotune never pays back)
    or when first_autotune_s <= first_model_s.
    """
    extra_first_s = float(first_autotune_s) - float(first_model_s)
    steady_diff_s = (float(steady_model_ms) - float(steady_autotune_ms)) * 1e-3
    if extra_first_s <= 0.0:
        return 0.0
    if steady_diff_s <= 1e-12:
        return None
    return extra_first_s / steady_diff_s


def _average_ranks(vals: Sequence[float]) -> List[float]:
    """Assign 1-based average ranks handling ties properly."""
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient in pure Python."""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have identical lengths.")
    n = len(xs)
    if n < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    den_x = sum((a - mean_x) ** 2 for a in rx)
    den_y = sum((b - mean_y) ** 2 for b in ry)
    den = math.sqrt(den_x * den_y)
    if den <= 1e-15:
        return 0.0
    return num / den


def summarize_losses(losses_pct: Sequence[float], threshold_pct: float = 5.0) -> Dict[str, float]:
    """Summarize selection loss distribution: P50, P90, mean, max, and <= threshold ratio (%)."""
    if not losses_pct:
        return {
            "count": 0,
            "p50": 0.0,
            "p90": 0.0,
            "mean": 0.0,
            "within_threshold_pct": 0.0,
            "max": 0.0,
        }
    vals = [float(v) for v in losses_pct]
    within = sum(1 for v in vals if v <= threshold_pct + 1e-12)
    return {
        "count": len(vals),
        "p50": percentile(vals, 50.0),
        "p90": percentile(vals, 90.0),
        "mean": sum(vals) / len(vals),
        "within_threshold_pct": (within / len(vals)) * 100.0,
        "max": max(vals),
    }


def _parse_scalar(raw: str):
    val = raw.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    try:
        return int(val)
    except ValueError:
        return val


def load_yaml_dataset(path: str) -> List[Dict]:
    """Load list-of-dicts benchmark YAML using PyYAML if present, else stdlib fallback."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml

        data = yaml.safe_load(text)
        return list(data or [])
    except ImportError:
        pass

    records: List[Dict] = []
    cur: Optional[Dict] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            if cur is not None:
                records.append(cur)
            cur = {}
            line = line[2:].strip()
        if ":" in line and cur is not None:
            k, v = line.split(":", 1)
            cur[k.strip()] = _parse_scalar(v)
    if cur is not None:
        records.append(cur)
    return records
