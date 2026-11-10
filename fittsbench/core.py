"""Deterministic serialization, Fitts fits and prediction metrics."""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def id_shannon(amplitude, width):
    """log2(A/W + 1), MacKenzie (1992); dimensions must use the same unit."""
    return math.log2(amplitude / width + 1)


def id_fitts(amplitude, width):
    """log2(2A/W), original Fitts formulation (1954)."""
    return math.log2(2 * amplitude / width)


def fit_line(xs, ys):
    """OLS y=a+b*x; returns None when two parameters are not identifiable."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    xx = sum((x - mx) ** 2 for x in xs)
    if xx <= 1e-12:
        return None
    xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    yy = sum((y - my) ** 2 for y in ys)
    slope = xy / xx
    return {"intercept_ms": my - slope * mx, "slope_ms_per_bit": slope,
            "pearson_r": xy / math.sqrt(xx * yy) if yy > 0 else None}


def predict(fit, x):
    return fit["intercept_ms"] + fit["slope_ms_per_bit"] * x


def metrics(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError("Metrics require nonempty, equally sized observations")
    errors = [p - y for p, y in zip(predictions, truth)]
    return {"mae_ms": statistics.mean(abs(e) for e in errors),
            "rmse_ms": math.sqrt(statistics.mean(e * e for e in errors))}
