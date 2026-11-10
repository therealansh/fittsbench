"""Deterministic rendered PDD conditions for the RQ3 vision benchmark."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

IMAGE_DIR = ROOT / "assets" / "rq3"
PX_PER_MM = 2.5
SCALE_BAR_MM = 50.0


def render_condition(row: pd.Series, path: Path) -> Path:
    """Render one fixed-scale 1D pointing condition without timing information."""
    distance = float(row["distance"])
    width = float(row["width"])
    canvas_mm = 400.0
    height_mm = 60.0
    fig, ax = plt.subplots(figsize=(canvas_mm * PX_PER_MM / 100, 1.8), dpi=100)
    ax.set_xlim(0, canvas_mm)
    ax.set_ylim(0, height_mm)
    ax.axis("off")

    left = (canvas_mm - distance) / 2
    right = left + distance
    target_height = 28.0
    y = 20.0
    for center in (left, right):
        ax.add_patch(Rectangle((center - width / 2, y), width, target_height,
                               facecolor="#2563eb", edgecolor="#111827", linewidth=1))
    ax.annotate("", xy=(right, 14), xytext=(left, 14),
                arrowprops={"arrowstyle": "<->", "color": "#374151", "linewidth": 1.2})
    ax.text((left + right) / 2, 9, "target-centre distance", ha="center", va="center",
            fontsize=9, color="#374151")

    bar_x, bar_y = 18.0, 4.0
    ax.plot([bar_x, bar_x + SCALE_BAR_MM], [bar_y, bar_y], color="#111827", linewidth=3)
    ax.plot([bar_x, bar_x], [bar_y - 1.5, bar_y + 1.5], color="#111827", linewidth=1)
    ax.plot([bar_x + SCALE_BAR_MM, bar_x + SCALE_BAR_MM], [bar_y - 1.5, bar_y + 1.5],
            color="#111827", linewidth=1)
    ax.text(bar_x + SCALE_BAR_MM / 2, bar_y + 2.5, f"{SCALE_BAR_MM:g} mm",
            ha="center", va="bottom", fontsize=8, color="#111827")
    ax.text(canvas_mm - 8, height_mm - 5, str(row["cond_id"]), ha="right", va="top",
            fontsize=10, weight="bold", color="#111827")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor="white", bbox_inches=None,
                metadata={"Software": "FittsBench protocol v2"})
    plt.close(fig)
    return path


def render_pdd_conditions(conditions: pd.DataFrame, root: Path = IMAGE_DIR) -> dict[str, Path]:
    """Render the eight PDD conditions from their condition rows."""
    if set(conditions["dataset"]) != {"pdd"} or len(conditions) > 8:
        raise ValueError("RQ3 rendering accepts at most eight PDD conditions")
    return {
        str(row["cond_id"]): render_condition(row, Path(root) / f"{row['cond_id']}.png")
        for _, row in conditions.sort_values("cond_id").iterrows()
    }


def sha256(path: Path) -> str:
    """SHA-256 of an immutable rendered input."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    from fittsbench.loaders import pdd

    images = render_pdd_conditions(pdd.load_conditions())
    for cond_id, path in sorted(images.items()):
        print(f"{cond_id}: {path.relative_to(ROOT)} {sha256(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
