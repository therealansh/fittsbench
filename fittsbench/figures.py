"""Static, reproducible Matplotlib figures for the collected-data extension."""

import os
from collections import defaultdict

from .core import fit_line, predict
from .heldout import GROUP_FIELDS


def plot_conditions(rows, destination):
    os.environ.setdefault("MPLCONFIGDIR", str(destination.parent.parent / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(destination.parent.parent / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in GROUP_FIELDS)].append(row)
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.8), squeeze=False)
    for axis, (group, points) in zip(axes[0], sorted(groups.items())):
        collector, protocol, timing, purpose, device, posture = group
        xs = [r["id_shannon"] for r in points]
        ys = [r["mean_time_ms"] for r in points]
        axis.scatter(xs, ys, label="Human condition mean")
        fit = fit_line(xs, ys)
        ends = [min(xs), max(xs)]
        axis.plot(ends, [predict(fit, x) for x in ends], label="In-sample Shannon fit")
        for row in points:
            axis.annotate(row["cond_id"], (row["id_shannon"], row["mean_time_ms"]),
                          xytext=(4, 6), textcoords="offset points", fontsize=8)
        axis.set_title(f"{device.title()} / {posture.replace('_', ' ')}\n{collector} · {protocol} · {purpose}\n{points[0]['n_participants']} participants")
        axis.set_xlabel("Shannon index of difficulty (bits)")
        axis.set_ylabel("Mean recorded interval (ms)")
        axis.margins(x=0.16, y=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Collected sessions: exploratory, all recorded attempts")
    fig.tight_layout()
    fig.savefig(destination / "pointing_time.png", dpi=160)
    fig.savefig(destination / "pointing_time.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
