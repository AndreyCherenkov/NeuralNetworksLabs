"""Reproducible figures, drawn only from JSON logs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.engine.trainer import history, summary

TEAL = "#00786A"
NAVY = "#193450"
ORANGE = "#BE512B"
BLUE = "#3065AD"
DPI = 150


def panel(count: int):
    fig, axes = plt.subplots(1, count, figsize=(5 * count, 3.35), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=NAVY)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
    return fig, axes


def export(fig, path):
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def performance(path: Path, out: Path, mode: str):
    rows = summary(path)["measurements"]
    size = [row["batch_size"] for row in rows]
    metrics = [
        ("median_ms", "Медиана задержки, мс", TEAL),
        ("samples_per_second", "Пропускная способность, обр./с", BLUE),
    ]
    if rows[0]["peak_bytes"] is not None:
        metrics.append(("peak_bytes", "Пик памяти GPU, байт", ORANGE))
    fig, axes = panel(len(metrics))
    for ax, (key, title, color) in zip(axes, metrics, strict=True):
        ax.plot(size, [r[key] for r in rows], "o-", lw=2, color=color)
        if key == "median_ms":
            ax.plot(size, [r["p95_ms"] for r in rows], "o--", lw=1, color=ORANGE, label="p95")
            ax.legend(frameon=False)
        ax.set(xscale="log", xlabel="Размер пакета", title=title, ylim=(0, None))
        ax.set_xticks(size, labels=size)
        ax.minorticks_off()
    export(fig, out / f"performance_{mode}.png")


def charts(paths: dict[str, Path], out: Path, mode: str = "A"):
    performance(paths["E4"], out, mode)
    if mode != "A":
        return
    fig, (loss, accuracy) = panel(2)
    baseline = history(paths["E0"])
    x = [row["epoch"] for row in baseline]
    for role, color, label in (("train", TEAL, "train"), ("val", ORANGE, "val")):
        loss.plot(x, [r[f"{role}_loss"] for r in baseline], "o-", label=label, color=color)
    loss.set(xlabel="Эпоха", title="E0  ·  Перекрёстная энтропия")
    loss.legend(frameon=False)
    for i in range(5):
        values = [r["val_accuracy"] * 100 for r in history(paths[f"S{i}"])]
        accuracy.plot(x, values, lw=1.8, label=f"S{i}")
    accuracy.set(xlabel="Эпоха", title="E2  ·  Точность на val, %")
    accuracy.legend(ncol=3, frameon=False, fontsize=8)
    export(fig, out / "training.png")
    fig, axes = panel(2)
    for ax, (metric, title) in zip(
        axes,
        [("train_loss", "Потери на train"), ("val_accuracy", "Точность на val")],
        strict=True,
    ):
        for key, label, color, style in [
            ("E3a", "Без остановки", NAVY, "-"),
            ("E3b", "Полный снимок", TEAL, "--"),
            ("weights", "Только веса", ORANGE, ":"),
            ("order", "Веса и порядок", BLUE, "-."),
        ]:
            start = len(x) // 2 - 1 if key in {"weights", "order"} else 0
            ax.plot(
                x[start:],
                [r[metric] for r in history(paths[key])[start:]],
                style,
                lw=2,
                color=color,
                label=label,
            )
        ax.axvline(len(x) // 2, color="gray", lw=1)
        ax.set(xlabel="Эпоха", title=title)
    axes[0].legend(frameon=False, fontsize=8)
    export(fig, out / "resume.png")
