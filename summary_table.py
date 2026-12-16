"""Export the active study as a compact, editable Markdown results sheet."""

from pathlib import Path

from src.core.files import read_json

PERCENT = 100


def export(paths: dict[str, Path], report: dict, output: Path) -> None:
    base = read_json(paths["E0"] / "manifest.json")
    e2 = report["E2"]
    lower, upper = e2["ci95"]
    rows = [
        f"# Серия {base['profile']['id']} · результаты на CPU",
        "",
        f"Базовый seed {base['seed']}. E0, итоговая точность {report['E0']['accuracy']:.2%}.",
        f"В E1 различаются {report['E1']['different_steps']} из {report['E1']['steps']} шагов.",
        f"E2, N = {e2['n']}. Среднее {e2['mean']:.3%}, s = {PERCENT * e2['sample_sd']:.3f} п.п., "
        f"95% ДИ от {lower:.3%} до {upper:.3%}. Ориентир 2s = {PERCENT * e2['effect']:.3f} п.п.",
        f"E3, Δθ = {report['E3']['delta_theta']:.6g}. Только веса дают Δθ = {report['weights']['delta_theta']:.6g}.",
        "",
        "## E4",
        "",
        "| B | N | Среднее, мс | Медиана, мс | p95, мс | CV | Обр./с |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["E4"]:
        rows.append(
            "| {batch_size} | {repeats} | {mean_ms:.4f} | {median_ms:.4f} | "
            "{p95_ms:.4f} | {cv:.2%} | {samples_per_second:.0f} |".format(**row)
        )
    rows.extend(
        ["", "## Запуски", "", "| Код | Seed | Val accuracy | RUN_ID |", "|---|---:|---:|---|"]
    )
    for key, path in paths.items():
        seed = read_json(path / "manifest.json")["seed"]
        final = read_json(path / "summary.json")
        metric = f"{final['val_accuracy']:.2%}" if "val_accuracy" in final else "—"
        rows.append(
            f"| {key} | {seed} | {metric} | [{path.name}](../{path.as_posix()}/manifest.json) |"
        )
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
