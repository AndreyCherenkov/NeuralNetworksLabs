"""Generate an evidence-based report from study.py logs. Run from the project root."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics as stat
import subprocess
import tempfile
import zipfile
from html import escape
from pathlib import Path

import yaml

REPORTS = Path("reports")
MODES = []
NOTES = []
RUN = {}
CFG = {}
META = {}
END = {}
HIST = {}
COMP = {}
PAGES = []
Z = "—"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hashed(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def fmt(x, digits=3):
    return Z if x is None else f"{x:.{digits}f}".replace(".", ",")


def num(x):
    return Z if x is None else f"{x:.5g}".replace(".", ",")


def pct(x, digits=2):
    return Z if x is None else fmt(x * 100, digits) + "%"


def verdict(value):
    if value is None:
        return "Нет данных"
    return "Выполнено" if value else "Не выполнено"


def table(headers, rows, css=""):
    def cell(x, tag):
        return f"<{tag}>{escape(str(x))}</{tag}>"

    return (
        f'<table class="{css}"><thead><tr>'
        + "".join(cell(x, "th") for x in headers.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(cell(x, "td") for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


def page(section, heading, body):
    PAGES.append((section, heading, body))


def p(text):
    return f"<p>{text}</p>"


def note(text):
    return f'<div class="note">{text}</div>'


def h(text):
    return f"<h2>{text}</h2>"


def label(mode, key):
    return key if mode == "A" else mode + "." + key


DEMO_UUID = "09b6bac823c94734a42d112208d60389"


def add_runs():
    for mode in "ABC":
        path = REPORTS / f"series_{mode}.json"
        if not path.exists():
            continue
        index = read(path)
        keys = ["E1a", "E1b", "E3a", "E3b", "E4"]
        if mode == "A":
            keys = [
                "E0",
                *keys,
                *(f"S{i}" for i in range(5)),
                "W1",
                "W2",
                "weights",
                "order",
                "moments",
            ]
        if not set(keys).issubset(index):
            if mode == "A":
                raise ValueError("Неполная серия A в reports/series_A.json")
            NOTES.append(f"Для режима {mode} отсутствует часть запусков.")
            continue
        if mode == "A" and index["E0"].endswith("_" + DEMO_UUID):
            raise SystemExit(
                "В series_A.json указана исходная демонстрационная серия. Нужен индекс ваших запусков."
            )
        MODES.append(mode)
        for key, value in index.items():
            code = label(mode, key)
            path = Path("runs") / value.replace(chr(92), "/").rstrip("/").split("/")[-1]
            RUN[code] = path
            meta = META[code] = read(path / "manifest.json")
            cfg = CFG[code] = yaml.safe_load(
                (path / "config.resolved.yaml").read_text(encoding="utf-8-sig")
            )
            END[code] = read(path / "summary.json")
            if meta["run_id"] != path.name or meta["config_hash"] != hashed(cfg):
                raise ValueError(f"{code}: несовпадение имени или хеша конфигурации")
            identity = hashed(
                {
                    "code": meta["git"],
                    "config": cfg,
                    "data": meta["data"],
                    "seed": meta["seed"],
                }
            )
            if identity != meta["exp_id"] or not path.name.startswith(identity + "_"):
                raise ValueError(f"{code}: EXP_ID не совпадает с содержимым манифеста")
            if key != "E4":
                HIST[code] = [
                    json.loads(line)
                    for line in (path / "metrics.jsonl")
                    .read_text(encoding="utf-8-sig")
                    .splitlines()
                    if line.strip()
                ]
    if "A" not in MODES:
        raise FileNotFoundError(
            "Нужен файл reports/series_A.json из завершённой серии A"
        )

    if any(m["profile"] != META["E0"]["profile"] for m in META.values()):
        raise ValueError("Обнаружены разные профили в одной серии")
    if len(set(RUN.values())) != len(RUN):
        raise ValueError("Нельзя использовать один запуск под несколькими именами")
    print("E0:", RUN["E0"].name)
    print("Профиль:", META["E0"]["profile"]["id"])


def profile_valid(c):
    ident = c["profile"]["student_id_hash"]

    def pick(pos, choices):
        return choices[int(ident[pos : pos + 2], 16) % len(choices)]

    return all(
        (
            c["profile"]["id"] == "P" + ident[:6],
            c["profile"]["base_seed"] == int(ident[:8], 16) % 2**31,
            c["data"]["train_fraction"] == pick(8, [0.2, 0.25, 0.3, 0.35]),
            c["model"]["width"] == pick(10, [48, 64, 96, 128]),
            c["model"]["depth"] == pick(12, [3, 4, 5]),
            c["train"]["batch_size"] == pick(14, [64, 128, 256]),
            c["optimizer"]["name"] == pick(16, ["adamw", "sgd"]),
            c["scheduler"]["name"] == pick(18, ["cosine", "step"]),
            c["profiling"]["batch_sizes"]
            == pick(20, [[1, 8, 32, 64], [1, 8, 32, 128], [1, 16, 64, 256]]),
        )
    )


def log_contrast(a, b):
    def losses(k):
        return [v for r in HIST[k] for v in r["step_losses"]]

    la, lb = losses(a), losses(b)
    errors = [abs(x - y) / max(1, abs(x)) for x, y in zip(la, lb)]
    return {
        "same_exp": META[a]["exp_id"] == META[b]["exp_id"],
        "same_split": META[a]["data"] == META[b]["data"],
        "same_batch": END[a]["first_batch"] == END[b]["first_batch"],
        "same_environment": META[a]["environment"] == META[b]["environment"],
        "same_steps": len(la)
        == len(lb)
        == END[a]["global_step"]
        == END[b]["global_step"],
        "different_steps": sum(e != 0 for e in errors) + abs(len(la) - len(lb)),
        "max_relative_loss": max(errors),
        "accuracy_gap": abs(acc(a) - acc(b)),
    }


def acc(k):
    return END[k]["val_accuracy"]


def measured_delta(a, b, saved):
    files = [RUN[key] / "checkpoints/last.pt" for key in (a, b)]
    if all(path.is_file() for path in files):
        import torch

        def weights(path):
            params = torch.load(path, map_location="cpu", weights_only=True)["model"]
            return torch.cat(
                [
                    v.flatten().double()
                    for k, v in params.items()
                    if k.endswith((".weight", ".bias"))
                ]
            )

        x, y = map(weights, files)
        return float((x - y).norm() / (x.norm() + 1e-12))
    return saved.get("delta_theta")


def compare(a, b, saved):
    actual = log_contrast(a, b)
    valid = all(
        k in saved and math.isclose(value, saved[k], abs_tol=1e-12)
        for k, value in actual.items()
    )
    actual["delta_theta"] = measured_delta(a, b, saved if valid else {})
    return actual


def check_byte_change():
    """Flip a bit in memory only, without modifying the dataset."""
    cfg = CFG["E1a"]
    meta = META["E1a"]
    folder = Path(cfg["data"]["root"]) / "cifar-10-batches-py"
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    files = {}
    if not all((folder / name).is_file() for name in names):
        return {}
    for name in names:
        with (folder / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashed(files) != meta["data"]["data_fingerprint"]:
        NOTES.append(
            "Текущая копия данных отличается от зафиксированной в E1a. Опыт с байтом не повторялся."
        )
        return {}
    name = names[0]
    content = bytearray((folder / name).read_bytes())
    content[0] ^= 1
    after = hashlib.sha256(content).hexdigest()
    data_hash = hashed(files | {name: after})
    new_id = hashed(
        {
            "code": meta["git"],
            "config": cfg,
            "data": meta["data"] | {"data_fingerprint": data_hash},
            "seed": meta["seed"],
        }
    )
    return {
        "file": name,
        "offset": 0,
        "before": files[name],
        "after": after,
        "new_data_hash": data_hash,
        "new_exp_id": new_id,
    }


def series_results():
    for mode in MODES:
        fn = REPORTS / ("results.json" if mode == "A" else f"results_{mode}.json")
        saved = read(fn) if fn.is_file() else {}
        if mode == "A" and (
            abs(saved.get("E0", {}).get("accuracy", -1) - acc("E0")) > 1e-12
            or not math.isclose(
                saved.get("mean_epoch_s", -1), mean_time("E0"), abs_tol=1e-9
            )
        ):
            saved = {}
        for key in ["E1", "E3"]:
            a, b = [label(mode, key + suffix) for suffix in "ab"]
            COMP[mode + key] = compare(a, b, saved.get(key, {}))
        if mode == "A":
            for key in ("weights", "order", "moments"):
                COMP[key] = compare("E3a", key, saved.get(key, {}))
            COMP["workers"] = compare("W1", "W2", saved.get("workers", {}))
            COMP["mutation"] = saved.get("mutation") or check_byte_change()


def mean_time(key):
    return stat.mean(r["epoch_seconds"] for r in HIST[key])


def stats_e4(code):
    rows = []
    for row in END[code]["measurements"]:
        v = row["samples_ms"]
        n = len(v)
        avg = stat.mean(v)
        rows.append(
            dict(
                row,
                mean_ms=avg,
                median_ms=stat.median(v),
                p95_ms=stat.quantiles(v, n=100, method="inclusive")[94],
                samples_per_second=1000 * row["batch_size"] / avg,
                cv=stat.stdev(v) / avg,
                repeats=n,
            )
        )
    return rows


def chart(title, ticks, series):
    colors = ["#06776d", "#c45424", "#385caa", "#86508b", "#778b36"]
    values = [v for _, line in series for v in line]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 0.00001)
    lo = max(0, lo - 0.07 * span)
    hi += 0.07 * span

    def x(i):
        return 69 + 292 * i / max(len(ticks) - 1, 1)

    def y(v):
        return 171 - 122 * (v - lo) / (hi - lo)

    bits = [
        '<svg viewBox="0 0 385 206" xmlns="http://www.w3.org/2000/svg" role="img">',
        f'<text x="7" y="16" font-size="15" font-weight="bold">{title}</text>',
    ]
    for i in range(5):
        val = lo + (hi - lo) * i / 4
        bits.append(
            f'<path d="M66 {y(val)} H365" stroke="#d7e1e4"/><text x="61" y="{y(val) + 4}" text-anchor="end">{val:.3g}</text>'
        )
    for i, tick in enumerate(ticks):
        if (
            len(ticks) < 14
            or i % math.ceil(len(ticks) / 10) == 0
            or i == len(ticks) - 1
        ):
            bits.append(f'<text x="{x(i)}" y="193" text-anchor="middle">{tick}</text>')
    for j, (key, line) in enumerate(series):
        color = colors[j % len(colors)]
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(line))
        bits.append(
            f'<polyline points="{points}" stroke="{color}" stroke-width="2.4" fill="none"/>'
        )
        pos = 12 + j * min(110, 365 / len(series))
        bits.append(
            f'<text x="{pos}" y="35" fill="{color}" font-weight="bold">{key}</text>'
        )
        for i, v in enumerate(line):
            bits.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="2.5" fill="{color}"/>')
    return "".join(bits) + "</svg>"


def charts(*items):
    return '<div class="charts">' + "".join(items) + "</div>"


def setup():
    cfg = CFG["E0"]
    m = META["E0"]
    env = m["environment"]
    data = m["data"]
    k = cfg["train"]["epochs"]
    cost = mean_time("E0")
    keys = sorted(HIST)
    total = 0
    count = 0
    for key in keys:
        marker = RUN[key] / "continuation.json"
        prefix = read(marker)["inherited_epochs"] if marker.exists() else 0
        count += len(HIST[key]) - prefix
        total += sum(r["epoch_seconds"] for r in HIST[key][prefix:])
    valid = all(profile_valid(c) for c in CFG.values())
    gpu = next(
        (META[label(mode, "E1a")]["environment"] for mode in MODES if mode != "A"), None
    )
    rows = [
        ("Профиль", m["profile"]["id"] + " · базовый seed " + str(m["seed"])),
        (
            "Обучение",
            f"{k} эпох · пакет {cfg['train']['batch_size']} · доля {pct(cfg['data']['train_fraction'], 0)}",
        ),
        (
            "Модель",
            f"SmallCnn · ширина {cfg['model']['width']} · глубина {cfg['model']['depth']} · {m['trainable']:,} параметров".replace(
                ",", " "
            ),
        ),
        (
            "Оптимизация",
            f"{cfg['optimizer']['name'].upper()} · LR {num(cfg['optimizer']['lr'])} · weight decay {num(cfg['optimizer']['weight_decay'])}",
        ),
        ("Планировщик", cfg["scheduler"]["name"]),
        ("Пакеты E4", ", ".join(map(str, cfg["profiling"]["batch_sizes"]))),
        ("CPU", env["cpu"] + f" · потоков PyTorch {cfg['experiment']['threads']}"),
        ("Среда CPU", f"Python {env['python']} · PyTorch {env['torch']}"),
    ]
    if gpu:
        rows.extend(
            [
                ("Видеокарта", ", ".join(gpu["gpu_names"])),
                (
                    "Среда GPU",
                    f"PyTorch {gpu['torch']} · CUDA {gpu['cuda']} · cuDNN {gpu['cudnn']}",
                ),
            ]
        )
    body = note(
        "Цель работы — проверить, при каких условиях повторный запуск и продолжение из контрольной точки воспроизводят траекторию обучения. Основная метрика — точность на валидационной выборке после последней эпохи."
    )
    body += table("Условие|Значение по конфигурации и манифестам", rows)
    body += p(
        "Поля профиля пересчитаны по SHA-256 по правилам §11.1. "
        + (
            "Отклонений не обнаружено."
            if valid
            else "Найдены несовпадения с таблицей профиля, поэтому требуется проверка конфигурации."
        )
        + " [E0, E4 и реестр запусков]"
    )
    body += h("Данные и бюджет")
    body += p(
        f"В официальной обучающей части CIFAR-10 выделены 5 000 изображений для val и 2 000 для cal. Из оставшихся 43 000 выбраны {data['train_used']:,} изображений по фиксированному seed разбиения {data['split_seed']}. Cal и официальный test из 10 000 изображений не участвовали в настройке модели [E0].".replace(
            ",", " "
        )
    )
    body += p(
        f"В E0 эпоха с валидацией заняла в среднем <b>{fmt(cost)} с</b>. Это {'укладывается' if cost <= 60 else 'не укладывается'} в ограничение 60 с. Для {k} эпох на запуск ориентир §12 равен 13 × {k} × {fmt(cost)} ≈ {fmt(13 * k * cost, 1)} с. Этот горизонт позволяет сравнить непрерывное обучение с остановкой после эпохи {k // 2}."
    )
    body += p(
        f"По журналам выполнено {count} эпох за {fmt(total, 1)} с суммарного времени обучения с валидацией. Общая первая часть контрольных продолжений учтена один раз. В сумму не входят загрузка, сохранение файлов и E4. Идентификаторы источников приведены в приложении."
    )
    page(
        "01　/　Профиль и конфигурация",
        "Воспроизводимость обучения CNN<br>на CIFAR-10",
        body,
    )
    body = table(
        "Компонент|Вход, действие и результат",
        [
            (
                "1　Запуск",
                "YAML и профиль → проверка параметров → сборка модели, данных и цикла обучения.",
            ),
            (
                "2　Манифест",
                "Код и условия → manifest.json с версией Git, seed, конфигурацией, устройством и версиями ПО.",
            ),
            (
                "3　Артефакты",
                "RUN_ID → отдельная папка. В ней находятся итоговый YAML, environment.txt, логи и снимки.",
            ),
            (
                "4　Контрольные точки",
                "Состояние после эпохи → last.pt и best.pt → продолжение с нужного шага.",
            ),
            (
                "5　Логирование",
                "Потери на каждом шаге и метрики эпох → metrics.jsonl → итог в summary.json.",
            ),
            (
                "6　Профилирование",
                "Пакеты разных размеров → измерения latency, throughput и пик памяти для GPU.",
            ),
            (
                "7　Сравнение",
                "Несколько RUN_ID → группировка по EXP_ID и сравнение чисел и конфигураций.",
            ),
        ],
    )
    body += h("Идентичность эксперимента и запуска")
    body += p(
        "EXP_ID вычисляется как SHA-256 канонической записи кода, разрешённой конфигурации, описания данных, разбиения и seed. Состояние кода включает коммит, признак незакоммиченных изменений и хеш исходников. Аппаратное окружение хранится отдельно. RUN_ID добавляет UUID4 к EXP_ID, поэтому два повтора сохраняются в собственных каталогах [E1a, E1b]."
    )
    body += p(
        f"В E0 коммит <code>{escape(str(m['git']['commit']))}</code>, dirty = {m['git']['dirty']}. Хеш кода начинается с <code>{m['git']['source_hash'][:16]}</code>, хеш файла зависимостей — с <code>{env['lock_sha256'][:16]}</code>. В отличие от одной записи Git, этот набор отражает локальные изменения, но для их восстановления нужны и сами файлы."
    )
    body += h("Почему сохраняется полное состояние")
    body += p(
        "В снимке хранятся веса и буферы модели, оптимизатор, планировщик, GradScaler, эпоха, глобальный шаг, лучшая точность, состояния Python, NumPy, PyTorch CPU и CUDA, а также генератора DataLoader. Отдельный генератор позволяет продолжить последовательность пакетов. Альтернативу с одними весами проверяет запуск weights."
    )
    body += p(
        "Локальные журналы JSONL позволяют сравнивать каждый шаг без внешнего сервиса. Входы усредняются до "
        + str(32 // cfg["data"]["pool"])
        + " × "
        + str(32 // cfg["data"]["pool"])
        + ". Это сокращает вычисления на CPU, но теряются мелкие детали. Сравнение с полным разрешением не проводилось [E0]."
    )
    page("02　/　Устройство Experiment Harness", "Как восстановить эксперимент", body)


def baseline():
    first = HIST["E0"][0]
    last = END["E0"]
    val = read(RUN["E0"] / "evaluate_last_val.json")
    ratio = last["train_loss"] / first["train_loss"]
    gap = abs(acc("E0") - val["val_accuracy"])
    k = CFG["E0"]["train"]["epochs"]
    rows = [
        (
            "Train loss",
            fmt(first["train_loss"], 5) + " → " + fmt(last["train_loss"], 5),
            "≤ 50% начального",
            verdict(ratio <= 0.5),
        ),
        ("Точность val", pct(acc("E0")), "≥ 30%", verdict(acc("E0") >= 0.3)),
        ("Δaccuracy evaluate", num(gap), "≤ 10⁻⁶", verdict(gap <= 1e-6)),
        ("Эпохи в JSONL", len(HIST["E0"]), k, verdict(len(HIST["E0"]) == k)),
    ]
    body = h("E0. Проверка базовой модели") + table(
        "Показатель|Измерено|Критерий|Вывод", rows
    )
    body += p(
        f"После независимой загрузки last.pt точность составила {pct(val['val_accuracy'])}, val loss — {fmt(val['val_loss'], 5)}. Отношение последней потери train к первой равно {pct(ratio)}. Разрыв между точностью на train и val достиг {fmt(100 * (last['train_accuracy'] - acc('E0')), 2)} п.п. [E0]."
    )
    if last["train_accuracy"] - acc("E0") > 0.10:
        body += p(
            "Большой разрыв указывает на переобучение. Во всех сравнениях использована последняя эпоха, чтобы выбор лучшего момента не влиял на сопоставление."
        )
    seeds = sorted(
        (s for s in HIST if s.startswith("S")), key=lambda k: META[k]["seed"]
    )
    main = seeds[:5]
    epochs = list(range(1, k + 1))
    body += charts(
        chart(
            "E0 · Потери по эпохам",
            epochs,
            [
                (role, [v[f"{role}_loss"] for v in HIST["E0"]])
                for role in ["train", "val"]
            ],
        ),
        chart(
            "E2 · Точность val по эпохам, %",
            epochs,
            [(s, [v["val_accuracy"] * 100 for v in HIST[s]]) for s in main],
        ),
    )
    body += h("E2. Вариативность по начальным состояниям")
    body += table(
        "Показатель|" + "|".join(main),
        [
            ["Seed"] + [META[s]["seed"] for s in main],
            ["Точность val"] + [pct(acc(s)) for s in main],
            ["Потери val"] + [fmt(END[s]["val_loss"], 4) for s in main],
        ],
    )
    avg = stat.mean(map(acc, main))
    sd = stat.stdev(map(acc, main))
    half = 2.7764451052 * sd / math.sqrt(5)
    body += note(
        f"Средняя точность {pct(avg, 3)}. Выборочное стандартное отклонение {fmt(sd * 100)} п.п. Двусторонний 95% интервал среднего от {pct(avg - half, 3)} до {pct(avg + half, 3)} [S0–S4]."
    )
    n = len({META[s]["exp_id"] for s in main})
    same = all(META[s]["data"] == META[main[0]]["data"] for s in main)
    body += p(
        f"Использованы первые пять seed по правилу base_seed + k. Различных EXP_ID — {n}. Совпадение данных и разбиения — {'да' if same else 'нет'}. Для s использован делитель N − 1, для границ — коэффициент Стьюдента 2,776 при четырёх степенях свободы. Интервал отражает разброс по seed на фиксированной val."
    )

    def normalized(key):
        cfg = CFG[key].copy()
        cfg["experiment"] = {
            k: v
            for k, v in cfg["experiment"].items()
            if k not in ("seed", "seed_offset")
        }
        return hashed(
            [cfg, META[key]["git"], META[key]["environment"], META[key]["data"]]
        )

    independent = len({META[s]["seed"] for s in main}) == 5
    matched = len({normalized(s) for s in main}) == 1
    body += p(
        f"Проверка E2 по пяти различным seed при прочих равных — {verdict(n == 5 and independent and matched).lower()}. Ориентир различимого эффекта 2s = {fmt(200 * sd)} п.п. [S0–S4]."
    )
    if sd > 0.015:
        body += p(
            "Разброс превышает 1,5 п.п. В S0–S4 меняются и начальные веса, и последовательность пакетов. Разделить их вклад без независимой фиксации одного из генераторов нельзя."
        )
    if len(seeds) > 5:
        body += p(
            f"Дополнительные запуски S5–{seeds[-1]} использованы только для поиска близкой пары в вопросе 4. Они не входят в оценку среднего."
        )
    page("03　/　Результаты E0 и E2", "Качество и разброс по seed", body)


def passed(mode, kind):
    c = COMP[mode + kind]
    if not c["same_steps"]:
        return False
    if kind == "E1" and not all(
        (c["same_exp"], c["same_split"], c["same_batch"], c["same_environment"])
    ):
        return False
    if mode == "C":
        return None
    if c["accuracy_gap"] > (0 if mode == "A" else 0.001) + 1e-14:
        return False
    if kind == "E1":
        return c["max_relative_loss"] <= (0 if mode == "A" else 1e-5)
    if c["delta_theta"] is None:
        return None
    return c["delta_theta"] <= (1e-7 if mode == "A" else 1e-5)


def comparisons():
    yes = lambda x: "Да" if x else "Нет"
    rows = []
    for mode in MODES:
        key = mode + "E1"
        a, b = [label(mode, "E1" + suffix) for suffix in "ab"]
        c = COMP[key]
        rows.append(
            (
                a + " / " + b,
                yes(c["same_exp"]),
                yes(c["same_split"]),
                yes(c["same_batch"]),
                num(c["max_relative_loss"]),
                fmt(c["accuracy_gap"] * 100, 3),
                verdict(passed(mode, "E1"))
                if mode != "C" or passed(mode, "E1") is False
                else "Наблюдение",
            )
        )
    body = h("E1. Два независимых запуска") + table(
        "Пара|EXP_ID|Split|Пакет 1|max εrel|Δ, п.п.|Итог", rows
    )
    body += p(
        "Для режима A требуются точное совпадение входов и нулевое расхождение потерь на каждом шаге и финальной точности. В B допускаются εrel ≤ 10⁻⁵ и разница до 0,1 п.п. Здесь εrel = |x − y| / max(1, |x|). В C фиксируются наблюдаемые различия."
    )
    for mode in MODES:
        a, b = [label(mode, "E1" + suffix) for suffix in "ab"]
        c = COMP[mode + "E1"]
        body += p(
            f"[{a}, {b}] Точность {pct(acc(a))} и {pct(acc(b))}. Различающихся шагов {c['different_steps']} из {END[a]['global_step']}. Хеш первого пакета в первом запуске начинается с <code>{END[a]['first_batch'][:14]}</code>."
        )
    body += h("E3. Непрерывное обучение и перезапуск процесса")
    rows = []
    for mode in MODES:
        a, b = [label(mode, "E3" + suffix) for suffix in "ab"]
        c = COMP[mode + "E3"]
        rows.append(
            [
                a + " / " + b,
                f"{END[a]['global_step']} / {END[b]['global_step']}",
                pct(acc(a)) + " / " + pct(acc(b)),
                num(c["delta_theta"]),
                fmt(c["accuracy_gap"] * 100),
                verdict(passed(mode, "E3"))
                if mode != "C" or passed(mode, "E3") is False
                else "Наблюдение",
            ]
        )
    body += table("Пара|Шаги|Точность val|Δθ|Δ, п.п.|Итог", rows)
    body += p(
        f"Вторая траектория прерывается после эпохи {len(HIST['E3b']) // 2}. При восстановлении сохраняется исходный горизонт планировщика. Δθ = ‖θa − θb‖₂ / (‖θa‖₂ + 10⁻¹²). Порог A равен 10⁻⁷ при одинаковой точности, порог B равен 10⁻⁵ при разнице до 0,1 п.п. Во всех режимах требуется равное число шагов."
    )
    labels = ["E3a", "E3b", "weights", "order", "moments"]
    ticks = list(range(1, len(HIST["E3a"]) + 1))
    body += charts(
        *[
            chart(
                title,
                ticks,
                [(s, [r[metric] * factor for r in HIST[s]]) for s in labels],
            )
            for metric, title, factor in [
                ("train_loss", "E3 · Потери train", 1),
                ("val_accuracy", "E3 · Точность val, %", 100),
            ]
        ]
    )
    body += p(
        "Общие первые эпохи контрольных продолжений унаследованы из E3b. При совпадении траекторий линии на рисунке накладываются друг на друга."
    )
    page("03　/　Результаты E1 и E3", "Повторяемость и возобновление", body)


def speed():
    for mode in MODES:
        key = label(mode, "E4")
        rows = stats_e4(key)
        sizes = [r["batch_size"] for r in rows]
        fast = min(rows, key=lambda r: r["median_ms"])
        best = max(rows, key=lambda r: r["samples_per_second"])
        title = {"A": "CPU без AMP", "B": "CUDA без AMP", "C": "CUDA с AMP"}[mode]
        body = p(
            f"[{key}] Измерялся прямой проход модели в режиме оценки. Данные заранее размещены на устройстве. Время подготовки входа и обратный проход не учитываются. Для CUDA синхронизация выполняется до и после прямого прохода."
        )
        body += table(
            "B|N|Среднее, мс|Медиана, мс|p95, мс|CV|Обр./с|Пик, МиБ",
            [
                [
                    r["batch_size"],
                    r["repeats"],
                    fmt(r["mean_ms"], 4),
                    fmt(r["median_ms"], 4),
                    fmt(r["p95_ms"], 4),
                    pct(r["cv"], 1),
                    fmt(r["samples_per_second"], 0),
                    fmt(r["peak_bytes"] / 2**20, 2) if r.get("peak_bytes") else Z,
                ]
                for r in rows
            ],
        )
        body += charts(
            chart(
                "Задержка пакета, мс",
                sizes,
                [
                    (name, [r[metric] for r in rows])
                    for name, metric in [("Медиана", "median_ms"), ("p95", "p95_ms")]
                ],
            ),
            chart(
                "Пропускная способность, обр./с",
                sizes,
                [("B / t", [r["samples_per_second"] for r in rows])],
            ),
        )
        body += p(
            "По горизонтали указан размер пакета B. Пропускная способность вычислена отдельно для каждого размера как B, делённое на среднее время одного пакета в секундах. Перцентили рассчитаны по всем наблюдениям без удаления выбросов."
        )
        if all(r.get("peak_bytes") for r in rows):
            body += charts(
                chart(
                    "Пиковая память GPU, МиБ",
                    sizes,
                    [("Память", [r["peak_bytes"] / 2**20 for r in rows])],
                ),
                chart(
                    "Первый вызов и прогрев, мс",
                    sizes,
                    [
                        ("Первый", [r["first_ms"] for r in rows]),
                        ("Медиана", [r["median_ms"] for r in rows]),
                    ],
                ),
            )
        body += h("Проверка протокола измерений")
        body += p(
            f"Число прогревочных итераций — {min(r['warmup'] for r in rows)} при требовании 10. Минимальный размер серии — {min(r['repeats'] for r in rows)} при требовании 30. Условия по числу измерений и прогреву — {verdict(all(r['warmup'] >= 10 and r['repeats'] >= 30 for r in rows)).lower()}."
        )
        high = [str(r["batch_size"]) for r in rows if r["cv"] > 0.10]
        body += p(
            "Коэффициент вариации превышает 10% при B = "
            + ", ".join(high)
            + ". По протоколу при высоком CV серия увеличивается со стартового числа повторов до лимита. Фактическое число повторов приведено в столбце N. Значения p95 характеризуют верхнюю часть распределения. Данных для точного разделения влияния планировщика ОС, частоты устройства и фоновой нагрузки нет."
            if high
            else "Все значения CV укладываются в порог 10%. Вывод относится только к зафиксированному устройству и версии ПО."
        )
        body += note(
            f"[{key}] Минимальная медиана {fmt(fast['median_ms'], 4)} мс при B = {fast['batch_size']}. Максимальная пропускная способность {fmt(best['samples_per_second'], 0)} обр./с при B = {best['batch_size']}."
        )
        page("03　/　Результаты E4", f"Режим {mode} · {title}", body)


def levels():
    rows = []
    for mode in MODES:
        a = COMP[mode + "E1"]
        b = COMP[mode + "E3"]
        same = a["same_split"] and a["same_batch"] and a["same_exp"]
        e1 = passed(mode, "E1")
        e3 = passed(mode, "E3")
        level = "R1" if same else "R0"
        if same and e1:
            level = "R3" if e3 else "R2"
        if (
            mode == "C"
            and same
            and a["same_environment"]
            and a["same_steps"]
            and a["different_steps"] == 0
            and a["accuracy_gap"] == 0
        ):
            level = "R2¹"
        if (
            mode == "C"
            and same
            and a["same_environment"]
            and a["same_steps"]
            and a["different_steps"] == 0
            and a["accuracy_gap"] == 0
            and b["same_steps"]
            and b["delta_theta"] == 0
            and b["accuracy_gap"] == 0
            and b["different_steps"] == 0
        ):
            level = "R3¹"
        rows.append(
            [
                mode,
                level,
                " / ".join([label(mode, "E1a"), label(mode, "E1b")]),
                " / ".join([label(mode, "E3a"), label(mode, "E3b")]),
            ]
        )
    body = table("Режим|Максимум по журналам|Вход и повтор|Продолжение", rows)
    body += h("Что подтверждает каждый уровень")
    body += p(
        "R0 подтверждается манифестом, конфигурацией, отпечатками данных и записью окружения. R1 проверяется равенством разбиения и контрольной суммы первого пакета. В R2 сравниваются потери на каждом шаге и финальная точность. R3 дополнительно требует проверки параметров и числа шагов после восстановления."
    )
    for mode in MODES:
        a = COMP[mode + "E1"]
        b = COMP[mode + "E3"]
        body += p(
            f"[{label(mode, 'E1a')}, {label(mode, 'E1b')}, {label(mode, 'E3a')}, {label(mode, 'E3b')}] Режим {mode}. Максимальное εrel равно {num(a['max_relative_loss'])}, Δθ после перезапуска равно {num(b['delta_theta'])}. "
            + (
                "Данные и первый пакет совпали."
                if a["same_split"] and a["same_batch"]
                else "Расхождение локализовано уже на уровне входов."
            )
            + (
                " Для R2 не пройден хотя бы один порог E1."
                if passed(mode, "E1") is False
                else ""
            )
            + (
                " Критерии R3 не подтверждены по E3."
                if not passed(mode, "E3") and mode != "C"
                else ""
            )
        )
    if "C" in MODES:
        body += p(
            "¹ В режиме C численные пороги для траекторий не заданы. Указанный уровень описывает наблюдение в этой паре. Число шагов для AMP оценено по счётчику пакетов с оговоркой из раздела 6. AMP меняет точность операций и использует динамическое масштабирование градиента. При неизменных входах и детерминированных ядрах даже при AMP возможен точный повтор. Причинный вклад конкретного ядра без дополнительного опыта установить нельзя."
        )
    body += h("Границы восстановления")
    body += p(
        "Граница контрольной точки проходит между эпохами. Одних журналов, конфигурации и версии кода достаточно для постановки повторного эксперимента при наличии исходных данных. Для продолжения с выбранной эпохи нужны параметры и состояния оптимизации. Состояние очереди предварительной загрузки внутри эпохи не сериализуется."
    )
    body += p(
        "Различие между совпадением одной метрики и всей траектории проверяется на близкой паре из E2. Отдельная проверка с двумя работниками меняет режим с A на C на CPU, даже если AMP остаётся выключенным [W1, W2]."
    )
    page("04　/　Уровни воспроизводимости", "Какие гарантии подтверждены", body)


def questions():
    seeds = sorted(
        (s for s in HIST if s.startswith("S")), key=lambda k: META[k]["seed"]
    )
    sd = stat.stdev(map(acc, seeds[:5])) * 100
    mean = stat.mean(map(acc, seeds[:5]))
    cost = mean_time("E0") * len(HIST["E0"])
    w = COMP["workers"]
    body = h("1. Как малый эффект отличить от шума?")
    body += p(
        f"При среднем {pct(mean, 3)} и s = {fmt(sd)} п.п. ориентир 2s равен {fmt(2 * sd)} п.п. [S0–S4]. Для эффекта вдвое меньше при сохранении отношения эффекта к стандартной ошибке потребуется около 4 × 5 = 20 запусков, так как ошибка среднего убывает как 1/√N. Это {fmt(20 * cost, 1)} с против {fmt(13 * cost, 1)} с в исходном бюджете [E0]."
    )
    body += p(
        "Правило 2s не задаёт статистическую мощность. Для двух независимых групп, эффекта s, уровня значимости 5% и мощности 80% нормальное приближение даёт около 16 запусков на группу. Оценка предварительная из-за малого числа seed."
    )
    body += h("2. Что изменилось при двух работниках?")
    body += table(
        "Пара|EXP_ID одинаков|Split|Первый пакет|Разных шагов|Разница, п.п.",
        [
            [
                a + " / " + b,
                *[
                    "Да" if c[k] else "Нет"
                    for k in ("same_exp", "same_split", "same_batch")
                ],
                c["different_steps"],
                fmt(c["accuracy_gap"] * 100),
            ]
            for a, b, c in [
                ("E1a", "E1b", COMP["AE1"]),
                ("W1", "W2", w),
                ("E1a", "W1", log_contrast("E1a", "W1")),
            ]
        ],
    )
    body += p(
        f"В W1 и W2 точность {pct(acc('W1'))} и {pct(acc('W2'))}. num_workers входит в конфигурацию, поэтому при переходе от E1 к W меняется EXP_ID. Индексы выбирает основной процесс. Отсутствие случайных преобразований и упорядоченная выдача помогают сохранить порядок даже при параллельной загрузке."
    )
    body += h("3. Что теряется при переносе одних весов?")
    keys = ["E3b", "weights", "order", "moments"]
    idx = len(HIST["E3b"]) // 2
    body += table(
        "Запуск|LR после паузы|Точность|Δθ к E3a|Разных шагов",
        [
            [
                key,
                num(HIST[key][idx]["lr"]),
                pct(acc(key)),
                num(c["delta_theta"]),
                c["different_steps"],
            ]
            for key in keys
            for c in [COMP["AE3" if key == "E3b" else key]]
        ],
    )
    body += p(
        f"После загрузки одних весов отклонение точности от E3a составило {fmt(100 * COMP['weights']['accuracy_gap'])} п.п. В order дополнительно восстановлен генератор пакетов. В moments восстановлены также расписание и случайность, но сброшено состояние оптимизатора. "
        + (
            "Ненулевое Δθ в moments показывает, что сброс накопленной истории оптимизатора сам по себе меняет траекторию."
            if COMP["moments"]["delta_theta"]
            else "Вклад оптимизатора следует оценивать по отклонению параметров в moments."
        )
    )
    body += h("4. Совпадают ли траектории при близкой точности?")
    pair = next(
        (
            (a, b)
            for a, b in itertools.combinations(seeds, 2)
            if abs(acc(a) - acc(b)) < 0.001 - 1e-12
        ),
        None,
    )
    if pair:
        a, b = pair
        c = log_contrast(a, b)
        body += p(
            f"В {a} и {b} точность {pct(acc(a))} и {pct(acc(b))}, различие {fmt(100 * c['accuracy_gap'], 2)} п.п. Из {END[a]['global_step']} потерь различаются {c['different_steps']}, максимальное εrel равно {num(c['max_relative_loss'])}. Близость одной итоговой метрики не доказывает совпадение траекторий."
        )
    else:
        body += p(
            f"Среди {len(seeds)} запусков с разными seed пары с разницей строго меньше 0,1 п.п. не обнаружено. Требуемый случай на этих данных не подтверждён."
        )
    page(
        "05　/　Контрольные эксперименты · 1–4", "Шум, порядок и состояние модели", body
    )
    body = h("5. Изменится ли EXP_ID при смене среды?")
    ref = "B.E1a" if "B" in MODES else "E1a"
    meta = META[ref]
    col = "cudnn" if ref == "B.E1a" else "torch"
    body += p(
        f"[{ref}] Исходный EXP_ID — <code>{meta['exp_id']}</code>. При замене версии {('cuDNN' if col == 'cudnn' else 'PyTorch')} изменится поле environment.{col} (сейчас {escape(str(meta['environment'][col] or 'библиотека недоступна'))}). При прежних коде, конфигурации, данных и seed EXP_ID сохранится, а новый запуск получит новый RUN_ID. При изменении состава зависимостей нужно зафиксировать и новый lock."
    )
    body += p(
        "Из имеющихся данных можно гарантировать только прослеживаемость R0 при точной регистрации новой среды. Генератор и порядок входов требуют проверки R1, численная траектория и восстановление — повторных E1 и E3. Это прогноз, отдельного опыта с заменой только версии библиотеки нет."
    )
    if ref == "E1a":
        body += p(
            "Для CPU рассмотрена смена версии PyTorch по §12.3. В случае CUDA аналогичное изменение версии cuDNN отражается в environment.cudnn."
        )
    body += h("6. Будет ли замечено изменение одного байта?")
    mut = COMP["mutation"]
    if mut:
        original = META["E1a"]
        body += table(
            "Показатель|До изменения|После",
            [
                ("SHA-256 файла", mut["before"][:18], mut["after"][:18]),
                (
                    "Отпечаток данных",
                    original["data"]["data_fingerprint"][:18],
                    mut["new_data_hash"][:18],
                ),
                ("EXP_ID", original["exp_id"][:18], mut["new_exp_id"][:18]),
            ],
        )
        body += p(
            f"В копии {escape(mut['file'])} изменён один бит байта со смещением {mut['offset']} [E1a]. Показаны первые 18 знаков каждого хеша. Смена содержимого обнаружена без изменения логического имени файла. Индексы, seed и конфигурация остались прежними. EXP_ID для изменённых данных рассчитан без обучения на повреждённой копии."
        )
    else:
        body += p(
            "В сведениях об E1a нет совпадающего результата проверки байта. По реализации хеш должен измениться, но на этой серии эффект не подтверждён."
        )
    body += h("7. Сколько стоит первый вызов?")
    rows = [(label(mode, "E4"), stats_e4(label(mode, "E4"))) for mode in MODES]
    body += table(
        "Запуск|B|Первый вызов, мс|Медиана, мс|Отношение",
        [
            [
                key,
                r["batch_size"],
                fmt(r["first_ms"], 4),
                fmt(r["median_ms"], 4),
                fmt(r["first_ms"] / r["median_ms"], 2) + "×",
            ]
            for key, vals in rows
            for r in [min(vals, key=lambda v: v["batch_size"])]
        ],
    )
    body += p(
        "Первый проход может включать ленивую инициализацию вычислительных ядер, выделение временных буферов и заполнение кешей. Вклад каждого процесса по отдельности не измерялся."
    )
    body += h("8. Совпадают ли оптимальные размеры пакета?")
    for key, vals in rows:
        low = min(vals, key=lambda x: x["median_ms"])
        fast = max(vals, key=lambda x: x["samples_per_second"])
        body += p(
            f"[{key}] Минимум медианы {fmt(low['median_ms'], 4)} мс при B = {low['batch_size']}. Максимум {fmt(fast['samples_per_second'], 0)} обр./с при B = {fast['batch_size']}. Размеры {'совпали' if low == fast else 'различаются'}."
        )
    body += p(
        "Задержка измеряет время всей группы, а пропускная способность учитывает её размер. Рост B распределяет накладные расходы между примерами, пока ограничением не становятся вычислительные ресурсы или память."
    )
    page(
        "05　/　Контрольные эксперименты · 5–8",
        "Среда, данные и производительность",
        body,
    )


def limits():
    body = h("Границы применимости выводов")
    body += p(
        "Эксперименты проведены на одной задаче и одном профиле. Доверительный интервал E2 описывает вариацию среднего при фиксированном разбиении и не включает неопределённость от выбора новой выборки. Изменение seed одновременно влияет на начальные веса и порядок данных [S0–S4]."
    )
    if len(MODES) < 3:
        body += p(
            "В доступных результатах нет полных серий "
            + ", ".join(m for m in "BC" if m not in MODES)
            + ". Для отсутствующих серий выводы о CUDA, воспроизводимости и памяти не сделаны. Пара W1/W2 проверяет только влияние двух работников на CPU."
        )
    else:
        body += p(
            "Измерения B и C относятся к одной аппаратной конфигурации. Между B и C меняется AMP. Сравнение CPU и GPU не изолирует влияние версии библиотек, драйвера и оборудования [E1a, B.E1a, C.E1a]."
        )
    if any(m["git"].get("dirty") for m in META.values()):
        body += p(
            "В манифестах зафиксированы незакоммиченные правки. Для восстановления рабочего дерева нужно сохранить исходные файлы и git.diff. Одного HEAD недостаточно, в частности для новых файлов вне индекса Git."
        )
    if (
        len({m["environment"]["torch"] for m in META.values()}) > 1
        and len({m["environment"]["lock_sha256"] for m in META.values()}) == 1
    ):
        body += p(
            "В журналах обнаружены разные сборки PyTorch при одном хеше lock. При воспроизведении следует сверять фактические версии в environment.txt каждого запуска и зафиксировать отдельные lock для CPU и GPU."
        )
    body += p(
        "Проверка R1 охватывает списки индексов и первый пакет. Полный поток входных тензоров не сохранялся. Эквивалентность возобновления внутри эпохи и перенос снимка на другое устройство не проверялись [E1a, E1b, E3a, E3b]."
    )
    for item in NOTES:
        body += p(escape(item))
    if any(m["amp"] for m in META.values()):
        body += p(
            "В режиме AMP global_step увеличивается при обработке каждого пакета. GradScaler может пропустить обновление при переполнении, а отдельного счётчика таких пропусков нет. Для C.E3a и C.E3b равенство числа пакетов само по себе не доказывает равенство фактических обновлений."
        )
    body += h("Фактические затраты по группам")
    groups = [
        ("E0", ["E0"]),
        ("E1", ["E1a", "E1b"]),
        ("E2", [key for key in HIST if key.startswith("S")]),
        ("E3", ["E3a", "E3b"]),
        ("Работники", ["W1", "W2"]),
        ("Продолжения", ["weights", "order", "moments"]),
    ]
    groups.extend(
        (f"CUDA {m}", [key for key in HIST if key.startswith(m + ".")])
        for m in MODES
        if m != "A"
    )
    costs = []
    for group, keys in groups:
        rows = []
        for key in keys:
            mark = RUN[key] / "continuation.json"
            rows.extend(
                HIST[key][read(mark)["inherited_epochs"] if mark.exists() else 0 :]
            )
        costs.append(
            (group, len(keys), len(rows), fmt(sum(r["epoch_seconds"] for r in rows), 2))
        )
    body += table("Группа|RUN_ID|Эпохи|Сумма, с", costs)
    body += h("Источники")
    body += p(
        "Методическое пособие «Инфраструктура воспроизводимых экспериментов и единый Experiment Harness», редакция 2.1, §§ 5–28. CIFAR-10, University of Toronto. Документация PyTorch по воспроизводимости. Исходные измерения — локальные журналы проекта, перечисленные в приложении."
    )
    page("06　/　Ограничения", "Область применимости результатов", body)
    keys = (
        ["E0", "E1a", "E1b"]
        + sorted(
            [k for k in HIST if k.startswith("S")], key=lambda key: META[key]["seed"]
        )
        + ["E3a", "E3b", "W1", "W2", "weights", "order", "moments", "E4"]
    )
    keys += [
        label(m, k)
        for m in MODES
        if m != "A"
        for k in ("E1a", "E1b", "E3a", "E3b", "E4")
    ]
    capacity = 18
    per_page = math.ceil(len(keys) / math.ceil(len(keys) / capacity))
    for i in range(0, len(keys), per_page):
        chunk = keys[i : i + per_page]
        body = p(
            "Обозначения в таблицах и квадратных скобках соответствуют этим каталогам runs/. Часть имени до подчёркивания равна EXP_ID. Буква перед точкой обозначает режим CUDA. Запуски W1 и W2 относятся к режиму C на CPU."
        )
        body += table("Код|RUN_ID", [(key, RUN[key].name) for key in chunk], "ids")
        body += p(
            "Источник чисел — файлы manifest.json, config.resolved.yaml, metrics.jsonl и summary.json. Для E0 использован также evaluate_last_val.json. Сопоставление параметров требует последних снимков или результатов их сравнения."
        )
        page("Приложение　/　Аудит результатов", "Реестр запусков", body)


CSS = """
@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#15334a;background:#edf2f4;font:14.2px/1.41 Arial,'Liberation Sans',sans-serif}
section{width:210mm;min-height:296.6mm;padding:13mm 16mm 18mm;position:relative;background:white;margin:20px auto;break-after:page}
section:last-child{break-after:auto}header,footer{font:bold 10.4px Arial,sans-serif;letter-spacing:1.15px;color:#527084;display:flex;justify-content:space-between}
header{border-top:4px solid #16344a;padding-top:10px}footer{position:absolute;bottom:10mm;left:16mm;right:16mm;border-top:1px solid #b7c8ce;padding-top:9px}
aside{margin-top:24px;color:#007569;font-weight:bold;font-size:12px;letter-spacing:1px;text-transform:uppercase}h1{font-size:30px;line-height:1.09;letter-spacing:-.7px;margin:9px 0 16px}
h2{font-size:17px;margin:15px 0 5px;color:#006e65}p{margin:8px 0}article>p:first-child{margin-top:0}
table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0;line-height:1.26}td,th{padding:7px;text-align:left;border-bottom:1px solid #d5e0e5}td:first-child{font-weight:bold;white-space:nowrap}th{background:#16344a;color:white}tbody tr:nth-child(even){background:#f1f6f7}
code{font:12px 'Liberation Mono',monospace;overflow-wrap:anywhere}.ids td:last-child{font:9.6px Consolas,'Liberation Mono',monospace;word-break:break-all}.ids td{padding:8px 4px;font-size:12px}
.note{padding:13px 15px;border-left:4px solid #008276;background:#e8f4f1;font-size:16px;font-weight:600;line-height:1.4;margin:10px 0}
.charts{display:flex;justify-content:space-between;margin:17px 0}svg{width:49%;font-size:12px}
@media print{body{background:white;-webkit-print-color-adjust:exact}section{margin:0}}
"""


def save():
    html = (
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Воспроизводимость экспериментов · ЛР0</title><style>'
        + CSS
        + "</style><body>"
    )
    for i, (tag, title, body) in enumerate(PAGES, 1):
        html += f"<section><header>НЕЙРОННЫЕ СЕТИ　 /　 ЛАБОРАТОРНАЯ РАБОТА 0<b>{escape(META['E0']['profile']['id'])}</b></header><aside>{tag}</aside><h1>{title}</h1><article>{body}</article><footer>EXPERIMENT HARNESS　 /　 CIFAR-10<b>{i:02}　 /　 {len(PAGES):02}</b></footer></section>"
    html += """
<script>
function fit(){
 for(let part of document.querySelectorAll('section')){
   const text=part.querySelector('article');
   const maxHeight=295*96/25.4;
   text.style.zoom='1';
   for(let scale=.99;part.offsetHeight>maxHeight+7 && scale>.6;scale-=.01)
       text.style.zoom=scale;
 }
}
window.addEventListener('load',fit);window.addEventListener('beforeprint',fit)
</script></body></html>"""
    file = (REPORTS / "Lab0_final.html").resolve()
    file.write_text(html, encoding="utf-8")
    print("HTML:", file)
    if os.name != "nt":
        return
    for base in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        if not os.getenv(base):
            continue
        for suffix in (
            "Microsoft/Edge/Application/msedge.exe",
            "Google/Chrome/Application/chrome.exe",
        ):
            browser = Path(os.environ[base]) / suffix
            if browser.is_file():
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as loc:
                    pdf = Path(loc) / "report.pdf"
                    command = [
                        str(browser),
                        "--headless",
                        "--disable-gpu",
                        "--no-pdf-header-footer",
                        "--no-first-run",
                        "--user-data-dir=" + loc,
                        "--print-to-pdf=" + str(pdf),
                        file.as_uri(),
                    ]
                    try:
                        subprocess.run(
                            command, check=True, timeout=60, capture_output=True
                        )
                        if pdf.is_file():
                            shutil.copyfile(pdf, file.with_suffix(".pdf"))
                            print("PDF:", file.with_suffix(".pdf"))
                            return
                    except (OSError, subprocess.SubprocessError):
                        continue
    print("To save as PDF, open the HTML file and press Ctrl+P.")


def pack_results():
    target = Path("lab0_results.zip")
    names = (
        "manifest.json",
        "config.resolved.yaml",
        "summary.json",
        "metrics.jsonl",
        "continuation.json",
        "evaluate_last_val.json",
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in RUN.values():
            for name in names:
                file = folder / name
                if file.is_file():
                    archive.write(file)
        for mode in MODES:
            archive.write(REPORTS / f"series_{mode}.json")
        payload = {"runs": {k: v.name for k, v in RUN.items()}, "comparisons": COMP}
        archive.writestr(
            "reports/verified_comparisons.json",
            json.dumps(payload, ensure_ascii=False, indent=2),
        )
    print("ZIP:", target.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack",
        action="store_true",
        help="Дополнительно сохранить журналы и сравнения в lab0_results.zip",
    )
    args = parser.parse_args()
    add_runs()
    series_results()
    file = REPORTS / "verified_comparisons.json"
    if file.exists():
        verified = read(file)
        if verified["runs"] == {k: v.name for k, v in RUN.items()}:
            for key, current in COMP.items():
                previous = verified["comparisons"].get(key, {})
                if key == "mutation":
                    if not current:
                        COMP[key] = previous
                elif current["delta_theta"] is None and all(
                    previous.get(k) == v
                    for k, v in current.items()
                    if k != "delta_theta"
                ):
                    current["delta_theta"] = previous.get("delta_theta")
    if args.pack:
        pack_results()
    setup()
    baseline()
    comparisons()
    speed()
    levels()
    questions()
    limits()
    save()


if __name__ == "__main__":
    main()
