"""Графики, загрузка журналов и воспроизведение обучения для ноутбуков."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from IPython.display import HTML, display

from common import ROOT, RK1, RK2, FINAL, load
from retrain.review import scoring

sft = RK1 / "training"
dpo = RK2 / "training"
game = FINAL / "evaluation"
tasks = {"ask": "Вопрос", "guess": "Гипотеза", "hard": "Сложный финал"}
teal, ink, orange = "#006E65", "#19363D", "#B45124"
plt.rcParams.update({
    "figure.figsize": (8.4, 3.2), "figure.dpi": 120, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": False, "axes.titleweight": "bold", "axes.titlecolor": ink,
    "axes.titlepad": 14, "axes.axisbelow": True, "grid.alpha": .18,
    "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink
})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(rows, index=False):
    df = pd.DataFrame(rows)
    display(HTML(df.to_html(index=index, border=0, justify="left", escape=True,
                            float_format=lambda x: f"{x:.3f}".rstrip("0").rstrip("."))))


def show():
    plt.tight_layout()
    plt.show()


def bars(values, title, label, maximum=None):
    series = pd.Series(values)
    ax = series.plot.barh(color=teal, figsize=(8.4, 1.15 + len(series) * .44), width=.62)
    ax.invert_yaxis()
    ax.bar_label(ax.containers[0], padding=5, color=ink, fontweight="bold")
    ax.set(title=title, xlabel=label, xlim=(0, (maximum or series.max()) * 1.12))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="x")
    show()


def profiles(records):
    labels = {"context": "Вопрос с контекстом", "first": "Первый вопрос",
              "one": "Один кандидат", "confirmed": "Подтверждение",
              "conflict": "Конкурирующие версии", "uncertain": "Вероятная причина",
              "exclude": "Исключение", "empty": "Причина неизвестна"}
    counts = Counter(labels[r["profile"]] for r in records)
    bars(dict(counts.most_common()), "Что отрабатывает модель", "Число примеров")


def run_summary(folders):
    rows = []
    for name, folder in folders.items():
        run = read(folder / "run.json")
        if run["beta"]:
            assert run["ref_unchanged"]
        rows.append({"Запуск": name, "Примеров": run["n"],
                     "Шагов": load(folder / "history.jsonl")[-1]["step"],
                     "Темп обучения": f'{run["options"]["learning_rate"]:.2g}',
                     "Время, с": round(run["metrics"]["train_runtime"]),
                     "Средние потери": round(run["metrics"]["train_loss"], 4)})
    table(rows)


def workspace(stage):
    """Изолируем новый запуск от весов и оценок, приложенных к работе."""
    dest = Path(tempfile.mkdtemp(prefix="detective-"))
    inputs = [ROOT / f for f in ("common.py", "train.py", "retrain/__init__.py",
                                 "retrain/training.py", "retrain/contract.py")]
    inputs += [sft / "val.jsonl", sft / "benchmark.jsonl"]
    if stage == "sft":
        inputs += [sft / "dataset.jsonl", dpo / "prompts.jsonl"]
    elif stage == "dpo":
        inputs += [dpo / "clarity/preferences.jsonl", *sorted((sft / "adapter").glob("adapter_*"))]
    else:
        raise ValueError(stage)
    for path in inputs:
        target = dest / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return dest


def run(folder, step):
    subprocess.run([sys.executable, "-u", "-m", "retrain.training", step], cwd=folder, check=True)


def curves(folder):
    log = pd.DataFrame(load(folder / "history.jsonl")).dropna(subset=["loss"])
    trajectory = load(folder / "trajectory.jsonl")
    panel = [(r["id"], r["group"]) for r in trajectory[0]["items"]]
    assert Counter(g for _, g in panel) == dict.fromkeys(tasks, 32)
    assert {i for i, _ in panel} <= {r["id"] for r in load(sft / "val.jsonl")}
    assert all([(r["id"], r["group"]) for r in t["items"]] == panel for t in trajectory)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.7))
    left.plot(log.step, log.loss, lw=1, alpha=.34, color=teal)
    left.plot(log.step, log.loss.rolling(7, min_periods=1).mean(), color=teal,
              lw=2, label="Среднее за 7 записей")
    if folder == sft:
        left.set_yscale("log")
        left.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    left.set(title="Потери при обучении", xlabel="Шаг оптимизатора")
    left.legend(frameon=False, fontsize=9)
    for (key, label), color, marker, size in zip(tasks.items(), [teal, ink, orange], ["o","s","^"], [9,5,6]):
        right.plot([t["step"] for t in trajectory], [t["correct"][key] for t in trajectory],
                   lw=2, color=color, marker=marker, ms=size, mec="white", mew=.55, label=label)
    right.set(title="Валидация · верно из 32", ylim=(0, 35), yticks=range(0, 33, 8),
              xlabel="Шаг оптимизатора")
    right.legend(frameon=False, fontsize=9, loc="lower right")
    for ax in (left, right):
        ax.grid(axis="y")
    show()


def rewards(folder):
    log = pd.DataFrame(load(folder / "history.jsonl")).dropna(subset=["loss"])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.25))
    for ax, key, label in zip(axes, ["rewards/margins", "rewards/accuracies"],
                              ["Разрыв наград", "Доля верно ранжированных пар"]):
        ax.plot(log.step, log[key].rolling(10, min_periods=3).mean(), color=teal, lw=2)
        ax.set(title=label, xlabel="Шаг оптимизатора")
        ax.grid(axis="y")
    axes[0].axhline(0, color=ink, lw=.8)
    axes[1].set_ylim(-.05, 1.06)
    show()


def compare(inputs, outputs):
    """Сверяем ответы попарно на одинаковых входах."""
    results = {}
    counts = {}
    for name, path in outputs.items():
        rows = []
        for ref, answer in zip(inputs, load(path), strict=True):
            task = "hard" if ref["profile"] == "challenge" else ref["task"]
            rows.append(dict(**scoring(ref, answer), group=task))
        assert Counter(r["group"] for r in rows) == dict.fromkeys(tasks, 80)
        results[name] = rows
        counts[name] = {label: sum(r["ok"] for r in rows if r["group"] == key)
                        for key, label in tasks.items()}
    df = pd.DataFrame(counts)
    ax = df.plot.barh(width=.7, color=[ink, teal], figsize=(8.6, 3.35))
    ax.invert_yaxis()
    for part in ax.containers:
        ax.bar_label(part, padding=4, color=ink)
    ax.set(title="Тест · верно из 80 в каждой задаче", xlim=(0, 90))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.grid(axis="x")
    show()
    return results


def changes(results):
    left, right = results.values()
    labels = {(False, True): "Исправлено", (True, False): "Новая ошибка",
              (True, True): "Оба верны", (False, False): "Оба ошиблись"}
    tally = Counter(labels[l["ok"], r["ok"]] for l, r in zip(left, right, strict=True))
    table([{"Оба верны": tally["Оба верны"], "Исправлено": tally["Исправлено"],
            "Новых ошибок": tally["Новая ошибка"], "Оба ошиблись": tally["Оба ошиблись"]}])
    rows = []
    for outcome in [(False, True), (True, False)]:
        l, r = next((l, r) for l, r in zip(left, right) if (l["ok"], r["ok"]) == outcome)
        rows.append({"Результат": labels[outcome], "До": l["output"], "После": r["output"]})
    table(rows)


def duration(parties):
    turns = range(1, 16)
    wins = [int((parties.Точно & (parties.Вопросов <= i)).sum()) for i in turns]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.65))
    left.step(turns, wins, where="post", color=teal, lw=2.4)
    left.scatter(turns, wins, color=teal)
    left.set(title="Точные догадки к ходу", xlabel="Получено ответов", ylim=(0,25), yticks=range(0,25,4))
    bottom = None
    for status, color, label in [(True,teal,"Точно"), (False,orange,"Промах")]:
        counts = parties.loc[parties.Точно == status, "Вопросов"].value_counts().reindex(turns, fill_value=0)
        right.bar(turns, counts, bottom=bottom, label=label, color=color)
        bottom = counts
    right.set(title="Длительность партий", xlabel="Вопросов", ylabel="Число партий")
    right.legend(frameon=False, loc="upper left")
    right.yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (left, right):
        ax.grid(axis="y")
        ax.set_xticks(range(1, 16, 2))
    show()


def route(history, plan):
    from retrain.trace import describe
    rows = []
    for i in range(len(history)+1):
        _, _, weights, _ = plan(tuple(a for _, a in history[:i]))
        rows.append({"Ход": i, "Лидер": max(weights, key=weights.get),
                     "Вес": max(weights.values()), "Биты": describe(weights)["entropy"]})
    data = pd.DataFrame(rows).set_index("Ход")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for ax, key, title, color in zip(axes, ["Биты","Вес"], ["Энтропия, бит","Вес ведущего узла"], [ink,teal]):
        ax.plot(data.index, data[key], marker="o", color=color, lw=2.5)
        ax.set(title=title, xlabel="Ответ игрока", xticks=data.index)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
    show()
    return data
