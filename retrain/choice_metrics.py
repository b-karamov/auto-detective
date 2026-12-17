"""Проверка журналов и расчёт качества выбора действия без запуска модели."""
from statistics import mean
from common import load, RK1, RK2, FINAL, json

S = RK1/"decisions"
D = RK2/"decisions"
E = FINAL/"evaluation/decisions"


def info(folder):
    run = json.loads((folder/"run.json").read_text())
    assert run["steps"] == len(load(folder/"history.jsonl"))
    assert run["best_step"] > 0
    return run


def controls(stage):
    files = [S/f"{name}.jsonl" for name in ("train", "val", "test")]
    if stage == "dpo":
        files.append(D/"candidate_pairs.jsonl")
    rows = [r for f in files for r in load(f)]
    assert len({r["prompt"] for r in rows}) == len({r["id"] for r in rows}) == len(rows)
    assert all(2 <= r["count"] <= 4 and len(r["utility"]) == r["count"] and
               r["utility"]["ABCD".index(r["target"])] == max(r["utility"]) for r in rows)
    if stage == "dpo":
        pairs = load(D/"pairs.jsonl")
        votes = {r["id"]:r["best"] for r in load(D/"judge.jsonl")}
        assert len(votes) == 60 and len(pairs) == 416
        assert [r for r in load(files[-1]) if votes.get(r["id"],r["chosen"]) == r["chosen"]] == pairs
        assert all(r["chosen"] != r["rejected"] for r in pairs)


def scores(stage):
    labels = load(S/"test.jsonl")
    path = (D if stage == "dpo" else S)/(stage+"_predictions.jsonl")
    pred = {r["id"]: r for r in load(path)}
    assert len(pred)==len(labels)
    result = []
    for r in labels:
        o = pred[r["id"]]
        values = o["probs"]
        assert abs(sum(values)-1)<1e-4 and "ABCD"[values.index(max(values))]==o["choice"]
        gap = max(r["utility"])-r["utility"]["ABCD".index(o["choice"])]
        assert abs(gap-o["gap"]) < 1e-5
        result.append(dict(r, choice=o["choice"], gap=gap, ok=o["choice"]==r["target"]))
    return result


def compare(stages):
    rows = []
    for stage in stages:
        results = scores(stage)
        counts = {k:sum(r["ok"] for r in results if r["phase"]==k) for k in ("поиск","причина","финал")}
        rows.append({"Модель":stage.upper(), **counts, "Всего":sum(counts.values()),
                     "Совпадение, %": round(100*sum(counts.values())/len(results),1),
                     "Потеря полезности":round(mean(r["gap"] for r in results),4)})
    return rows


def games(split, mode):
    rows = load(E/split/(mode+".jsonl"))
    assert len(rows)==len({(r["part"],r["cause"]) for r in rows})
    assert all(0<r["n"]<=15 and r["n"]==len(r["track"]) for r in rows)
    assert all(r["exact"]==(r["guess"].casefold()==r["expected"].casefold()) for r in rows)
    return rows


def summary(split, modes):
    labels = {"search":"Алгоритм", "teacher":"Учитель", "first":"Первая буква",
              "base":"Qwen", "sft":"Qwen + SFT", "dpo":"Qwen + DPO"}
    result = []
    keys = None
    for name in modes:
        rows = games(split,name)
        expected = [r["expected"] for r in rows]
        if keys is None:
            keys = expected
        assert expected==keys
        result.append({"Стратегия":labels[name], "Игр":len(rows), "Узел":sum(r["hit"] for r in rows),
                       "Точно":sum(r["exact"] for r in rows), "Вопросов":round(mean(r["n"] for r in rows),2)})
    return result


def learning(folder):
    import pandas as pd
    import matplotlib.pyplot as plt
    from retrain import notebook as nb
    meta = info(folder)
    log = pd.DataFrame(load(folder/"history.jsonl"))
    val = pd.DataFrame(load(folder/"validation.jsonl"))
    fig, axes = plt.subplots(1,3,figsize=(11,3.55))
    a,b,c = axes
    a.plot(log.step,log.loss,color=nb.teal,alpha=.24)
    a.plot(log.step,log.loss.rolling(12,min_periods=1).mean(),color=nb.teal)
    a.set_title("Потери · обучение")
    b.plot(val.step,100*val.acc,"o-",color=nb.ink)
    b.set_title("Совпадение с учителем, %")
    c.plot(val.step,val.regret,"o-",color=nb.teal)
    c.set_title("Потеря полезности")
    for ax in axes:
        ax.grid(axis="y")
        ax.axvline(meta["best_step"],color=nb.orange,ls="--",lw=1.2)
        ax.set_xlabel("Шаг")
        ax.set_ylim(bottom=0)
    nb.show()


def text_control():
    """Проверяем формальную метрику генерации на пяти фиксированных шаблонах."""
    import re
    from retrain.review import scoring
    templates = {"узел": "Загаданный узел — ", "место": "Деталь находится ",
                 "функция": "Этот узел должен ", "дефект": "Причина поломки — "}

    def pick(line):
        entries = [item.rsplit(" [", 1) for item in line.split(": ",1)[1].split(" | ") if " [" in item]
        return next((name for status in ("да]", "вероятно]") for name, flag in entries if flag==status), "")

    def format_text(prompt):
        lines = prompt[0]["content"].splitlines()
        if lines[-1].startswith("Новая тема"):
            kind, topic = re.fullmatch(r"Новая тема \((.*?)\): (.*)\.", lines[-1]).groups()
            prep = "со " if re.match("^[сз][^аеёиоуыэюя]",topic) else "с "
            return templates.get(kind, "Связана ли деталь "+prep) + topic + "?"
        return " — ".join(filter(None, map(pick, lines[1:])))

    rows = load(RK1/"training/benchmark.jsonl")
    passed = sum(scoring(r, dict(id=r["id"], prompt=r["prompt"], responses=[format_text(r["prompt"])]))["ok"]
                 for r in rows)
    return passed, len(rows)
