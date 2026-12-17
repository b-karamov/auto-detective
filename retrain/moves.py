"""Представление состояния игры и допустимых действий для Qwen."""
import hashlib
import random
from common import RK1, RK2, SEED, compact
from retrain import search as base
from retrain.features import PARTS, PRIOR, DEFECTS
from retrain.probability import distribution

SFT = RK1 / "decisions"
DPO = RK2 / "decisions"
LETTERS = "ABCD"


def state(track):
    p = base.plan(())[2].copy()
    for i, t in enumerate(track):
        if t["kind"] == "узел":
            if t["yes"]:
                p = {t["tag"]: 1.}
            else:
                p = distribution({k: w for k, w in p.items() if k != t["tag"]})
        elif t["kind"] != "дефект":
            p = base.posterior(p, t["tag"], t["yes"])
        if i == 5 and len(p) > 1 and all(x["kind"] != "дефект" for x in track[:6]):
            p = base.smooth(p, [x for x in track[:6] if x["kind"] != "узел"])
    return p


def key(track):
    # По этому ключу связываются ходы с одной историей ответов.
    return hashlib.sha256(compact([(s["kind"], s["tag"], s["yes"]) for s in track]).encode()).hexdigest()[:16]


def moves(track, p):
    """Отбираем доступные вопросы и версии. Порядок задаётся независимо от метки учителя."""
    n = len(track)
    seen = {t["tag"] for t in track}
    leader = max(p, key=p.get)
    checks = {s["tag"]: s["yes"] for s in track if s["kind"] == "дефект"}
    confirmed = len(p) == 1
    actions = []
    if not confirmed and n < 13 and not checks:
        features = base.choices(p, seen)
        for f in features:
            tag = f["tag"]
            y = sum(w * base.YES[tag][k] for k, w in p.items())
            noise = sum(w * min(base.YES[tag][k], 1-base.YES[tag][k]) for k, w in p.items())
            actions.append(dict(kind=f["kind"], tag=tag, topic=f["topic"], yes_rate=y, noise=noise))
        actions.append(dict(kind="узел", topic=leader, tag=leader, yes_rate=p[leader], noise=0.))
        phase = "поиск"
    else:
        codes = PRIOR[leader]
        remaining = [c for c in codes if c not in checks]
        if n < base.CAP and not any(checks.values()) and len(remaining) > 1:
            for c in remaining[:2]:
                actions.append(dict(kind="дефект", tag=c, topic=DEFECTS[c]))
        def hypothesis(code):
            title = leader + (" — " + DEFECTS[code] if code else "")
            mark = "без причины" if not code else (
                "да" if checks.get(code) else "нет" if code in checks else "не проверено")
            return dict(kind="ответ", tag=code, topic=title, mark=mark)
        versions = [c for c in codes if checks.get(c)] + remaining + [None] + [c for c in codes if checks.get(c) is False]
        actions += [hypothesis(c) for c in versions[:4-len(actions)]]
        phase = "причина" if any(a["kind"] == "дефект" for a in actions) else "финал"
    random.Random(SEED + int(key(track), 16)).shuffle(actions)
    return phase, actions


def request(track, p, actions):
    """Отправляем модели только наблюдаемое состояние и варианты без оценок учителя."""
    lines = ["Автодетектив. Выбери ход одной буквой. Разделяй версии, учитывай шум. Если причина ясна, отвечай."]
    if track:
        lines.append("История: " + ", ".join(t["topic"] + (" +" if t["yes"] else " −") for t in track[-3:]))
    if any(a["kind"] == "ответ" for a in actions):
        lines.append("Узел: " + max(p, key=p.get) + ". Осталось вопросов: " + str(base.CAP-len(track)))
    else:
        lines.append("Ход " + str(len(track)+1) + ". Доля да / шум, %:")
    for letter, a in zip(LETTERS, actions):
        title = a["kind"] + " " + a["topic"]
        if "yes_rate" in a:
            title += f' {100*a["yes_rate"]:.0f}/{100*a["noise"]:.0f}'
        elif "mark" in a:
            title += " [" + a["mark"] + "]"
        lines.append(letter + " " + title)
    return "\n".join(lines)


def legal_moves(track, p):
    """В партии разрешаем проверять конкретный узел, когда для этого достаточно улик."""
    phase, options = moves(track,p)
    n = len(track)
    if phase == "поиск" and (n < 4 or (n < 11 and max(p.values()) < .20)):
        options = [a for a in options if a["kind"] != "узел"]
    return phase, options


def compatible(options):
    """Исключаем только финалы, противоречащие прямому ответу о причине."""
    yes = any(a.get("mark") == "да" for a in options)
    allowed = {"да", "без причины"} if yes else {"не проверено", "без причины"}
    return [i for i,a in enumerate(options) if a["kind"] != "ответ" or a["mark"] in allowed]
