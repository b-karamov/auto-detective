"""Имитация ходов и предпочтения по ожидаемому снижению неопределённости."""
from collections import Counter, defaultdict
from common import SEED, RK1, json, random, save, load
from retrain.moves import SFT, DPO, key, moves, request, state, LETTERS
from retrain.search import PARTS, PRIOR, YES, entropy, CAP


def teacher(track, p, a):
    """Только для разметки. Учитель не видит загаданную поломку."""
    n = len(track)
    if a["kind"] == "узел":
        if n < 4:
            return -0.5
        if n >= 11 or a["yes_rate"] >= .5:
            return 1.1
        return entropy(a["yes_rate"])
    if a["kind"] == "дефект":
        return 1. - .04 * PRIOR[max(p, key=p.get)].index(a["tag"])
    if a["kind"] == "ответ":
        return {"да": 1.5, "нет": -1., "не проверено": .5, "без причины": 0.}[a["mark"]] - (
            .01 * PRIOR[max(p, key=p.get)].index(a["tag"]) if a["tag"] else 0.)
    return entropy(a["yes_rate"]) - sum(v * entropy(YES[a["tag"]][k]) for k, v in p.items())


def observe(a, part, cause):
    if a["kind"] == "узел":
        return a["tag"] == part
    if a["kind"] == "дефект":
        return a["tag"] == cause
    return a["tag"] in PARTS[part][1]


def examples(part, cause, rng, explore):
    track = []
    for _ in range(CAP+1):
        p = state(track)
        phase, actions = moves(track, p)
        scores = [round(teacher(track, p, a), 6) for a in actions]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        i = order[0]
        prompt = request(track, p, actions)
        yield dict(id=key(track), phase=phase, prompt=prompt, count=len(actions),
                   target=LETTERS[i], utility=scores, turn=len(track)+1)
        if explore and rng.random() < .32 and phase != "финал":
            options = [j for j in order[1:] if actions[j]["kind"] != "ответ"]
            if options:
                i = rng.choice(options)
        a = actions[i]
        if a["kind"] == "ответ":
            break
        track.append(dict(a, yes=observe(a, part, cause)))


def review(pairs):
    """Исключаем спорные пары из слепой контрольной выборки судьи."""
    save(DPO/"candidate_pairs.jsonl", pairs)
    blind = {r["id"]:r for r in load(DPO/"blind.jsonl")}
    labels = {r["id"]:r["best"] for r in load(DPO/"judge.jsonl")}
    by_id = {r["id"]:r for r in pairs}
    assert labels.keys() == blind.keys() <= by_id.keys()
    for uid, item in blind.items():
        row = by_id[uid]
        assert item["prompt"] == row["prompt"]
        assert set(item["options"]) == {row["chosen"], row["rejected"]}
        assert labels[uid] in item["options"] + ["tie"]
    accepted = [r for r in pairs if labels.get(r["id"], r["chosen"]) == r["chosen"]]
    save(DPO/"pairs.jsonl", accepted)
    print("DPO", len(accepted))


def build():
    rng = random.Random(SEED)
    parts = json.loads((RK1/"training/manifest.json").read_text())["splits"]
    seen, texts = set(), set()
    for split in ("train", "val", "test"):
        pool = defaultdict(list)
        games = [(part, cause) for part in parts[split]["parts"] for cause in PRIOR[part]]
        rng.shuffle(games)
        for rep in range(3):
            for part, cause in games:
                for r in examples(part, cause, rng, rep > 0):
                    if r["id"] in seen or r["prompt"] in texts:
                        continue
                    seen.add(r["id"])
                    texts.add(r["prompt"])
                    pool[r["phase"]].append(r)
        rows, pairs = [], []
        for phase, group in pool.items():
            rng.shuffle(group)
            if split == "train":
                want = {"поиск": 260, "причина": 60, "финал": 100}[phase]
                eligible = [r for r in group if max(r["utility"])-min(r["utility"])>.12][:want]
                ids = {x["id"] for x in eligible}
                for r in eligible:
                    options = [i for i,v in enumerate(r["utility"]) if max(r["utility"])-v>.12]
                    pairs.append(dict(r, chosen=r["target"], rejected=LETTERS[rng.choice(options)]))
                group = [r for r in group if r["id"] not in ids]
                limit = {"поиск": 2800, "причина": 600, "финал": 1000}[phase]
            else:
                limit = {"поиск": 180, "причина": 50, "финал": 90}[phase]
            rows.extend(group[:limit])
        rng.shuffle(rows)
        print(split, len(games), len(rows), Counter(r["phase"] for r in rows), Counter(r["target"] for r in rows))
        save(SFT/(split+".jsonl"), rows)
        if split == "train":
            rng.shuffle(pairs)
            review(pairs)


if __name__ == "__main__":
    build()
