"""Одинаковые поломки для всех стратегий, ответы даёт симулятор каталога."""
import argparse
import json
from statistics import mean
from common import FINAL, RK1, save
from retrain.features import PRIOR, DEFECTS
from retrain.moves import state, compatible, legal_moves, request, key, LETTERS
from retrain.teach import teacher, observe
from retrain.router import plan
from retrain.search import CAP, brief
from retrain.contract import summary_name

OUT = FINAL / "evaluation/decisions"


def scenarios(split):
    parts = json.loads((RK1/"training/manifest.json").read_text())["splits"][split]["parts"]
    return [(part,cause) for part in parts for cause in PRIOR[part]]


def prepare(track):
    p = state(track)
    phase, options = legal_moves(track,p)
    record = dict(prompt=request(track,p,options),count=len(options))
    return p, phase, options, record


def simulate(split, mode, player=None):
    cases = scenarios(split)
    active = {i:[] for i in range(len(cases))}
    games, records = [], {}
    for turn in range(CAP+1):
        pool = {}
        for track in active.values():
            uid = key(track)
            if uid not in pool:
                pool[uid] = prepare(track)
        if player:
            probs = player.predict([v[3] for v in pool.values()])
        for j,(uid, (p, phase, opts, rec)) in enumerate(pool.items()):
            if player:
                values = probs[j]
            elif mode == "teacher":
                sample = next(track for track in active.values() if key(track)==uid)
                values = [teacher(sample,p,a) for a in opts]
            elif mode == "first":
                values = [1.] + [0.]*(len(opts)-1)
            else:
                raise ValueError(mode)
            allowed = compatible(opts)
            ind = max(allowed, key=values.__getitem__)
            records[uid] = dict(id=uid, phase=phase, prompt=rec["prompt"], values=values,
                                choice=LETTERS[ind], selected=opts[ind], allowed=allowed,
                                corrected=ind!=values.index(max(values)))
        for i, track in list(active.items()):
            part, cause = cases[i]
            uid = key(track)
            selected = records[uid]["selected"]
            if selected["kind"] == "ответ":
                guess = selected["topic"]
                games.append(result(part,cause,guess,track,uid))
                del active[i]
            else:
                assert turn<CAP
                track.append(dict(selected, id=uid, yes=observe(selected,part,cause)))
        print(mode, turn, "состояний", len(pool), "осталось игр", len(active), flush=True)
        if not active:
            break
    assert not active and len(games)==len(cases)
    save(OUT/split/(mode+"_moves.jsonl"), records.values())
    return games


def result(part,cause,guess,track,uid):
    expected = part + " — " + DEFECTS[cause]
    return dict(part=part, cause=cause, expected=expected, guess=guess,
                hit=guess.split(" — ")[0].casefold()==part.casefold(), exact=guess.casefold()==expected.casefold(),
                n=len(track), final_id=uid, track=track)


def reference(split):
    """Поиск без обученного выбора, текст финала собирается по состоянию."""
    games = []
    for part, cause in scenarios(split):
        track = []
        while True:
            step, _, p, _ = plan(tuple(s["yes"] for s in track))
            if step is None:
                title = summary_name(*brief(p,track))
                games.append(result(part, cause, title, track, key(track)))
                break
            track.append(dict(step, yes=observe(step,part,cause)))
    return games


def run(split, mode):
    if mode == "search":
        games = reference(split)
    else:
        player = None
        if mode in ("base","sft","dpo"):
            from retrain.player import Player
            player = Player(mode, writer=False)
        games = simulate(split, mode, player)
    save(OUT/split/(mode+".jsonl"),sorted(games,key=lambda x:(x["part"],x["cause"])))
    print("ИТОГ",split,mode,len(games),sum(r["hit"] for r in games),sum(r["exact"] for r in games),
          round(mean(r["n"] for r in games),3),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split",choices=["val","test"])
    cli.add_argument("modes",nargs="+",choices=["search","teacher","first","base","sft","dpo"])
    args = cli.parse_args()
    for name in args.modes:
        run(args.split,name)
