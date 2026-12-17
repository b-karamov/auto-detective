"""Проверки разделения, весов и принятых решений без GPU."""
import json
from common import FINAL, RK1, load
from retrain.choice_metrics import S, D, E, info, controls, scores, games, summary
from retrain.moves import key, compatible, legal_moves, request, state, LETTERS
from retrain.teach import observe


def verify_game(split, mode):
    records = {r["id"]:r for r in load(E/split/(mode+"_moves.jsonl"))}
    used = set()
    for game in games(split,mode):
        track = []
        for step in game["track"]+[None]:
            uid = key(track)
            row = records[uid]
            action = row["selected"]
            assert (step or {"id":game["final_id"]})["id"] == uid
            if uid not in used:
                p = state(track)
                phase, options = legal_moves(track,p)
                assert phase == row["phase"]
                assert row["prompt"] == request(track,p,options)
                prob = row["values"]
                assert len(prob)==len(options) and abs(sum(prob)-1)<1e-4
                assert row["allowed"] == compatible(options)
                i = max(compatible(options),key=prob.__getitem__)
                assert row["corrected"] == (i != prob.index(max(prob)))
                assert LETTERS[i] == row["choice"] and action == options[i]
                used.add(uid)
            if step:
                assert all(step[k]==v for k,v in action.items())
                assert step["yes"] == observe(action,game["part"],game["cause"])
                track.append(step)
            else:
                assert action["kind"]=="ответ" and game["guess"]==action["topic"]
    assert used==set(records)


def verify_live():
    cases = {r["id"]:r for r in load(FINAL/"evaluation/key.jsonl")}
    rows = load(E/"live.jsonl")
    assert len(rows)==len(cases)==24 and {r["id"] for r in rows}==set(cases)
    for game in rows:
        history = game["history"]
        assert len(history)<=15 and len(game["steps"])==len(history)+1
        track = []
        for i,step in enumerate(game["steps"]):
            phase, options = legal_moves(track,state(track))
            assert step["policy"]=="qwen" and len(options)==len(step["ranking"])
            selected, = [r for r in step["ranking"] if r.get("selected")]
            assert abs(sum(r["probability"] for r in step["ranking"])-1)<1e-4
            assert options[LETTERS.index(selected["letter"])]==step["intent"]
            allowed = compatible(options)
            for k, item in enumerate(step["ranking"]):
                assert item["letter"] == LETTERS[k] and item["allowed"] == (k in allowed)
                assert all(item[name] == value for name,value in options[k].items())
                assert 0 <= item["probability"] <= 1
            best = max(allowed, key=lambda k: step["ranking"][k]["probability"])
            assert selected["letter"] == LETTERS[best]
            if i<len(history):
                q,yes=history[i]
                assert q.endswith("?") and isinstance(yes,bool)
                track.append(dict(step["intent"],yes=yes))
            else:
                assert step["intent"]["kind"]=="ответ"
                assert game["guess"].casefold()==step["intent"]["topic"].casefold()
        judge=game["judge"]
        assert judge["id"] == game["id"]
        assert judge["reason"] and (judge["hit"] or not judge["mechanism"])
    print("Партии с вопросами",len(rows),sum(g["judge"]["mechanism"] for g in rows))


def verify():
    controls("dpo")
    deploy=json.loads((FINAL/"agent/deployment.json").read_text())
    for directory in (S,D):
        print("Параметры",directory,info(directory)["best_step"])
    split_parts = json.loads((RK1/"training/manifest.json").read_text())["splits"]
    parts = [p for split in split_parts.values() for p in split["parts"]]
    assert len(parts)==len(set(parts))==267
    for mode in ("base","sft","dpo"):
        assert len(scores(mode))==320
        for split in ("val","test"):
            assert set(r["part"] for r in games(split,mode))==set(split_parts[split]["parts"])
            verify_game(split,mode)
    for split in ("val","test"):
        print(split,summary(split,["first","search","teacher","base","sft","dpo"]))
    valid = summary("val",["sft","dpo"])
    chosen = max(zip(valid,["sft","dpo"]),key=lambda pair:(pair[0]["Точно"],-pair[0]["Вопросов"],pair[1]=="dpo"))[1]
    assert chosen==deploy["mode"]
    if (E/"live.jsonl").exists():
        verify_live()


if __name__=="__main__":
    verify()
