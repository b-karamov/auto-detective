"""Выбираем адаптер на валидации. После фиксации запускаем отдельный тест."""
import json
from common import FINAL
from retrain.arena import run
from retrain.choice_metrics import games, summary


def choose():
    validation = {}
    for mode in ("sft","dpo"):
        rows = games("val",mode)
        validation[mode] = [sum(r["exact"] for r in rows), sum(r["n"] for r in rows)]
    selected = max(validation,key=lambda m:(validation[m][0],-validation[m][1],m=="dpo"))
    path = FINAL/"agent/deployment.json"
    data = dict(mode=selected, validation=validation)
    path.write_text(json.dumps(data,indent=2))
    print("Выбран адаптер",data,flush=True)
    return data


if __name__ == "__main__":
    for split in ("val","test"):
        for name in ("search","teacher","first","base","sft","dpo"):
            run(split,name)
        if split=="val":
            choose()
        print(summary(split,("first","search","teacher","base","sft","dpo")))
