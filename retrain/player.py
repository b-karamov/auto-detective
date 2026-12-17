"""Выбор и формулировка хода с двумя адаптерами одной Qwen3."""
from contextlib import contextmanager
import time

from common import RK2, SEED
from retrain.moves import SFT, DPO, LETTERS, compatible, legal_moves, request, state
from retrain.language import Screened
from retrain.search import wording, choices as feature_choices, entropy
from retrain.trace import describe


class Player:
    def __init__(self, mode="dpo", writer=True):
        from local_model import Local
        from retrain.choice_model import Policy
        from mlx.utils import tree_flatten
        from mlx import core as mx
        self.mode = mode
        self.local = Local()
        self.writer = writer
        self.projections = [(b.self_attn, name) for b in self.local.m.model.layers[-12:]
                            for name in ("q_proj", "v_proj", "o_proj")]
        initial = self.snapshot()
        self.policy = Policy(self.local)
        if mode != "base":
            folder = {"sft":SFT, "dpo":DPO}[mode]
            adapter = folder/"adapter.safetensors"
            weights = mx.load(str(adapter))
            shape = lambda arrays: {k:v.shape for k,v in arrays.items()}
            assert shape(weights) == shape(dict(tree_flatten(self.policy.trainable_parameters())))
            self.policy.load_weights(list(weights.items()), strict=False)
        self.policy.eval()
        self.decision = self.snapshot()
        if writer:
            self.restore(initial)
            self.local.use(RK2/"training/mps/clear/adapter")

    def snapshot(self):
        return [getattr(layer, name) for layer, name in self.projections]

    def restore(self, values):
        for (layer, name), value in zip(self.projections, values, strict=True):
            setattr(layer, name, value)

    @contextmanager
    def choosing(self):
        saved = self.snapshot()
        self.restore(self.decision)
        try:
            yield
        finally:
            self.restore(saved)

    def predict(self, records):
        from mlx import core as mx
        from retrain.choice_model import batches, prefix
        result = [None]*len(records)
        with self.choosing():
            for idx, last, ids in batches(self.local,records):
                x = prefix(self.local.m.model, ids)
                scores = self.policy(x,last,mx.array([records[i]["count"] for i in idx]))
                for i, probs in zip(idx, mx.softmax(scores,axis=-1).tolist()):
                    result[i] = probs[:records[i]["count"]]
        return result

    def seed(self, seed):
        from mlx import core as mx
        mx.random.seed(seed)

    def play(self, history, logs):
        start = time.monotonic()
        self.seed(SEED+len(history))
        track = [dict(log["intent"], yes=yes) for log, (_,yes) in zip(logs,history,strict=True)]
        p = state(track)
        phase, options = legal_moves(track,p)
        prompt = request(track,p,options)
        probs, = self.predict([dict(prompt=prompt,count=len(options))])
        allowed = compatible(options)
        gains = {f["tag"]:f["bits"] for f in feature_choices(p,{t["tag"] for t in track})} if phase=="поиск" else {}
        choices = [dict(a, letter=LETTERS[i], probability=probs[i], allowed=i in allowed,
                        bits=entropy(a["yes_rate"]) if a["kind"]=="узел" else gains.get(a["tag"]))
                   for i,a in enumerate(options)]
        log = dict(policy="qwen", mode=self.mode, ranking=choices, attempts=[], writer="DPO", prompt=prompt,
                   components={k:p[k] for k in sorted(p,key=p.get,reverse=True)[:5]})
        for i in sorted(allowed, key=probs.__getitem__, reverse=True):
            move = options[i]
            if move["kind"] == "ответ":
                title = move["topic"]
                action = dict(action="guess", hypothesis=title[:1].upper()+title[1:],
                              evidence=[i+1 for i,t in enumerate(track) if t["yes"]][-3:])
                log["writer"] = "Qwen · "+self.mode.upper()
            else:
                guard = Screened(self.local,move["kind"])
                try:
                    question = wording(guard, history, move, track, log)
                except ValueError:
                    log.setdefault("failed",[]).append(LETTERS[i])
                    choices[i]["failed"] = True
                    continue
                assert question in guard.drafts
                action = dict(action="ask", question=question)
            choices[i]["selected"] = True
            log.update(intent=move, action=action, seconds=time.monotonic()-start,
                       frame=dict(**describe(p), domain="Узлы", confirmed=len(p)==1,
                                  phase=phase, options=choices, mode=self.mode))
            return action,log
        raise ValueError("Нет допустимой формулировки")
