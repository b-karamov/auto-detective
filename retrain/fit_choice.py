"""SFT и DPO для выбора следующего действия. Все четыре токена считаются в Qwen."""
import argparse
import math
import time
import random
from collections import Counter
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from common import SEED, BASE, REV, json, save, load
from local_model import Local
from retrain.choice_model import Policy, LETTERS, SFT, DPO, LAYERS, RANK, SCALE, populate


def batch(path, rows):
    block = mx.load(str(path))
    ids = block["idx"].tolist()
    subset = [rows[i] for i in ids]
    inputs = (block["x"], block["last"], mx.array([r["count"] for r in subset]))
    targets = mx.array([LETTERS.index(r["target"]) for r in subset])
    return subset, inputs, targets


def sft_loss(policy, inputs, targets):
    return nn.losses.cross_entropy(policy(*inputs), targets, reduction="mean")


def margin(logits, positive, negative):
    idx = mx.arange(len(positive))
    return logits[idx, positive] - logits[idx, negative]


def dpo_loss(policy, inputs, targets, rejected, ref, beta):
    diff = margin(policy(*inputs), targets, rejected) - ref
    return mx.mean(mx.logaddexp(0., -beta*diff))


def measure(policy, dataset, dest=None):
    rows, paths = dataset
    counts, matched, results = Counter(), Counter(), []
    delta = nll = 0.
    for path in paths:
        subset, inputs, targets = batch(path, rows)
        scores = policy(*inputs)
        loss = nn.losses.cross_entropy(scores, targets, reduction="sum")
        probs = mx.softmax(scores, axis=-1)
        mx.eval(loss, probs)
        nll += loss.item()
        for row, values in zip(subset, probs.tolist()):
            index = values.index(max(values))
            diff = max(row["utility"])-row["utility"][index]
            counts[row["phase"]] += 1
            matched[row["phase"]] += int(LETTERS[index] == row["target"])
            delta += diff
            results.append(dict(id=row["id"], choice=LETTERS[index], gap=round(diff,6), probs=values[:row["count"]]))
    if dest:
        save(dest, results)
    n = len(results)
    assert n == sum(counts.values()) and len({r["id"] for r in results}) == n
    return dict(n=n, correct=sum(matched.values()), acc=sum(matched.values())/n, regret=delta/n,
                loss=nll/n, totals=dict(counts), hit=dict(matched))


def train(policy, data, val, out, *, epochs, lr, beta=None, seed=SEED):
    """Фиксируем разницу логарифмов вероятностей SFT до первого обновления DPO."""
    rng = random.Random(seed)
    rows, paths = data
    out.mkdir(exist_ok=True, parents=True)
    reference = {}
    if beta:
        for path in paths:
            subset, inputs, targets = batch(path, rows)
            rejected = mx.array([LETTERS.index(r["rejected"]) for r in subset])
            ref = margin(policy(*inputs), targets, rejected)
            mx.eval(ref)
            reference[path] = (rejected, mx.stop_gradient(ref), beta)
    weights = lambda: dict(tree_flatten(policy.trainable_parameters()))
    params = sum(v.size for v in weights().values())
    assert len(weights()) == 6*LAYERS and all(k.endswith(("lora_a","lora_b")) for k in weights())
    initial = weights()
    total = len(paths)*epochs
    print("Обучаемых параметров", params, "шагов", total)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=.01)
    grad_fn = nn.value_and_grad(policy, dpo_loss if beta else sft_loss)
    step, history, curve = 0, [], []
    start = time.monotonic()
    best = None
    def validate():
        nonlocal best
        result = dict(step=step, **measure(policy, val))
        curve.append(result)
        print("VAL", result, flush=True)
        save(out/"validation.jsonl", curve)
        criterion = (result["regret"], -result["acc"])
        if step > 0 and (best is None or criterion < best[0]):
            best = (criterion, step)
            mx.save_safetensors(str(out/"adapter.safetensors"), weights())
    validate()
    for epoch in range(epochs):
        shuffle = list(paths)
        rng.shuffle(shuffle)
        for path in shuffle:
            step += 1
            subset, inputs, targets = batch(path, rows)
            rate = lr*min(1.,step/max(1,.05*total))*(.15+.85*(1+math.cos(math.pi*step/total))/2)
            optimizer.learning_rate = rate
            loss, grad = grad_fn(policy, inputs, targets, *reference.get(path, ()))
            grad, norm = optim.clip_grad_norm(grad, max_norm=1.)
            optimizer.update(policy, grad)
            mx.eval(optimizer.state, policy.trainable_parameters(), loss, norm)
            entry = dict(step=step, epoch=epoch+1, loss=loss.item(), grad_norm=norm.item(),
                         learning_rate=rate, seconds=round(time.monotonic()-start,2))
            assert math.isfinite(entry["loss"]) and math.isfinite(entry["grad_norm"])
            history.append(entry)
            if step == 1 or step%25 == 0 or step == total:
                print(entry, flush=True)
                save(out/"history.jsonl",history)
            if step % math.ceil(len(paths)/4) == 0 or step%len(paths) == 0:
                validate()
    diff = sum(mx.sum(mx.abs(w-initial[k])).item() for k,w in weights().items())
    assert math.isfinite(diff) and diff > 0
    selected = out/"adapter.safetensors"
    policy.load_weights(str(selected), strict=False)
    info = dict(model=BASE, revision=REV, device=mx.device_info()["device_name"], bits=4, seed=seed,
                adapter="q_proj,v_proj,o_proj", layers=LAYERS, rank=RANK, scale=SCALE, params=params,
                n=sum(len(mx.load(str(path))["idx"]) for path in paths), batch=8, epochs=epochs, lr=lr, beta=beta,
                best_step=best[1], steps=total, abs_change_last=diff,
                seconds=round(time.monotonic()-start,2))
    (out/"run.json").write_text(json.dumps(info,indent=2,ensure_ascii=False))
    print(info, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft","dpo","test"])
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    runtime = Local()
    mx.random.seed(SEED)
    if args.stage == "test":
        dataset = populate(runtime,"test")
        policy = Policy(runtime)
        for name, folder in (("base", None), ("sft", SFT), ("dpo",DPO)):
            if folder:
                policy.load_weights(str(folder/"adapter.safetensors"),strict=False)
            result = measure(policy,dataset,(folder or SFT)/(name+"_predictions.jsonl"))
            print(name, result)
        return
    val = populate(runtime, "val")
    data = populate(runtime, "pairs" if args.stage=="dpo" else "train")
    policy = Policy(runtime)
    if args.stage=="dpo":
        policy.load_weights(str(SFT/"adapter.safetensors"), strict=False)
        train(policy, data, val, DPO, epochs=args.epochs or 2, lr=1e-6, beta=.2)
    else:
        train(policy, data, val, SFT, epochs=args.epochs or 2, lr=1.5e-4)


if __name__ == "__main__":
    main()
