"""Выбор хода на PyTorch. Матрицы LoRA совместимы с набором весов MLX."""
import argparse
import math
import random
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from common import SEED, load, save
from retrain.moves import SFT, DPO, LETTERS


class Delta(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.lora_a = nn.Parameter(torch.empty(layer.in_features, 8))
        self.lora_b = nn.Parameter(torch.zeros(8, layer.out_features))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def apply_delta(self, layer, args, output):
        change = (args[0].float() @ self.lora_a @ self.lora_b) * 2
        return output + change.to(output.dtype)


class Policy(nn.Module):
    def __init__(self, model, tokenizer, path=None):
        super().__init__()
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        base.eval().requires_grad_(False)
        self.blocks = nn.ModuleList()
        self.hooks = []
        for block in base.model.layers[-4:]:
            layer = nn.Module()
            layer.self_attn = nn.ModuleDict()
            self.blocks.append(layer)
            for name in ("q_proj", "v_proj", "o_proj"):
                proj = getattr(block.self_attn, name)
                delta = Delta(proj)
                layer.self_attn[name] = delta
                self.hooks.append((proj, delta))
        if path:
            self.load_state_dict(load_file(str(path)))
        self.to(base.device)
        self.tokenizer = tokenizer
        tokens = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        assert all(len(t) == 1 for t in tokens)
        self.ids = torch.tensor([t[0] for t in tokens], device=base.device)

    def forward(self, model, rows):
        tok = self.tokenizer
        prompts = [tok.apply_chat_template([dict(role="user", content=r["prompt"])],
                   tokenize=False, add_generation_prompt=True) for r in rows]
        batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.ids.device)
        with ExitStack() as stack:
            if hasattr(model, "disable_adapter"):
                stack.enter_context(model.disable_adapter())
                base = model.get_base_model()
            else:
                base = model
            for proj, delta in self.hooks:
                stack.enter_context(proj.register_forward_hook(delta.apply_delta))
            hidden = base.model(**batch, use_cache=False).last_hidden_state
            mask = batch.attention_mask
            pos = (mask * torch.arange(mask.size(1), device=mask.device)).amax(dim=1)
            h = hidden[torch.arange(len(rows), device=mask.device), pos].float()
            logits = h @ base.lm_head.weight[self.ids].float().T
        counts = torch.tensor([r["count"] for r in rows], device=mask.device)
        return logits.masked_fill(torch.arange(4, device=mask.device) >= counts[:, None], -1e6)


def margin(logits, rows):
    def select(field):
        ids = torch.tensor([LETTERS.index(r[field]) for r in rows], device=logits.device)
        return logits.gather(1, ids[:, None]).flatten()
    return select("chosen") - select("rejected")


def batches(rows):
    for i in range(0, len(rows), 8):
        yield rows[i:i+8]


@torch.no_grad()
def evaluate(model, policy, rows):
    results = []
    for group in batches(rows):
        for row, probs in zip(group, policy(model, group).softmax(-1).tolist()):
            i = probs.index(max(probs))
            results.append(dict(id=row["id"], choice=LETTERS[i], probs=probs[:row["count"]],
                                gap=max(row["utility"])-row["utility"][i]))
    return sum(r["gap"] for r in results)/len(rows), results


def train(stage, limit=0):
    from train import start
    model, tok = start()
    dpo = stage == "dpo"
    policy = Policy(model, tok, SFT/"adapter.safetensors" if dpo else None)
    data = load(DPO/"pairs.jsonl" if dpo else SFT/"train.jsonl")[:limit or None]
    val = load(SFT/"val.jsonl")[:limit or None]
    test = load(SFT/"test.jsonl")[:limit or None]
    out = Path("torch_runs") / (stage + ("_smoke" if limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    reference = {}
    if dpo:
        with torch.no_grad():
            for rows in batches(data):
                values = margin(policy(model, rows), rows)
                reference.update(zip([r["id"] for r in rows], values.tolist()))
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-6 if dpo else 1.5e-4)
    rng = random.Random(SEED)
    groups = list(batches(data))
    total = 2 * len(groups)
    history, validations = [], []
    best = math.inf
    for epoch in range(2):
        rng.shuffle(groups)
        for rows in groups:
            step = len(history) + 1
            rate = (1e-6 if dpo else 1.5e-4) * min(1.,step/max(1,.05*total)) * (.575+.425*math.cos(math.pi*step/total))
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad()
            logits = policy(model, rows)
            if dpo:
                ref = logits.new_tensor([reference[r["id"]] for r in rows])
                loss = -F.logsigmoid(.2 * (margin(logits, rows)-ref)).mean()
            else:
                targets = torch.tensor([LETTERS.index(r["target"]) for r in rows], device=logits.device)
                loss = F.cross_entropy(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            history.append(dict(step=step, loss=loss.item(), learning_rate=rate))
            if step % max(1, round(total/8)) == 0 or step == total:
                regret, _ = evaluate(model, policy, val)
                validations.append(dict(step=step, regret=regret))
                save(out/"validation.jsonl", validations)
                save(out/"history.jsonl", history)
                print(stage, step, history[-1], regret, flush=True)
                if regret < best:
                    best = regret
                    save_file(policy.state_dict(), str(out/"adapter.safetensors"))
    policy.load_state_dict(load_file(str(out/"adapter.safetensors")))
    _, results = evaluate(model, policy, test)
    save(out/"test.jsonl", results)
    print("Совпадений", sum(r["choice"] == s["target"] for r,s in zip(results,test)), "из", len(test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sft", "dpo"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    train(args.stage, args.limit)
