"""Обучаемая политика выбора действий Qwen3. Сохраняем выход замороженного префикса."""
import hashlib
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tuner.lora import LoRALinear
from common import ROOT, SEED, load, compact
from retrain.moves import SFT, DPO, LETTERS

LAYERS = 4
RANK = 8
SCALE = 2.
CACHE = ROOT/"runs/choice/cache"
FILES = {"train": SFT/"train.jsonl", "val": SFT/"val.jsonl", "test": SFT/"test.jsonl",
         "pairs": DPO/"pairs.jsonl"}


def tokens(local, row):
    return local.tokens([{"role": "user", "content": row["prompt"]}])


def prefix(model, ids):
    hidden = model.embed_tokens(ids)
    for layer in model.layers[:-LAYERS]:
        hidden = layer(hidden, "causal")
    return hidden


def batches(local, rows, batch=8):
    seqs = [tokens(local, row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(seqs[i]))
    for off in range(0, len(rows), batch):
        idx = order[off:off+batch]
        lengths = [len(seqs[i]) for i in idx]
        size = (max(lengths)+15)//16*16
        ids = mx.array([seqs[i]+[0]*(size-len(seqs[i])) for i in idx])
        yield idx, mx.array(lengths)-1, ids


def populate(local, name, limit=None):
    rows = load(FILES[name])[:limit]
    # Кеш активаций разделён по данным и числу обучаемых слоёв.
    tag = hashlib.sha256(compact([LAYERS, rows]).encode()).hexdigest()[:16]
    dest = CACHE/(name+"-"+tag)
    dest.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for i, (idx, last, ids) in enumerate(batches(local, rows)):
        path = dest/f"{i:04d}.safetensors"
        if path.exists():
            continue
        x = prefix(local.m.model, ids)
        mx.eval(x)
        tmp = path.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(tmp), {"x": x, "idx": mx.array(idx), "last": last})
        tmp.replace(path)
        if i % 20 == 0:
            print(name, i*8+len(idx), "/", len(rows), x.shape, round(time.monotonic()-start,1), flush=True)
    print("Кэш", name, len(rows), round(time.monotonic()-start,1), flush=True)
    return rows, sorted(dest.glob("[0-9][0-9][0-9][0-9].safetensors"))


class Policy(nn.Module):
    """LoRA последних блоков Qwen. Выход ограничен токенами допустимых действий."""
    def __init__(self, local):
        super().__init__()
        model = local.m.model
        self.blocks = model.layers[-LAYERS:]
        self.norm = model.norm
        letters = [local.t.encode(c, add_special_tokens=False) for c in LETTERS]
        assert all(len(s) == 1 for s in letters) and local.m.args.tie_word_embeddings
        self.head = model.embed_tokens(mx.array([s[0] for s in letters])).astype(mx.float32)
        self.freeze()
        for block in self.blocks:
            for field in ("q_proj", "v_proj", "o_proj"):
                attn = block.self_attn
                wrapped = LoRALinear.from_base(getattr(attn, field), r=RANK, scale=SCALE)
                setattr(attn, field, wrapped)

    def __call__(self, x, last, count):
        for layer in self.blocks:
            x = layer(x, "causal")
        h = self.norm(x[mx.arange(len(last)), last])
        logits = h.astype(mx.float32) @ self.head.T
        return mx.where(mx.arange(4)[None, :] < count[:, None], logits, -1e6)


if __name__ == "__main__":
    import sys
    from local_model import Local
    runtime = Local()
    for split in sys.argv[1:] or ("val", "train", "pairs", "test"):
        populate(runtime, split)
