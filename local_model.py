"""Адаптер PEFT и квантованная модель MLX на Apple Silicon."""
from common import *
import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as load_mlx
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRALinear

class Local:
    def __init__(self):
        mx.random.seed(SEED)
        cached=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots'/REV
        model,t=load_mlx(str(cached) if (cached/'model-00001-of-00003.safetensors').exists() else BASE,revision=REV,lazy=True)
        nn.quantize(model,group_size=64,bits=4)
        mx.eval(model.parameters())
        mx.clear_cache()
        self.m,self.t=model,t
        self.original={};self.name='base'
        self.vocab={}
        self.m.eval()
    def use(self,folder=None):
        for (i,key),layer in self.original.items():setattr(self.m.layers[i].self_attn,key,layer)
        self.name='base'
        if folder is None:return
        cfg=json.loads((folder/'adapter_config.json').read_text())
        ws=mx.load(str(folder/'adapter_model.safetensors'))
        n=0
        for k,a in ws.items():
            if not k.endswith('lora_A.weight'):continue
            bits=k.split('.'); i=int(bits[bits.index('layers')+1]); key=bits[-3]
            attn=self.m.layers[i].self_attn
            old=getattr(attn,key);self.original[i,key]=old
            wrap=LoRALinear.from_base(old,r=cfg['r'],scale=cfg['lora_alpha']/cfg['r'],dropout=0.)
            wrap.lora_a=a.T.astype(mx.float16)
            wrap.lora_b=ws[k.replace('lora_A','lora_B')].T.astype(mx.float16)
            setattr(attn,key,wrap); n+=1
        assert n==36
        self.m.eval();self.name=str(folder)
    def tokens(self,messages):
        s=self.t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        return self.t.encode(s,add_special_tokens=False)
    def gen(self,chats,temp=0,limit=60):
        tokens=[self.tokens(x) for x in chats]
        return [s.strip() for s in batch_generate(self.m,self.t,tokens,max_tokens=limit,
               sampler=make_sampler(temp=temp,top_p=.95 if temp else 1.0,top_k=50 if temp else 0)).texts]
    def classify(self,chats,labels=('0','1')):

        ids=[self.t.encode(s,add_special_tokens=False) for s in labels]
        assert all(len(i)==1 for i in ids)
        batch=[self.tokens(m) for m in chats]
        mxlen=max(map(len,batch))
        x=mx.array([s+[0]*(mxlen-len(s)) for s in batch])
        last=self.m.model(x)[mx.arange(len(batch)),mx.array([len(s)-1 for s in batch])]
        logits=self.m.model.embed_tokens.as_linear(last)[:,[s[0] for s in ids]]
        return mx.softmax(logits.astype(mx.float32),axis=-1).tolist()
