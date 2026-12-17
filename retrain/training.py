"""Оценка на фиксированной части валидации во время обучения."""
import sys,math
from common import *
import train as t
from transformers import TrainerCallback
from retrain.contract import question_ok
from collections import Counter

A=RK1/'training'
B=RK2/'training'
t.RK1,t.RK2=A,B
t.SFT,t.DPO=A,B
TEMPS=(0.,1.24,1.66)

def score(row,txt):
    if row['task']=='ask':return question_ok(txt,row['kind'],row['topic'])
    return norm(txt)==norm(row['completion'][0]['content']) and '?' not in txt

def group(r):return 'hard' if r['profile']=='challenge' else r['task']

def sample(model,tok,rows,temp=0.,batch=12):
    old_side=tok.padding_side
    tok.padding_side='left'
    texts=[]
    with t.torch.inference_mode():
        for i in range(0,len(rows),batch):
            prompts=[tok.apply_chat_template(r['prompt'],tokenize=False,add_generation_prompt=True) for r in rows[i:i+batch]]
            x=tok(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
            opts=dict(temperature=temp,top_p=.99,top_k=50) if temp else dict(temperature=None,top_p=None,top_k=None)
            y=model.generate(**x,do_sample=bool(temp),max_new_tokens=40,use_cache=True,pad_token_id=tok.pad_token_id,**opts)
            texts+=tok.batch_decode(y[:,x.input_ids.shape[-1]:],skip_special_tokens=True)
    tok.padding_side=old_side
    return texts

class Probes(TrainerCallback):
    """Постоянный набор для валидации во время обучения."""
    def __init__(self,out,dpo):
        self.out=out
        self.dpo=dpo
        rows=load(A/'val.jsonl')
        self.rows=sum(([r for r in rows if group(r)==name][:32] for name in ('ask','guess','hard')),[])
        self.trace=[]
    def on_train_begin(self,args,state,control,**kw):
        self.interval=max(1,math.ceil(state.max_steps/8))
        self.measure(state,**kw)
    def on_step_end(self,args,state,control,**kw):
        if state.global_step%self.interval==0 or state.global_step==state.max_steps:
            self.measure(state,**kw)
    def measure(self,state,model,processing_class,**kw):
        was_training=model.training
        model.eval()

        assert not self.dpo or model.active_adapter=='default'
        with t.torch.random.fork_rng(devices=[0] if t.DEVICE=='cuda' else []):
            texts=sample(model,processing_class,self.rows,batch=16)
        model.train(was_training)
        items=[dict(id=r['id'],group=group(r),output=x,ok=score(r,x)) for r,x in zip(self.rows,texts,strict=True)]
        counts={g:sum(x['ok'] for x in items if x['group']==g) for g in ('ask','guess','hard')}
        print('PROBE',state.global_step,counts,flush=True)
        self.trace.append(dict(step=state.global_step,items=items,correct=counts))
        save(self.out/'trajectory.jsonl',self.trace)

def fit(dpo):
    out=t.DPO if dpo else t.SFT
    impl=t.DPOTrainer if dpo else t.SFTTrainer
    class Measured(impl):
        def __init__(self,**kw):
            super().__init__(**kw)
            self.add_callback(Probes(out,dpo))
    if dpo:t.DPOTrainer=Measured
    else:t.SFTTrainer=Measured
    t.fit(dpo)
    annotate_run(out, t.SFT / "adapter" if dpo else None)


def annotate_run(out, parent):
    """Указываем источник весов и схему валидации."""
    path=out/'run.json'
    run=json.loads(path.read_text())
    run.update(trajectory='val, fixed by task',sample_temperatures=TEMPS)
    if parent:run['parent']='SFT'
    path.write_text(json.dumps(run,indent=2))

def triples():
    rows=load(B/'prompts.jsonl')
    model,tok=t.start(t.SFT/'adapter')
    model.eval()
    answers=[]
    for temp in TEMPS:
        texts=sample(model,tok,rows,temp,16)
        answers.append(texts)
        print('sample',temp,len(texts),flush=True)
    save(t.DPO/'triples.jsonl',[dict(**r,responses=list(ans)) for r,ans in zip(rows,zip(*answers,strict=True),strict=True)])
if __name__=='__main__':
    stage=sys.argv[1]
    if stage in ('dpo','dpo_eval'):
        t.DPO=t.DPO/'clarity'
        if stage=='dpo':fit(True)
        else:t.generate(stage)
    elif stage=='sft':fit(False)
    elif stage=='triples':triples()
    else:t.generate(stage)
