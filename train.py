"""Загрузка Qwen, обучение адаптера и генерация."""
import sys,time,math,os,shutil
from common import *
os.environ.update(TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_TELEMETRY='1')
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from peft import get_peft_model,LoraConfig,PeftModel
from datasets import Dataset
from trl import SFTConfig,SFTTrainer,DPOConfig,DPOTrainer
import transformers,peft,trl,datasets
SFT,DPO=RK1/"training",RK2/"training"
DEVICE='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
def start(path=None,training=False):
    set_seed(SEED)
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV)
    m=AutoModelForCausalLM.from_pretrained(BASE,revision=REV,device_map={'':DEVICE},dtype=torch.float32 if DEVICE=='cpu' else torch.float16,attn_implementation='sdpa')
    if path:m=PeftModel.from_pretrained(m,str(path),is_trainable=training)
    return m,tok
def fit(dpo):
    out=DPO if dpo else SFT
    out.mkdir(exist_ok=True,parents=True)
    model,tok=start(SFT/'adapter' if dpo else None,True)
    if dpo:
        model.load_adapter(str(SFT/'adapter'),adapter_name='reference',is_trainable=False)
        model.set_adapter('default')
        refs={n:p.data.detach().cpu().clone() for n,p in model.named_parameters() if '.reference.' in n}
        assert refs
        rows=load(DPO/'preferences.jsonl')
        rows=[{k:r[k] for k in ['prompt','chosen','rejected']} for r in rows]
    else:
        cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj','o_proj'],
                       layers_to_transform=list(range(24,36)),task_type='CAUSAL_LM',bias='none')
        model=get_peft_model(model,cfg)
        rows=[dict(prompt=r['prompt'],completion=r['completion']) for r in load(RK1/'dataset.jsonl')]
    assert rows
    model.print_trainable_parameters()
    model.config.use_cache=False
    model.train()
    data=Dataset.from_list(rows)
    opts=dict(output_dir=str(out/'checkpoints'),per_device_train_batch_size=1 if dpo or DEVICE!='cuda' else 4,
              gradient_accumulation_steps=2, learning_rate=1e-5 if dpo else 1.5e-4,num_train_epochs=1,
              lr_scheduler_type='cosine',warmup_ratio=.08,weight_decay=.01,max_grad_norm=1.,
              bf16=False,fp16=DEVICE=='cuda',gradient_checkpointing=False,max_length=256,
              optim='adamw_torch',logging_steps=1 if dpo else 10,save_strategy='epoch',
              save_only_model=True,save_total_limit=2,report_to='none',seed=SEED,disable_tqdm=True,
              dataloader_pin_memory=False,dataloader_num_workers=0)
    if DEVICE=='mps':opts['torch_empty_cache_steps']=5
    if dpo:
        conf=DPOConfig(**opts,beta=.1,max_prompt_length=196,model_adapter_name='default',
                       ref_adapter_name='reference',loss_type='sigmoid')
        trainer=DPOTrainer(model=model,args=conf,processing_class=tok,train_dataset=data)
    else:
        val=Dataset.from_list([{k:r[k] for k in ('prompt','completion')} for r in load(RK1/'val.jsonl')])
        conf=SFTConfig(**opts,completion_only_loss=True,packing=False,per_device_eval_batch_size=1,
            pad_to_multiple_of=64 if DEVICE=='mps' else None,
            eval_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False)
        trainer=SFTTrainer(model=model,args=conf,processing_class=tok,train_dataset=data,eval_dataset=val)
    before={n:p.data.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    if not before or any('.reference.' in n for n in before): raise AssertionError('trainable params')
    train=trainer.train()
    save(out/'history.jsonl',trainer.state.log_history)
    assert math.isfinite(train.training_loss) and all(torch.isfinite(p).all().item() for n,p in model.named_parameters() if n in before)
    diff=sum((p.detach().cpu().float()-before[n].float()).abs().sum().item() for n,p in model.named_parameters() if n in before)
    assert diff>0,'adapter did not change'
    if dpo:assert all(torch.equal(p.detach().cpu(),refs[n]) for n,p in model.named_parameters() if n in refs)
    model.save_pretrained(out/'adapter',selected_adapters=['default'],safe_serialization=True)
    record_run(out, trainer, train, opts, diff, before, dpo)


def record_run(out, trainer, train, opts, diff, before, dpo):
    """Сохраняем те же параметры и метрики при запуске из ноутбука и из скрипта."""
    opts = dict(opts, output_dir="checkpoints")
    (out/'run.json').write_text(json.dumps(dict(model=BASE,revision=REV,backend=DEVICE,
        hardware=torch.cuda.get_device_name(0) if DEVICE=='cuda' else DEVICE,seed=SEED,
        versions={lib.__name__:lib.__version__ for lib in (torch,transformers,trl,peft,datasets)},
        beta=.1 if dpo else None,n=len(trainer.train_dataset),options=opts,abs_change=diff,ref_unchanged=True if dpo else None,
        best=Path(trainer.state.best_model_checkpoint).name if trainer.state.best_model_checkpoint else None,
        trainable=sum(x.numel() for x in before.values()),metrics=train.metrics),indent=2,default=str))
    print('Saved adapter, absolute change',diff,flush=True)


def generate(stage):
    assert stage in ('base','dpo_eval','sft_eval')
    rows=load(RK1/'benchmark.jsonl')
    out=DPO if stage=='dpo_eval' else SFT
    out.mkdir(parents=True,exist_ok=True)
    model,t=start(None if stage=='base' else (DPO if stage=='dpo_eval' else SFT)/'adapter')
    t.padding_side='left'
    model.eval()
    done=[];batch=16
    for i in range(0,len(rows),batch):
        part=rows[i:i+batch]
        lines=[t.apply_chat_template(r['prompt'],tokenize=False,add_generation_prompt=True) for r in part]
        x=t(lines,padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
        kw=dict(temperature=None,top_p=None,top_k=None)
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,max_new_tokens=40,use_cache=True,pad_token_id=t.pad_token_id,**kw)
        ans=t.batch_decode(y[:,x.input_ids.shape[-1]:],skip_special_tokens=True)
        for j,r in enumerate(part):
            done.append(dict(id=r['id'],prompt=r['prompt'],responses=[ans[j]]))
        save(out/(stage+'.jsonl'),done)
        print(stage,len(done),flush=True)
