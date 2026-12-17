"""Игровой режим в терминале и Colab через PyTorch и PEFT."""
import re
from contextlib import nullcontext
from pathlib import Path
from common import RK1,RK2,SEED,load
from retrain.player import Player
from retrain.moves import DPO

ADAPTER=RK2/'training/mps/clear/adapter'


def unpack_verdict(chat,text):
    """Убираем названия полей только из полного ответа на запрос о финале."""
    if chat[-1]['content'].startswith('Назови деталь и причину вместе'):
        fields=re.fullmatch(r'Деталь — ([^.?!\n]+)\. Причина — ([^.?!\n]+)\.?',text)
        if fields:
            part,cause=fields.groups()
            return part[:1].upper()+part[1:]+' — '+cause
    return text


class TorchModel:
    def __init__(self):
        from train import start
        self.model,self.tokenizer=start(ADAPTER)
        self.model.eval()
        self.tokenizer.padding_side='left'
        self.use(ADAPTER)
        self.examples=[r for r in load(RK1/'training/dataset.jsonl') if r['task']=='ask' and r['profile']=='first']

    def with_examples(self,chat):
        # Для вопросов показываем формат на двух других темах из SFT.
        prompt=chat[-1]['content']
        if 'Новая тема (' not in prompt:
            return chat
        few=[]
        for r in self.examples:
            if f"Новая тема ({r['kind']})" in prompt and r['topic'] not in prompt:
                few.extend(r['prompt']+r['completion'])
                if len(few)==4:break
        return few+chat

    def use(self,folder=None):
        if folder is not None and Path(folder)!=ADAPTER:
            raise ValueError('Ожидался финальный адаптер clear3')
        self.name=str(folder) if folder is not None else 'base'

    def gen(self,chats,temp=0,limit=60):
        import torch
        tok=self.tokenizer
        texts=[tok.apply_chat_template(self.with_examples(c),tokenize=False,add_generation_prompt=True) for c in chats]
        x=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False).to(self.model.device)
        opts=dict(temperature=temp,top_p=.95,top_k=50) if temp else dict(temperature=None,top_p=None,top_k=None)
        if all('Новая тема (' in c[-1]['content'] for c in chats):
            # Ограничиваем конечную пунктуацию при декодировании вопросов.
            dot,=tok.encode('.',add_special_tokens=False)
            question,=tok.encode('?',add_special_tokens=False)
            def question_mark(input_ids,scores):
                scores[:,question]=torch.maximum(scores[:,dot],scores[:,question])
                scores[:,dot]=-torch.inf
                return scores
            opts.update(logits_processor=[question_mark],eos_token_id=[tok.eos_token_id,question])
        with torch.inference_mode(), (self.model.disable_adapter() if self.name=='base' else nullcontext()):
            y=self.model.generate(**x,do_sample=bool(temp),max_new_tokens=limit,
                                  use_cache=True,pad_token_id=tok.pad_token_id,**opts)
        decoded=tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        return [unpack_verdict(chat,text.strip()) for chat,text in zip(chats,decoded,strict=True)]


class TorchPlayer(Player):
    """Те же допустимые ходы и фильтры, что в чате, с вычислениями через PyTorch."""
    def __init__(self, local):
        from retrain.torch_choice import Policy
        self.local = local
        self.mode = "dpo"
        self.policy = Policy(local.model, local.tokenizer, DPO/"adapter.safetensors")

    def seed(self, seed):
        import torch
        torch.manual_seed(seed)

    def predict(self, records):
        import torch
        with torch.no_grad():
            scores = self.policy(self.local.model, records).softmax(-1)
        return [s[:r["count"]] for s, r in zip(scores.tolist(), records)]


def play(model,read=input):
    player = TorchPlayer(model)
    history, logs = [], []
    for i in range(16):
        action, log = player.play(history, logs)
        logs.append(log)
        if action['action']=='guess':
            print('Гипотеза —',action['hypothesis'])
            print('Вопросов',len(history),'· улики',action['evidence'])
            return action
        q=action['question']
        print(i+1,q,flush=True)
        while True:
            answer=read('Да / Нет → ').strip().lower()
            if answer in ('да','нет'):break
        history.append([q,answer=='да'])
    raise RuntimeError('Превышен лимит вопросов')


if __name__=='__main__':
    play(TorchModel())
