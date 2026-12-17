"""Общие пути, параметры модели и работа с JSONL."""
from pathlib import Path
import json,re,random,os
ROOT=Path(__file__).resolve().parent
RK1=ROOT/'01_rk1_sft'
RK2=ROOT/'02_rk2_dpo'
FINAL=ROOT/'03_final'
BASE='Qwen/Qwen3-4B-Instruct-2507'
REV='cdbee75f17c01a7cc42f958dc650907174af0554'
SEED=1729
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def save(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(''.join(compact(r)+'\n' for r in rows),encoding='utf8')
    t.replace(p)
def load(path):return [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]
def assistant(x):return [dict(role='assistant',content=compact(x) if isinstance(x,dict) else x)]
def norm(s):return ' '.join(re.findall('[а-яa-z0-9]+',s.lower().replace('ё','е')))
