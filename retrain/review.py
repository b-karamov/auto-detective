"""Слепое сравнение ответов с исключением ничьих."""
from common import *
from retrain.contract import question_ok
from collections import Counter
import sys
S=RK1/'training'
D=RK2/'training'
J=D/'judge'
def blind():
    J.mkdir(exist_ok=True,parents=True)
    rng=random.Random(SEED+9)
    rows=load(D/'triples.jsonl')
    assert [r['prompt'] for r in rows]==[x['prompt'] for x in load(D/'prompts.jsonl')]
    assert len(rows)==272
    keys=[];private=[];unique=[]
    for i,r in enumerate(rows):
        ix=rng.sample(range(3),3)
        uid=f'P{i:03}'
        texts=[r['responses'][n] for n in ix]
        keys.append(dict(id=uid,source=r['id'],order=ix))
        row=dict(id=uid,prompt=r['prompt'][-1]['content'],**dict(zip('ABC',texts)))
        private.append(row)
        if len(set(texts))>1:unique.append(row)
    save(J/'order.jsonl',keys)
    save(J/'blind.jsonl',private)
    save(J/'distinct.jsonl',unique)
    print('different triples',len(unique))
def pairs():
    keys=load(J/'order.jsonl')
    rows=load(D/'triples.jsonl')
    blind=load(J/'blind.jsonl')
    labels=load(J/'labels.jsonl')
    assert len(labels)==len(set(x['id'] for x in labels))==len(load(J/'distinct.jsonl'))
    labels={x['id']:x for x in labels}
    records=[]
    count=Counter()
    for key,r,b in zip(keys,rows,blind,strict=True):
        assert key['source']==r['id'] and sorted(key['order'])==[0,1,2]
        assert b['prompt']==r['prompt'][0]['content']
        assert [b[k] for k in 'ABC']==[r['responses'][n] for n in key['order']]
        if len(set(r['responses']))==1:
            count['identical']+=1
            continue
        x=labels[key['id']]
        assert x['reason']
        if x['best']=='tie':
            assert x['worst']=='tie'
            count['tie']+=1
            continue
        assert x['best'] in list('ABC') and x['worst'] in list('ABC')
        a,bad=b[x['best']],b[x['worst']]
        assert a!=bad
        records.append(dict(id=r['id'],prompt=r['prompt'],chosen=assistant(a),rejected=assistant(bad)))
        count['ask' if 'Новая тема' in b['prompt'] else 'guess']+=1
    save(D/'preferences.jsonl',records)
    (J/'summary.json').write_text(json.dumps(count,indent=2))
    print(count)
def scoring(ref,row):
    assert ref['id']==row['id'] and ref['prompt']==row['prompt']
    x=row['responses'][0]
    target=ref['completion'][0]['content']
    if ref['task']=='ask':
        ok=question_ok(x,ref['kind'],ref['topic'])
    else:ok=norm(x)==norm(target) and '?' not in x
    return dict(id=ref['id'],task=ref['task'],ok=ok,output=x,expected=target)

if __name__=='__main__':
    {'blind':blind,'pairs':pairs}[sys.argv[1]]()
