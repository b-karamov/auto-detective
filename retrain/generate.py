"""Генерация примеров по разбиению каталога."""
from common import *
from retrain.catalog import PARTS,DEFECTS,FEATURES,PRIOR
from retrain.contract import ask_prompt,final_prompt,summary_name,question_ok
from collections import Counter
import hashlib
S=RK1/'training'
D=RK2/'training'

def question(kind,name,i):

    pre='со' if re.match('^[сз][^аеёиоуыэюя]',name) else 'с'
    forms={
      'место':['Деталь находится {}?', 'Расположена ли деталь {}?', 'Эта деталь установлена {}?', 'Находится ли этот узел {}?'],
      'функция':['Деталь должна {}?', 'Назначение детали — {}?', 'Этот узел должен {}?', 'Нужна ли деталь, чтобы {}?'],
      'связь':['Связана ли деталь @ {}?', 'Этот узел связан @ {}?', 'Назначение детали связано @ {}?', 'Связан ли этот узел @ {}?'],
      'узел':['Загаданный узел — {}?', 'Это именно {}?', 'Неисправная деталь — {}?', 'Ваша деталь — {}?'],
      'дефект':['Причина поломки — {}?', 'Проблема — это {}?', 'Ваша версия — {}?', 'Это {}?']}
    q=forms[kind][i%4].replace('@',pre).format(name)
    assert question_ok(q,kind,name),q
    return q

def build():
    S.mkdir(parents=True,exist_ok=True)
    D.mkdir(parents=True,exist_ok=True)
    seed=SEED+71
    rng=random.Random(seed)
    initial=json.loads(Path(__file__).with_name('split.json').read_text())
    def expand(items,key,n):
        splits={s:list(r for r in v[key] if r in items) for s,v in initial.items()}
        pool=sorted(set(items).difference(*(set(v) for v in splits.values())))
        rng.shuffle(pool)
        for group,extra in zip(('val','test','train'),(pool[:n],pool[n:n*2],pool[n*2:])):
            splits[group].extend(extra)
        assert len(items)==sum(map(len,splits.values()))
        return splits
    sets=expand(PARTS,'parts',6)
    tags=expand(FEATURES,'ask_traits',3)
    codes=expand({t for v in PRIOR.values() for t in v},'ask_causes',3)
    seen=set()
    meta={}
    for split in ('train','val','test'):
        keys=sets[split]
        examples=[]
        def record(task,prompt,target,profile,**fields):
            # Один идентификатор для всех повторов одного запроса.
            uid=hashlib.sha256(compact(prompt).encode()).hexdigest()[:16]
            if uid in seen:return
            seen.add(uid)
            examples.append(dict(id=uid,task=task,prompt=prompt,completion=assistant(target),profile=profile,**fields))
        def verdict(ps,cs,profile):
            rng.shuffle(ps);rng.shuffle(cs)
            record('guess',final_prompt(ps,cs),summary_name(ps,cs),profile,parts=ps,causes=cs)
        topics=[FEATURES[t] for t in tags[split]]+[('узел',k) for k in keys]+[('дефект',DEFECTS[t]) for t in codes[split]]
        for kind,name in topics:
            for i in range({'узел':5,'дефект':14}.get(kind,14)):
                clues=[(FEATURES[t][1],False) for t in tags[split] if FEATURES[t][1]!=name]
                k=rng.choice(keys)
                rng.shuffle(clues)
                recent=clues[:min(i,2)]
                if i%2 and recent:recent[0]=(recent[0][0],True)
                if i%3==2 and recent:recent[-1]=(k,kind=='дефект')
                if any(topic==name for topic,y in recent) or len(set(t for t,y in recent))!=len(recent):continue
                q=question(kind,name,i)
                record('ask',ask_prompt(kind,name,recent),q,'context' if recent else 'first',kind=kind,topic=name)
        for k in keys:
            near=sorted((p for p in keys if p!=k),key=lambda p:-len(PARTS[k][1]&PARTS[p][1]))[:10]
            for i,t in enumerate(PRIOR[k]):
                alt,other=rng.sample(near,2)
                cause=DEFECTS[t]
                foils=[(DEFECTS[x],'нет') for x in PRIOR[k] if x!=t]
                rng.shuffle(foils)
                pos=(k,'да');neg=(alt,'нет');maybe=(k,'вероятно');no=(other,'нет')
                ok=(cause,'да')
                verdict([pos],[ok],'one')
                verdict([pos,neg],[ok]+foils[:i],'confirmed')
                verdict([pos,neg,no],[ok]+foils,'confirmed')
                verdict([maybe,neg,no],[ok]+foils[:1],'uncertain')
                verdict([pos,neg],foils,'exclude')
                verdict([maybe,no],[(cause,'вероятно')]+foils[:2],'uncertain')
                verdict([pos,(alt,'вероятно'),no],foils[:2]+[ok],'conflict')
                verdict([maybe,neg],[],'empty')
            verdict([(k,'да')],[(DEFECTS[t],'нет') for t in PRIOR[k]],'exclude')

            for j in range(6):
                a,b,c=rng.sample(near,3)
                ca=rng.choice(PRIOR[k])
                ps=[(k,'да'),(a,'вероятно'),(b,'нет'),(c,'нет')]
                cs=[(DEFECTS[t],'нет') for t in PRIOR[k] if t!=ca]
                if j%3!=0:cs.append((DEFECTS[ca],'да' if j%3==1 else 'вероятно'))
                if j>=3:ps=[(k,'вероятно'),(a,'нет'),(b,'нет')]
                verdict(ps,cs,'challenge')
        rng.shuffle(examples)
        def pick(task,n,profile=None):
            rows=[r for r in examples if r['task']==task and
                  (r['profile'] in profile if profile else r['profile']!='challenge')]
            assert len(rows)>=n,(split,task,n,len(rows))
            return rows[:n]
        if split=='train':
            pref=pick('ask',80)+pick('guess',128,['challenge'])+pick('guess',64,['conflict','exclude','uncertain'])
            rng.shuffle(pref)
            ids={r['id'] for r in pref}
            data=[r for r in examples if r['id'] not in ids and r['profile']!='challenge']
            save(D/'prompts.jsonl',[dict(id=r['id'],prompt=r['prompt']) for r in pref])
            save(D/'reference.jsonl',pref)
            path=S/'dataset.jsonl'
        else:
            data=pick('ask',80)+pick('guess',80)+pick('guess',80,['challenge'])
            path=S/('val.jsonl' if split=='val' else 'benchmark.jsonl')
        save(path,data)
        meta[split]=dict(parts=keys,ask_traits=tags[split],ask_causes=codes[split],n=len(data),
            tasks=Counter(r['task'] for r in data),profiles=Counter(r['profile'] for r in data),
            unique_targets=len({r['completion'][0]['content'] for r in data}))
        print(split,len(keys),len(data),meta[split]['tasks'],meta[split]['profiles'])
    (S/'manifest.json').write_text(json.dumps(dict(seed=seed,n_components=len(PARTS),
        n_pairs=sum(map(len,PRIOR.values())),splits=meta),ensure_ascii=False,indent=2))
    save(S/'inventory.jsonl',[dict(part=k,weight=w,tags=sorted(tags),causes=[DEFECTS[t] for t in PRIOR[k]])
        for k,(w,tags) in PARTS.items()])
if __name__=='__main__':build()
