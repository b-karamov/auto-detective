"""Поиск по признакам, генерация вопроса и гипотезы."""
from functools import lru_cache
import time,re
from pathlib import Path
from common import norm,FINAL,json
from retrain.features import PARTS, FEATURES, PRIOR, DEFECTS, EXTRA
from retrain.contract import ask_prompt,final_prompt,question_ok
from retrain.probability import intent,uncertainty
from retrain.probability import entropy
from retrain.probability import distribution

CAP=15
LAPSE=.4
MAX_CHECKS=3
PRIOR_POWER=.65


COMPOUND={k for k,(_,topic) in FEATURES.items() if re.search(r'(?<!-)\b(или|и|либо)\b|,',topic)}
ATOMIC=True
EXPAND=True
def single(q):
    return not re.search(r'(?<!-)\b(или|и|либо|также|одновременно|разве|ведь|который|которая|тоже)\b|[;/]',q,re.I)

def valid_draft(q,kind,topic):
    """Treat a comparator within the requested phrase separately from an open question."""
    if not single(q):return False
    if kind=='функция' and not re.search('детал|узел|компонент|элемент|агрегат|устройств|механизм',q.lower().replace(topic,'')):
        return False

    check=q.replace(': ', ' — ',1) if kind in ('узел','дефект') else q
    if topic=='работать как реле':
        check=check.replace(topic,'выполнять роль реле')
        topic='выполнять роль реле'
    if topic=='находиться в баке':
        check=check.replace('находится в баке',topic)
    return question_ok(check,kind,topic)

FITTED=json.loads((FINAL/'agent/likelihoods.json').read_text())
def likelihoods(clipping,personal):
    values={}
    for t in FEATURES:
        values[t]={}
        for k,(_,tags) in PARTS.items():
            raw=(.92 if t in tags else .045) if t in EXTRA else 1-uncertainty(t) if t in tags else uncertainty(t)
            observed=FITTED[t][k] if t in FITTED else raw
            p=observed*personal+raw*(1-personal)
            values[t][k]=min(1-clipping,max(clipping,p))
    groups={}
    for tag,row in values.items():
        cells={}
        for k,prob in row.items():cells.setdefault(prob,[]).append(k)
        groups[tag]=[(prob,entropy(prob),members) for prob,members in cells.items()]
    return values,groups

YES,GROUPS=likelihoods(0,1)
def choices(p,asked):
    candidates=[]
    for tag,(kind,topic) in FEATURES.items():
        if (not EXPAND and tag in EXTRA) or tag in asked or (ATOMIC and tag in COMPOUND):continue
        y=conditional=0.
        for prob,e,members in GROUPS[tag]:
            total=sum(p.get(k,0) for k in members)
            y+=total*prob
            conditional+=total*e
        candidates.append(dict(tag=tag,kind=kind,topic=topic,bits=round(entropy(y)-conditional,6)))
    return sorted(candidates,key=lambda x:-x['bits'])[:3]

def posterior(prior,tag,answer):
    likelihood=YES[tag]
    return distribution({k:v*(likelihood[k] if answer else 1-likelihood[k]) for k,v in prior.items()})

def smooth(p,track):

    def correction(k):
        odds=0.
        for s in track:
            yes=YES[s['tag']][k]
            likelihood=yes if s['yes'] else 1-yes
            odds+=(1-likelihood)/likelihood
        return 1-LAPSE+LAPSE*odds/len(track)
    return distribution({k:v*correction(k) for k,v in p.items()})

@lru_cache(maxsize=8192)
def plan(answers):
    if not answers:
        p=distribution({k:prior**PRIOR_POWER for k,(prior,_) in PARTS.items()})
        track=[]
    else:
        last,_,p,track=plan(answers[:-1])
        if not last:raise ValueError('Answer past the end')
        answer=answers[-1]
        track=track+[dict(last,yes=answer)]
        tag=last['tag']
        if last['kind']=='узел':
            p={tag:1.} if answer else distribution({k:v for k,v in p.items() if k!=tag})
        elif last['kind']!='дефект':
            p=posterior(p,tag,answer)
            if len(answers)==6:p=smooth(p,track)
    top=max(p,key=p.get)
    checks=[t for t in track if t['kind']=='узел']
    causes=[t for t in track if t['kind']=='дефект']
    if len(answers)>=CAP or any(t['yes'] for t in causes):return None,[],p,track
    if causes or any(t['yes'] for t in checks) or len(answers)>=12:
        used={s['tag'] for s in causes}
        ranking=[intent('дефект',d,DEFECTS[d]) for d in PRIOR[top] if d not in used]
        return ranking[0] if ranking else None,ranking[:3],p,track
    ranking=choices(p,{t['tag'] for t in track})

    if len(checks)<MAX_CHECKS and len(answers)>=6 and (len(answers)>=10 or p[top]>=.50 or
           (p[top]>=.32 and entropy(p[top])-.12>ranking[0]['bits'])):
        q=intent('узел',top,top)
        return q,[q],p,track
    return ranking[0],ranking,p,track

def brief(p,track):
    top=max(p,key=p.get)
    direct=[s for s in track if s['kind']=='узел']
    parts=[(top,'да' if any(s['yes'] for s in direct) else 'вероятно')]
    rejected=[(x['tag'],'нет') for x in direct if not x['yes']]
    parts+=rejected[-2:]
    causes=[(x['topic'],'да' if x['yes'] else 'нет') for x in track if x['kind']=='дефект']
    if not any(flag=='да' for _,flag in causes):
        excluded={x[0] for x in causes}
        rest=[DEFECTS[c] for c in PRIOR[top] if DEFECTS[c] not in excluded]
        if rest:causes.append((rest[0],'вероятно'))
    if len(track)%2:parts.reverse()
    if len(track)%3:causes.reverse()
    return parts,causes

def evidence(p,track):
    top=max(p,key=p.get)
    def score(i):
        s=track[i]
        if s['kind'] in ('узел','дефект'):return 4 if s['yes'] else .05
        prob=YES[s['tag']][top]
        match=prob if s['yes'] else 1-prob
        return match+s['yes']*.35+s['bits']*.1
    return sorted(i+1 for i in sorted(range(len(track)),key=score,reverse=True)[:3])

def wording(m,h,step,track,log):
    kind,topic=step['kind'],step['topic']
    recent=[(s['topic'],s['yes']) for s in track[-2:]]
    def generate(chats,temp,limit):
        # Сохраняем также отфильтрованный текст и остальные ответы из пакета.
        batch=m.gen(chats,temp,limit)
        log['attempts'].extend(batch)
        rows=m.generations[-len(batch):]
        log.setdefault('generations',[]).extend(rows)
        chosen=None
        for row,draft in zip(rows,batch,strict=True):
            q=draft.strip(' "«»')
            if row['reason']:
                continue
            if not valid_draft(q,kind,topic):
                row['reason']='Нарушен формат вопроса или заданная тема'
            elif any(norm(old)==norm(q) for old,_ in h):
                row['reason']='Повтор вопроса'
            elif chosen is None:
                row['accepted']=True
                chosen=q
            else:
                row['reason']='Уже выбран другой ответ из пакета'
        return chosen
    for i in range(4):
        request=ask_prompt(kind,topic,recent if i%2==0 else [])
        q=generate([request],0 if i==0 or (i==1 and recent) else .65,40)
        if q:return q

    label=m.name
    try:
        m.use()
        prompt=[dict(role='user',content='Составь один короткий вопрос о загаданной детали. Упомяни саму деталь словом «узел». Тип темы — '+kind+
            '. Вопрос должен допускать ответ да или нет. Сохрани в конце вопроса точную фразу «'+topic+
            '» в том же падеже. Выведи только сам вопрос без кавычек, со знаком вопроса.')]
        for temp in (0.,.55,.8):
            q=generate([prompt]*(1 if temp==0 else 4),temp,42)
            if q:
                log['writer']='base'
                return q
        raise ValueError('No valid question about '+topic)
    finally:
        if label!='base':m.use(Path(label))

def verdict(m,p,track,log):
    parts,causes=brief(p,track)
    log.update(parts=parts,causes=causes)
    k=max(p,key=p.get)
    positive=lambda opts:[x for x in opts if x[1]!='нет']
    allowed=[norm(k+' '+c) for c,y in positive(causes)] or [norm(k)]

    for a,b,temp in [(parts,causes,0),(parts[::-1],causes[::-1],0),
                     (positive(parts),positive(causes),0),(parts,causes,.45)]:
        v=m.gen([final_prompt(a,b)],temp,45)[0].strip(' .«»"')
        log['attempts'].append(v)
        if norm(v) in allowed and '?' not in v:return v
    log['writer']='агент · только узел'
    return k[:1].upper()+k[1:]
