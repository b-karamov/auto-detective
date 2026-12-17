"""Учитываем неоднозначное расположение и проверяем полноту финала."""
import time
from functools import lru_cache
from common import norm
from retrain import search as base, direct as direct_policy
from retrain.language import Screened, problem
from retrain.contract import summary_name
from retrain.search import (PARTS, FEATURES, PRIOR, DEFECTS, entropy, intent, distribution,
                             brief, wording, CAP, COMPOUND)


def likelihoods():
    """Два смысла связи с системой и несколько допустимых мест установки."""
    yes={t:dict(p) for t,p in base.YES.items()}
    for part,(_,tags) in PARTS.items():
        def at_least(tag,p):
            yes[tag][part]=max(p,yes[tag][part])
        if 'door' in tags:
            at_least('door_object',.9)
        if 'optics' in tags and 'electric' not in tags:
            at_least('electric',.52)
        if 'glass' in tags and 'electric' in tags:
            at_least('cabin',.48)
        if 'cabin' in tags and tags & {'fuses','auto_power'}:
            at_least('driver',.58)
        if {'pipe','wash','rubber'}<=tags:
            for t in ('hood','front','rear','door'):
                yes[t][part]=.5
    return yes


YES=likelihoods()
GROUPS={}
for tag,row in YES.items():
    groups={}
    for k,p in row.items():groups.setdefault(p,[]).append(k)
    GROUPS[tag]=[(w,entropy(w),ks) for w,ks in groups.items()]


def choices(p,asked):
    ranks=[]
    for tag,(kind,topic) in FEATURES.items():
        if tag in asked or tag in COMPOUND:continue
        y=conditional=0.
        for prob,e,members in GROUPS[tag]:
            total=sum(p.get(k,0) for k in members)
            y+=total*prob
            conditional+=total*e
        ranks.append(dict(tag=tag,kind=kind,topic=topic,bits=round(entropy(y)-conditional,6)))
    return sorted(ranks,key=lambda x:-x['bits'])[:3]


def update(p,s):
    if s['kind']=='узел':
        if s['yes']:return {s['tag']:1.}
        return distribution({k:v for k,v in p.items() if k!=s['tag']})
    if s['kind']=='дефект':return p
    values=YES[s['tag']]
    return distribution({k:v*(values[k] if s['yes'] else 1-values[k]) for k,v in p.items()})


def smooth(p,track):
    indirect=[t for t in track if t['kind'] not in ('узел','дефект')]
    def correction(k):
        odds=0.
        for s in indirect:
            y=YES[s['tag']][k]
            likelihood=y if s['yes'] else 1-y
            odds+=(1-likelihood)/likelihood
        return 1-base.LAPSE+base.LAPSE*odds/len(indirect)
    return distribution({k:v*correction(k) for k,v in p.items()})


def planner(after=10,end=13,margin=.06,force=11):
    @lru_cache(maxsize=8192)
    def plan(answers):
        if len(answers)<after:
            return direct_policy.plan(answers)
        if len(answers)==after:
            track=direct_policy.plan(answers)[3]
            p=base.plan(())[2]
            for i,t in enumerate(track):
                p=update(p,t)
                if i==5 and len(p)>1:p=smooth(p,track[:6])
        else:
            last,_,p,h=plan(answers[:-1])
            if not last:raise ValueError('Ответ после финала')
            track=h+[dict(last,yes=answers[-1])]
            p=update(p,track[-1])
            if len(track)==6 and len(p)>1:p=smooth(p,track)
        top=max(p,key=p.get)
        causes=[s for s in track if s['kind']=='дефект']
        if len(track)>=CAP or any(s['yes'] for s in causes):return None,[],p,track
        if causes or len(p)==1 or len(track)>=end:
            used={s['tag'] for s in causes}
            ranking=[intent('дефект',d,DEFECTS[d]) for d in PRIOR[top] if d not in used]
            if len(p)==1 and len(ranking)==1:return None,ranking,p,track
            return ranking[0] if ranking else None,ranking[:3],p,track
        ranks=choices(p,{t['tag'] for t in track})
        if len(track)>=4 and (len(track)>=force or p[top]>=.5 or entropy(p[top])-margin>=ranks[0]['bits']):
            direct=intent('узел',top,top)
            return direct,[direct],p,track
        return ranks[0],ranks,p,track
    return plan


def verified(model,p,track,log):
    """При однозначной причине не принимаем ответ, из которого она выпала."""
    text=base.verdict(model,p,track,log)
    if log['writer']!='агент · только узел':return text
    parts,causes=brief(p,track)
    positive=[s for s in track if s['kind']=='дефект' and s['yes']]
    remain=[v for v,y in causes if y!='нет']
    if len(p)!=1 or len(remain)!=1:return text
    excluded=sum(s['kind']=='дефект' and not s['yes'] for s in track)
    if not positive and excluded+1!=len(PRIOR[next(iter(p))]):return text
    goal=summary_name(parts,causes)
    part=next(iter(p))
    for prompt in [f'Назови деталь и причину вместе в формате «Деталь — причина». Деталь: {part}. Причина: {remain[0]}. Никаких пояснений.',
                   f'Повтори без изменений одну строку без кавычек: «{goal}»']:
        candidate=model.gen([[dict(role='user',content=prompt)]],0,45)[0].strip(' .«»"')
        log['attempts'].append(candidate)
        if norm(candidate)==norm(goal) and '?' not in candidate:
            log['writer']='DPO · уточнение финала'
            return candidate
    return text


def evidence(p,track):
    top=max(p,key=p.get)
    def value(i):
        s=track[i]
        if s['kind'] in ('узел','дефект'):return 4 if s['yes'] else .05
        prob=YES[s['tag']][top]
        return (prob if s['yes'] else 1-prob)+s['yes']*.35+s['bits']*.1
    return sorted(i+1 for i in sorted(range(len(track)),key=value,reverse=True)[:3])


SELECTED=[10,13,.06,11]
plan=planner(*SELECTED)


def adjusted_move(model,history):
    started=time.monotonic()
    step,ranking,p,track=plan(tuple(y for q,y in history))
    log=dict(attempts=[],policy='adjusted',intent=step,ranking=ranking,writer='DPO',
             components={k:round(p[k],6) for k in sorted(p,key=p.get,reverse=True)[:5]})
    if step:
        writer=Screened(model,step['kind'])
        a=dict(action='ask',question=wording(writer,history,step,track,log))
        log.update(attempts=writer.drafts,language_rejections=writer.rejections)
        assert a['question'] in writer.drafts and not problem(a['question'],step['kind'])
    else:
        a=dict(action='guess',hypothesis=verified(model,p,track,log),evidence=evidence(p,track))
    log.update(action=a,seconds=round(time.monotonic()-started,3))
    return a,log
