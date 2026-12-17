"""Выбор между косвенной уликой и прямым вопросом, остановка по исключению."""
from functools import lru_cache
import time
from retrain.search import (plan as original, intent, entropy, posterior, smooth, choices,
                             PRIOR, DEFECTS, CAP, evidence, verdict, wording)
from retrain.language import Screened, problem
from retrain.probability import distribution


def planner(start=4, penalty=.05, end=13, exclude=True, retry=None, discount=1.):
    @lru_cache(maxsize=16384)
    def plan(answers):
        if len(answers)<start:
            return original(answers)
        last,_,p,h=plan(answers[:-1])
        if not last:
            raise ValueError('Ответ после финала')
        yes=answers[-1]
        track=h+[dict(last,yes=yes)]
        tag=last['tag']
        if last['kind']=='узел':
            p={tag:1.} if yes else distribution({k:v for k,v in p.items() if k!=tag})
        elif last['kind']!='дефект':
            updated=posterior(p,tag,yes)
            if discount!=1. and last['kind']=='место':
                updated=distribution({k:p[k]**(1-discount)*v**discount for k,v in updated.items()})
            p=updated
        if len(track)==6 and len(p)>1:
            indirect=[t for t in track if t['kind'] not in ('узел','дефект')]
            p=smooth(p,indirect)
        top=max(p,key=p.get)
        causes=[s for s in track if s['kind']=='дефект']
        if len(track)>=CAP or any(s['yes'] for s in causes):
            return None,[],p,track
        if causes or len(p)==1 or len(track)>=end:
            used={s['tag'] for s in causes}
            ranking=[intent('дефект',d,DEFECTS[d]) for d in PRIOR[top] if d not in used]
            if exclude and len(p)==1 and len(ranking)==1:
                return None,ranking,p,track
            return ranking[0] if ranking else None,ranking[:3],p,track
        ranking=choices(p,{t['tag'] for t in track})
        direct=intent('узел',top,top)
        cost=retry if retry is not None and any(t['kind']=='узел' for t in track) else penalty
        if len(track)>=end-2 or p[top]>=.5 or entropy(p[top])-cost>=ranking[0]['bits']:
            return direct,[direct],p,track
        return ranking[0],ranking,p,track
    return plan


SELECTED=[4,0,13,True]
plan=planner(*SELECTED)


def direct_move(model,history):
    started=time.monotonic()
    step,ranking,p,track=plan(tuple(y for q,y in history))
    log=dict(attempts=[],policy='direct',intent=step,ranking=ranking,writer='DPO',
             components={k:round(p[k],6) for k in sorted(p,key=p.get,reverse=True)[:5]})
    if step:
        writer=Screened(model,step['kind'])
        a=dict(action='ask',question=wording(writer,history,step,track,log))
        log.update(attempts=writer.drafts,language_rejections=writer.rejections)
        assert a['question'] in writer.drafts and not problem(a['question'],step['kind'])
    else:
        a=dict(action='guess',hypothesis=verdict(model,p,track,log),evidence=evidence(p,track))
    log.update(action=a,seconds=round(time.monotonic()-started,3))
    return a,log
