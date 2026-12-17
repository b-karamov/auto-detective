"""Данные хода для чата. Включаем входы и выходы модели без локальных путей."""
import math
from retrain import search as base, direct as direct_policy, adjusted as adjusted, router as router
def describe(p):
    ordered=sorted(p,key=p.get,reverse=True)
    h=-sum(w*math.log2(w) for w in p.values() if w>0)
    return dict(candidates=[[k,round(p[k],8)] for k in ordered],entropy=round(h,4))


def component_frame(policy,history):
    bits=tuple(y for _,y in history)
    step,ranking,p,track=policy.plan(bits)
    top=max(p,key=p.get)
    seen={t['tag']:t['yes'] for t in track if t['kind']=='дефект'}
    causes=[dict(topic=base.DEFECTS[k],yes=seen.get(k)) for k in base.PRIOR[top]]
    has_part=len(p)==1
    frame=describe(p)
    frame.update(domain='Узлы',confirmed=has_part)
    if not step:
        chosen=next((x for x in causes if x['yes']),None)
        remaining=[x for x in causes if x['yes'] is None]
        if chosen:
            reason='Игрок подтвердил причину.'
        elif has_part and len(remaining)==1:
            reason='В каталоге осталась одна причина. Вывод по исключению.'
        elif len(history)==base.CAP:
            reason='Достигнут лимит. Версия строится по собранным ответам.'
        else:
            reason='Все причины из списка отвергнуты. Можно назвать только узел.'
        frame.update(phase='Гипотеза',reason=reason,causes=causes)
    elif step['kind']=='дефект':
        frame.update(phase='Проверка причины',causes=causes,
                     reason=('Узел подтверждён.' if has_part else 'Пора проверить причину для лидера.')+
                     ' Причины идут в порядке приоритета из каталога.')
    else:
        refined=policy is adjusted and len(track)>=adjusted.SELECTED[0]
        ranks=(adjusted if refined else base).choices(p,{t['tag'] for t in track})
        n=len(set(base.FEATURES)-base.COMPOUND-{t['tag'] for t in track})
        direct=step['kind']=='узел'
        if policy in (direct_policy,adjusted):
            start,penalty,end,_=direct_policy.SELECTED
            if refined:
                _,end,penalty,force=adjusted.SELECTED
            else:
                force=end-2
            if len(track)>=force:
                reason='Оставляем время на причину. Проверяем лидера напрямую.'
            elif len(track)<start:
                reason='Сначала сравниваем признаки по ожидаемому выигрышу информации.'
            elif p[top]>=.5:
                reason='У лидера не меньше половины веса. Проверяем его напрямую.'
            elif refined:
                reason=('Веса пересчитаны. '+
                        ('Преимущество прямой проверки не меньше 0,06 бита.' if direct
                         else 'Выбран признак. Для прямой проверки нужен перевес в 0,06 бита.'))
            else:
                reason=('Проверка лидера даёт не меньше информации, чем лучший косвенный вопрос.' if direct
                        else 'Лучший признак информативнее прямой проверки.')
            if len(track)>=start:
                frame['direct']=dict(topic=top,bits=round(base.entropy(p[top]),6))
        else:
            reason='Проверяем лидера.' if direct else 'Выбран самый информативный доступный признак.'
        frame.update(phase='Проверка узла' if direct else 'Поиск узла',reason=reason,
                     features=n,ranks=ranks,directChosen=direct)
    return frame


def trajectory(game,logs):
    history=game['history']
    frames=[]
    for i,log in enumerate(logs):
        name=log.get('policy')
        action=log['action']
        if name == 'qwen':
            row = dict(log['frame'])
            policy = None
        else:
            policy=router.branch(tuple(y for q,y in history[:i]))
        if policy:
            row=component_frame(policy,history[:i])
            if name=='agent' and i==adjusted.SELECTED[0] and policy is direct_policy:
                row['reason']='Несколько прямых отказов. Выбираем косвенный признак без пересчёта весов.'
            if policy is adjusted and i==adjusted.SELECTED[0] and not row['confirmed'] and not row['reason'].startswith('Веса'):
                row['reason']='Веса пересчитаны с учётом неоднозначных признаков. '+row['reason']
            if log.get('writer')=='DPO · уточнение финала':
                row['reason']+=' Модель повторно сформулировала ответ с причиной.'
        row.update(prompt=log.get('prompt'), generations=log.get('generations',[]),
                   evidence=action.get('evidence',[]),
                   text=action.get('question') or action.get('hypothesis'),answer=history[i][1] if i<len(history) else None,
                   final=action['action']=='guess',topic=(log.get('intent') or {}).get('topic'),
                   writer=log.get('writer','Qwen'),seconds=round(log.get('seconds',0),2),
                   drafts=len(log.get('attempts',[])))
        frames.append(row)
    return dict(policy=logs[-1].get('policy'),frames=frames)
