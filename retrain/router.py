"""После нескольких прямых отказов сохраняем информативный косвенный вопрос."""
from retrain import direct, adjusted


def conservative(answers):
    n=adjusted.SELECTED[0]
    if len(answers)<n:
        return False
    step,_,_,track=direct.plan(tuple(answers[:n]))
    rejected=sum(t['kind']=='узел' and not t['yes'] for t in track)
    return bool(step and step['kind'] not in ('узел','дефект') and rejected>=2)


def branch(answers):
    return direct if conservative(answers) else adjusted


def plan(answers):
    return branch(answers).plan(answers)


def decide(model,history):
    v=branch(tuple(y for _,y in history))
    action,log=(direct.direct_move if v is direct else adjusted.adjusted_move)(model,history)
    log['policy']='agent'
    return action,log
