"""Проверка выбранных ходов и расчёт метрик по разметке партий."""
from common import load,FINAL
from retrain.router import plan

def evaluate():
    folder=FINAL/'evaluation'
    cases={r['id']:r for r in load(folder/'key.jsonl')}
    games=load(folder/'games.jsonl')
    assert len(cases)==len(games)==24
    assert {g['id'] for g in games}==set(cases)
    rows=[]
    for g in games:
        h=g['history']
        assert 0<len(h)<=15 and len(g['steps'])==len(h)+1
        for i,step in enumerate(g['steps']):
            intent,ranking,_,_=plan(tuple(a for _,a in h[:i]))
            assert step['intent']==intent and step['ranking']==ranking
            assert (intent is None)==(i==len(h))
        judge=g['judge']
        assert judge['reason'] and (judge['hit'] or not judge['mechanism'])
        case=cases[g['id']]
        rows.append(dict(Дело=case['label'],Группа=case['split'],Гипотеза=g['guess'],
                         Вопросов=len(h),Узел=judge['hit'],Точно=judge['mechanism'],Оценка=judge['reason']))
    return rows

if __name__=='__main__':
    rows=evaluate()
    for k in ['Узел','Точно','Вопросов']:
        print(k,sum(r[k] for r in rows))
