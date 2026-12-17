from common import norm
import re

def ask_prompt(kind, topic, recent):
    lines=['Задай игроку один короткий вопрос о загаданной детали. Нужен ответ да или нет. '
           'Включи новую тему дословно. Выведи только вопрос со знаком вопроса.']
    if recent:
        lines.append('Уже выяснили: '+', '.join(k+' — '+('да' if y else 'нет') for k,y in recent[-2:])+'.')
    lines.append('Новая тема ('+kind+'): '+topic+'.')
    return [dict(role='user',content='\n'.join(lines))]


def final_prompt(parts,causes):
    def row(opts):
        return ' | '.join(k+' ['+flag+']' for k,flag in opts)
    return [dict(role='user',content=(
        'Одна гипотеза в формате «Узел — дефект». Бери подтверждённое, иначе вероятное. Исключённое запрещено. Если причина неясна, напиши только узел.'
        +'\nУзлы: '+row(parts)+'\nПричины: '+(row(causes) or 'неизвестны')))]

def summary_name(parts,causes):
    def pick(opts):
        return next((k for v in ['да','вероятно'] for k,flag in opts if v==flag),'')
    k=pick(parts)
    assert k
    return k[:1].upper()+k[1:]+(' — '+pick(causes) if pick(causes) else '')

def question_ok(q,kind,topic):
    if not (8<=len(q)<=115 and q.endswith('?') and q.count('?')==1):return False
    if re.search(r'[^а-яА-ЯёЁA-Za-z0-9 ,?—-]|\b(не|нет|только|проверьте|почему|зачем|когда|где|как|какой|или же)\b',q,re.I):return False
    return (' '+norm(topic)+' ') in (' '+norm(q)+' ') and len(norm(q))>len(norm(topic))
