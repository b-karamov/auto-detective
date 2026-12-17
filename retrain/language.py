"""Проверка формулировки вопроса перед показом игроку."""
import re

AGREEMENT=re.compile(
    r'\b(?:деталь (?:должен|связан|расположен|подключен|установлен)|'
    r'узел (?:должна|связана|расположена|подключена|установлена)|'
    r'(?:должен|связан|расположен) ли (?:эта )?деталь|'
    r'(?:должна|связана|расположена) ли (?:этот )?узел)\b')
def problem(text,kind):
    s=' '.join(text.lower().replace('ё','е').split())
    if AGREEMENT.search(s):return 'согласование'
    if kind=='дефект' and re.search(r'\b(?:деталь|узел|компонент|агрегат)\s*[-—:]',s):
        return 'поломка вместо узла'
    if kind=='функция' and re.search(r'\b(?:нужна|нужен|необходима|необходим)\b.*\bчтобы\b',s):
        return 'необходимость вместо действия'
    if kind=='узел' and re.match(r'существует\b',s):return 'существование вместо идентификации'
    return None

class Screened:
    """Проверяем текст без редактирования ответа модели."""
    def __init__(self,model,kind):
        self.model=model
        self.kind=kind
        self.drafts=[]
        self.rejections=[]
        self.generations=[]
    @property
    def name(self):return self.model.name
    def use(self,*args):return self.model.use(*args)
    def gen(self,chats,temp,limit):
        batch=self.model.gen(chats,temp,limit)
        results=[]
        for chat,text in zip(chats,batch,strict=True):
            q=text.strip(' "«»')
            rejection=problem(q,self.kind)
            self.generations.append(dict(
                prompt=chat[0]['content'], output=text,
                adapter='base' if self.name=='base' else 'DPO',
                reason=rejection, accepted=False))
            self.drafts.append(q)
            if rejection:self.rejections.append(dict(index=len(self.drafts)-1,reason=rejection))
            results.append('' if rejection else text)
        return results
