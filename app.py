"""Локальный сервер игры и визуализация партии."""
import asyncio,logging,secrets,time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated
from fastapi import FastAPI,HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import Field,StrictBool
from pydantic import BaseModel, ConfigDict
from fastapi import Response
from common import FINAL, RK2
from retrain.router import decide
from retrain.search import CAP as MAX_TURNS
from retrain.trace import trajectory
import os,re

def present(action,log):
    # Отклоняем оборванный финал перед показом игроку.
    if action.get('action')!='guess':return action
    def usable(s):
        s=s.strip()
        return (3<=len(s)<=170 and not re.search(r'[{}?一-鿿]|\bили\b|\bлибо\b|\b(?:не|в|на|при|из|от|к|для|с|и|под)$',s,re.I)
                and s.casefold() not in {'поломка','неисправность','износ','нарушение','отказ','сбой','проблема','нет','да'})
    if usable(action['hypothesis']):return action
    ranked=sorted(zip(log.get('confidence',[]),log.get('finalists',[])),reverse=True)
    for _,candidate in ranked:
        if usable(candidate):return dict(action,hypothesis=candidate[0].upper()+candidate[1:])
    raise ValueError('Выбор версии прерван')

class Empty(BaseModel):
    model_config=ConfigDict(extra='forbid')
class Answer(Empty):
    turn:Annotated[int,Field(strict=True,ge=1,le=MAX_TURNS)]
    yes:StrictBool

class Backend:
    def __init__(self):
        mode = os.environ.get("DETECTIVE_POLICY", "auto")
        if mode == "auto":
            config = FINAL / "agent" / "deployment.json"
            if config.exists():
                import json
                mode = json.loads(config.read_text())["mode"]
        self.player = None
        if mode in ("dpo", "sft", "base"):
            from retrain.player import Player
            self.player = Player(mode)
            return
        from local_model import Local
        self.model=Local()
        self.model.use(RK2/'training/mps/clear/adapter')

    def play(self,h):
        from local_model import mx
        from common import SEED
        # Номер хода задаёт воспроизводимое начальное состояние генератора.
        mx.random.seed(SEED+len(h))
        for attempt in range(2):
            action,log=decide(self.model,h)
            try:return present(action,log),log
            except ValueError:
                if attempt:raise
                mx.random.seed(SEED+100+len(h))

def create(factory=Backend):
    @asynccontextmanager
    async def lifetime(app):
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='inference') as pool:
            app.state.pool=pool
            app.state.games={}
            app.state.engine=await asyncio.get_running_loop().run_in_executor(pool,factory)
            yield
    app=FastAPI(lifespan=lifetime,docs_url=None,redoc_url=None,openapi_url=None)
    async def step(sid,h,logs):
        try:
            player = getattr(app.state.engine, "player", None)
            call = (player.play, h, logs) if player else (app.state.engine.play, h)
            a,log=await asyncio.get_running_loop().run_in_executor(
                app.state.pool,*call)
            if len(h)>=MAX_TURNS and a['action']!='guess':raise RuntimeError('Expected final answer')
        except Exception as e:
            logging.exception('Inference failed')
            raise HTTPException(503,'Не удалось выбрать ход. Повторите попытку.') from e
        game=dict(id=sid,policy=log.get("policy"),turn=min(MAX_TURNS,len(h)+1),limit=MAX_TURNS,action=a,history=h)
        steps=logs+[log]
        if a['action']=='guess':
            public=('seconds','policy','intent','writer','ranking','components')
            game['report']=[{key:x[key] for key in public if key in x} for x in steps]
        app.state.games[sid]=dict(game=game,logs=steps,stamp=time.monotonic(),lock=asyncio.Lock())
        return game

    def routes(path):
        @app.post(path)
        async def begin(body:Empty):
            now=time.monotonic()
            store=app.state.games
            for key,entry in list(store.items()):
                if now-entry['stamp']>7200 and not entry['lock'].locked():store.pop(key,None)
            if len(store)>=200:store.pop(next(iter(store)))
            return await step(secrets.token_urlsafe(18),[],[])

        def lookup(sid):
            value=app.state.games.get(sid)
            if value is None:raise HTTPException(404,'Дело истекло. Начните заново.')
            return value

        @app.post(path+'/{sid}')
        async def answer(sid:str,body:Answer):
            entry=lookup(sid)
            async with entry['lock']:
                g=entry['game']
                if lookup(sid) is not entry or g['turn']!=body.turn or g['action']['action']!='ask':
                    raise HTTPException(409,'Этот ход уже сделан.')
                h=g['history']+[[g['action']['question'],body.yes]]
                return await step(sid,h,entry['logs'])

        @app.get(path+'/{sid}')
        async def recover(sid:str):return lookup(sid)['game']

        @app.get('/trace/game/{sid}')
        async def trace(sid:str,response:Response):
            state=lookup(sid)
            response.headers['Cache-Control']='no-store'
            return trajectory(state['game'],state['logs'])

    routes('/api/game')
    app.mount('/',StaticFiles(directory=FINAL/'application/dist',html=True))
    return app

app=create()
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get("DETECTIVE_PORT","8717")))
