import React, {useEffect, useLayoutEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowLeft, ArrowRight, Check, ChevronRight, CircleHelp, Files, Folder, List, RotateCcw, Search, Wrench, X} from 'lucide-react'
import '@fontsource/pt-serif/700.css'
import '@fontsource/manrope/600.css'
import '@fontsource/manrope/800.css'
import './style.css'
import Trace, {percent, useTrace} from './Trace.jsx'
import {playTurn} from './transport.js'

const secrets = [
 ['Разрядился аккумулятор','Двигатель не заводится. Стартер не крутит, при попытке пуска слышна серия щелчков. Фары тускнеют. Батарея под капотом, отдельно от двигателя, хранит энергию для пуска.'],
 ['Отказал вентилятор радиатора','В пробке мотор перегревается. На скорости температура в норме. Утечек не видно. Вентилятор под капотом у радиатора, с электромотором.'],
 ['Засорился салонный фильтр','Вентилятор хорошо слышно. Даже на максимальной скорости из всех отверстий в салоне едва дует. Фильтр стоит за бардачком и очищает воздух.'],
 ['Сломан мотор стеклоподъёмника','Одно боковое стекло не двигается. При нажатии на кнопку в двери тихо. Остальные стёкла работают. Электромотор находится внутри двери.'],
 ['Отказал генератор','Автомобиль заводится. На работающем моторе горит значок батареи. При включении обогрева фары тускнеют. Генератор стоит на двигателе под капотом и вырабатывает ток.'],
 ['Перегорела лампа подсветки номера','Задний номер в темноте не освещается. Габариты и другие фонари работают. Лампа стоит снаружи на задней части машины.']
]
function Modal({title,close,children}){
 const ref=useRef(null)
 useEffect(()=>{const el=ref.current;el.showModal();return ()=>el.close()},[])
 return <dialog ref={ref} onCancel={close} onClick={e=>{if(e.target===ref.current)close()}}>
  <section><header><h2>{title}</h2><button className="square" onClick={close} aria-label="Закрыть"><X/></button></header>{children}</section>
 </dialog>
}

const num = n=>String(n).padStart(2,'0')
const moodFor = yes => yes == null ? 'ready' : yes ? 'yes' : 'no'

function Master({mood,avatar=false}) {
  return <span aria-hidden="true" className={'master '+mood+(avatar?' avatar':'')}>
    <span className="portrait"/><i/><i/><i/>
  </span>
}

function Progress({game,busy,reply,outcome}) {
  const [thinking,setThinking]=useState(false)
  useEffect(()=>{
    if(!busy) return
    const timer=setTimeout(()=>setThinking(true),850)
    return ()=>{clearTimeout(timer);setThinking(false)}
  },[busy])
  const final=game.action.action==='guess'
  const mood=outcome!=null?(outcome?'yes':'miss'):final?'idea':
    busy?(thinking?'search':moodFor(reply)):moodFor(game.history.at(-1)?.[1])
  const title=outcome!=null?(outcome?'Дело раскрыто':'Дело не раскрыто'):final?'Моя версия':
    busy?'Ищу зацепку…':'Вопрос '+game.turn+' из '+game.limit
  return <div className="progress">
    <Master key={game.history.length+'-'+mood+'-'+busy} mood={mood}/>
    <strong>{title}</strong>
    <div className="track" aria-hidden="true">{Array.from({length:game.limit},(_,i)=>
      <i key={i} className={i<(final?game.history.length:game.turn)?'filled':''}/>)}</div>
  </div>
}

function Message({mood,children,current}) {
  return <div className={'message'+(current?' current':'')}>
    <Master avatar mood={mood}/><div className="bubble">{children}</div>
  </div>
}

function Answer({yes}) {
  return <div className="reply">{yes?'Да':'Нет'}</div>
}

function Intro({secret,choose,begin}) {
  return <div className="intro">
    <Master mood="ready"/>
    <h2>{secret?secret[0]:'Загадайте неисправность'}</h2>
    <p>{secret?secret[1]:'Я задам до 15 вопросов и попробую угадать, какая деталь вышла из строя и что с ней случилось.'}</p>
    <button className="primary" onClick={begin}>Начать расследование <ArrowRight/></button>
    <button className="plain" onClick={choose}>{secret?<ArrowLeft/>:<Files/>}{secret?'Загадать своё':'Выбрать готовое дело'}</button>
    <small>Учебная игра · Для диагностики обратитесь в сервис</small>
  </div>
}

function App(){
 const [game,setGame]=useState(null), [secret,setSecret]=useState(null)
 const [panel,setPanel]=useState(''), [busy,setBusy]=useState(false), [error,setError]=useState('')
 const [outcome,setOutcome]=useState(null)
 const [all,setAll]=useState(null)
 const lock=useRef(false), last=useRef(), feed=useRef()
 const guess=game?.action.action==='guess', done=outcome!==null
 const trace=useTrace(game)
 const close=()=>setPanel('')
 function reset(){setOutcome(null);setSecret(null);setGame(null);setError('');close()}
 async function play(yes){
   if(lock.current)return
   lock.current=true;setBusy(true);setError('');close();last.current=yes
   try{
     setGame(await playTurn(game,yes))
   }catch(e){setError(e instanceof TypeError?'Нет связи с локальной моделью.':e.message)}
   finally{lock.current=false;setBusy(false)}
 }
 useLayoutEffect(()=>{
   const el=feed.current
   if(el) el.scrollTop=el.scrollHeight
 },[game,busy,done])
 function jump(i){
   close()
   const el=document.getElementById('decision-'+i)
   if(el){
     el.open=true
     el.querySelector('summary').focus({preventScroll:true})
     el.scrollIntoView({block:'start'})
   }
 }
 const showAll=frame=>{setAll(frame);setPanel('all')}
 const history=game?.history || []
 const messages=game?[...history.map(([q])=>q),guess?game.action.hypothesis:game.action.question]:[]
 return <main>
  <header className="bar">
    <div className="top">
      <div className="brand"><span><Wrench/><Search/></span><h1>Дело под капотом</h1></div>
      <nav>
        {game&&<button aria-label="Мой секрет" onClick={()=>setPanel('secret')}><Folder/><span>Мой секрет</span></button>}
        <button aria-label="Как играть" title="Как играть" onClick={()=>setPanel('help')}><CircleHelp/></button>
        {game&&<button aria-label="Начать заново" title="Начать заново" disabled={busy} onClick={()=>setPanel('reset')}><RotateCcw/></button>}
      </nav>
    </div>
  </header>
  {game&&<Progress game={game} busy={busy} reply={last.current} outcome={outcome}/>}
  <div className="feed" ref={feed} role="region" aria-label="Расследование" tabIndex={0}>
   <div className={'thread'+(!game?' start':'')}>
    {!game&&!busy&&!error&&<Intro secret={secret} begin={()=>play()} choose={()=>secret?setSecret(null):setPanel('choose')}/>}
    {messages.map((text,i)=>{
      const current=i===history.length, final=current&&guess
      return <article className="turn" key={i}>
        <Trace index={i} final={final} trace={trace} showAll={showAll} jump={jump}/>
        <Message mood={final?'idea':moodFor(history[i-1]?.[1])} current={current&&!busy}>
          <div className={final?'verdict':'question'} aria-live={current?'polite':'off'}>{text}</div>
          {final&&game.action.evidence?.length>0&&<div className="proof">
            {game.action.evidence.map(n=><button key={n} onClick={()=>jump(n-1)}>{history[n-1][0]} <b>{history[n-1][1]?'Да':'Нет'}</b></button>)}
          </div>}
        </Message>
        {!current?<Answer yes={history[i][1]}/>:(busy||error)&&<Answer yes={last.current}/>}
      </article>
    })}
    {busy&&(game?<Message mood="search"><span className="dots" role="status" aria-label="Мастер обдумывает ответ"><i/><i/><i/></span></Message>
      :<div className="intro" role="status"><Master mood="search"/><h2>Ищу первую зацепку…</h2></div>)}
    {error?<div className="error" role="alert"><p>{error}</p><button className="primary" onClick={()=>play(last.current)}>Повторить</button>
       <button className="plain" onClick={reset}>Сначала</button></div>
    :game&&!busy&&(done?<div className="complete">
      <p>{outcome?'Сошлось!':'На этот раз моя версия не совпала.'} Вопросов задано — {history.length} из {game.limit}.</p>
      <button className="primary" onClick={reset}><RotateCcw/>Новое дело</button>
      <button className="plain" onClick={()=>setPanel('journal')}><List/>Разбор расследования</button>
    </div>:<div className="pair">
      <button className="primary" onClick={()=>guess?setOutcome(true):play(true)}><Check/>{guess?'Угадал':'Да'}</button>
      <button className="secondary" onClick={()=>guess?setOutcome(false):play(false)}><X/>{guess?'Не угадал':'Нет'}</button>
    </div>)}
   </div>
  </div>
  {panel==='help'&&<Modal title="Как играть" close={close}>
   <p>Загадайте деталь и одну неисправность или выберите готовое дело. Отвечайте «Да» или «Нет». Секрет остаётся во вкладке браузера.</p>
   <p>За 15 вопросов или раньше мастер предложит версию. Засчитывайте попадание, если совпали и деталь, и поломка.</p>
   <p>Нажмите «Как выбран вопрос» над любой репликой. Разбор показывает входы и выходы Qwen, включая отвергнутые ответы. Нажмите на прошлый ответ или точку графика, чтобы вернуться к ходу.</p>
   <p>Вес детали отражает согласие с ответами. Чем ниже энтропия, тем уже круг версий. Выигрыш измеряет ожидаемое снижение неопределённости. Вероятность действия показывает выбор модели до фильтрации.</p>
   <button className="primary" onClick={close}>Понятно</button></Modal>}
  {panel==='all'&&<Modal title={'Детали · '+all.candidates.length} close={close}>
    <p>Веса на этом ходу. До округления их сумма равна 100 %.</p>
    {all.candidates.map(([name,v],i)=><div className="row" key={name}><small>{i+1}</small>{name}<b>{percent(v)}</b></div>)}
  </Modal>}
  {panel==='journal'&&<Modal title="Разбор расследования" close={close}>
    {messages.map((msg,i)=><button className="row" key={i} onClick={()=>jump(i)}><small>{num(i+1)}</small>{msg}
      <b>{history[i]?(history[i][1]?'Да':'Нет'):'Итог'}</b><ChevronRight/></button>)}
  </Modal>}
  {panel==='secret'&&!secret&&<Modal title="Мой секрет" close={close}><p>Вы загадали свою неисправность. Детектив знает только ваши ответы.</p>
    <button className="primary" onClick={close}>К расследованию</button></Modal>}
  {panel==='reset'&&<Modal title="Закрыть это дело?" close={close}><p>Ответы текущей партии будут потеряны.</p><button className="primary" onClick={reset}>Начать заново</button><button className="plain" onClick={close}>Продолжить игру</button></Modal>}
  {panel==='choose'&&<Modal title="Выберите секрет" close={close}><p>Детектив не увидит, какое дело вы выбрали.</p>{secrets.map((s,i)=><button onClick={()=>{setSecret(s);close()}} className="row" key={s[0]}><small>{num(i+1)}</small>{s[0]}<ChevronRight/></button>)}</Modal>}
  {panel==='secret'&&secret&&<Modal title={secret[0]} close={close}><p>{secret[1]} Всё остальное работает как обычно.</p><button className="primary" onClick={close}>К расследованию</button></Modal>}

 </main>
}
createRoot(document.getElementById('root')).render(<App/>)
