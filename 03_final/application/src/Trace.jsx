import React, {useEffect, useLayoutEffect, useRef, useState} from 'react'
import {Check, ChevronDown, ChevronRight, Copy, Network, X} from 'lucide-react'
import './trace.css'

const number = (x, digits=2) => x.toFixed(digits).replace('.', ',')
export const percent = x => (x > 0 && x < .00005 ? '<0,01' : x < 1 && x > .99995 ? '>99,99' : number(x * 100)) + ' %'

function topicLabel(topic,kind) {
  const short = {
    'трансмиссией':'Трансмиссия', 'электрооборудованием':'Электрооборудование',
    'подключаться к проводам':'Подключение к проводам',
    'контактировать с технической жидкостью':'Контакт с жидкостью'
  }
  if (short[topic]) return short[topic]
  return kind==='связь' ? 'Связь с '+topic : topic
}

export function useTrace(game) {
  const [trace, setTrace] = useState(null)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (!game) return
    const controller = new AbortController()
    async function read() {
      const res = await fetch('/trace/game/' + game.id, {cache:'no-store',signal:controller.signal})
      if (!res.ok) throw Error()
      const {frames} = await res.json()
      if (frames.length !== game.history.length + 1) throw Error()
      if (!controller.signal.aborted) setTrace({game,frames})
    }
    read().catch(() => {
      if (!controller.signal.aborted) setTrace({game,error:true})
    })
    return () => controller.abort()
  }, [game,retry])
  return {
    frames: trace?.game.id === game?.id ? trace?.frames : null,
    error: trace?.game === game && trace.error,
    reload: () => {setTrace(null); setRetry(x => x+1)}
  }
}

function Prompt({text}) {
  const [status,setStatus] = useState('')
  const timer = useRef()
  useEffect(() => () => clearTimeout(timer.current), [])
  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setStatus('Скопировано')
    } catch {setStatus('Выделите текст вручную')}
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setStatus(''), 1800)
  }
  return <div className="prompt">
    <pre>{text}</pre>
    <button aria-label="Скопировать вход модели" title="Скопировать" onClick={copy}>
      {status==='Скопировано' ? <Check/> : <Copy/>}
    </button>
    {status && <span role="status">{status}</span>}
  </div>
}

function Entropy({frames, jump}) {
  const values = frames.map(f => f.entropy)
  const current = values.at(-1), previous = values.at(-2)
  const max = Math.max(...values), min = Math.min(...values)
  const points = values.map((v,i) => [7+i*106/Math.max(1,values.length-1),6+35*(max-v)/Math.max(.01,max-min)])
  const coords = points.map(p => p.join(',')).join(' ')
  return <div className="entropy">
    <svg viewBox="0 0 120 48" aria-label="График энтропии по ходам">
      <polygon points={'7,48 '+coords+' '+points.at(-1)[0]+',48'} fill="currentColor" opacity=".1"/>
      <polyline points={coords} fill="none" stroke="currentColor" strokeWidth="2"/>
      {points.map(([x,y],i) => <circle key={i} cx={x} cy={y} r={i===points.length-1?3.5:2.6}
        fill="currentColor" onClick={()=>jump(i)}><title>{'Ход '+(i+1)+' · '+number(values[i])+' бит'}</title></circle>)}
    </svg>
    <span>Энтропия<strong>{previous!=null && number(previous)+' → '}{number(current)} бит</strong></span>
  </div>
}

function AgentState({frames,showAll,jump}) {
  const f = frames.at(-1), top = f.candidates.slice(0,5)
  return <>
    <h3>01 <span>Состояние агента</span></h3>
    <div className="state-grid">
      <section>
        <h4>Ответы игрока</h4>
        <div className="past">
          {frames.length===1 && <span>Ответов пока нет</span>}
          {frames.slice(0,-1).map((step,i) => <button key={i} title={step.text} onClick={()=>jump(i)}>
            {topicLabel(step.topic || step.text,step.options?.find(o=>o.selected)?.kind)} · <b className={step.answer?'positive':'negative'}>{step.answer?'Да':'Нет'}</b>
          </button>)}
        </div>
        <Entropy frames={frames} jump={jump}/>
      </section>
      <section>
        <h4><button onClick={()=>showAll(f)}>{top.length<5?'Деталей · '+top.length:'Топ-5 из '+f.candidates.length+' деталей'}<ChevronRight/></button></h4>
        {top.map(([name,weight]) => <div className="weight" key={name}>
          <span>{name}</span><Meter value={weight/top[0][1]}/><b>{percent(weight)}</b>
        </div>)}
      </section>
    </div>
  </>
}

function Meter({value}) {
  return <span className="meter" aria-hidden="true"><i style={{width:100*value+'%'}}/></span>
}

function Decision({f}) {
  if (!f.options) return <>
    <h3>02 <span>Выбор агента</span></h3>
    <p>{f.reason}</p>
    {f.ranks?.map(r=><p key={r.tag}>{r.topic} · {number(r.bits,3)} бит</p>)}
    {f.causes?.map(c=><p key={c.topic}>{c.topic} · {c.yes===null?'Не проверено':c.yes?'Да':'Нет'}</p>)}
  </>
  const selected = f.options.find(o=>o.selected)
  const best = f.options.reduce((a,b)=>a.probability>=b.probability?a:b)
  const excluded = f.options.filter(o=>!o.allowed || o.failed).length
  return <>
    <h3>02 <span>Qwen · Выбор действия</span></h3>
    <h4>Вход модели</h4>
    {f.prompt ? <Prompt text={f.prompt}/> : <p>Вход не записан. Перезапустите сервер игры.</p>}
    <div className="choices">
      <div className="choice labels"><span>Действие</span><span>Выигрыш, бит</span><span>Вероятность</span></div>
      {f.options.map(o=><div key={o.letter} className={'choice'+(o.selected?' selected':'')+(!o.allowed||o.failed?' excluded':'')}>
        <div className="opt">
          {o.selected?<Check/>:!o.allowed||o.failed?<X/>:<i/>}
          <b>{o.letter}</b><span>{o.kind==='ответ'?'Ответить · ':o.kind==='дефект'?'Уточнить · ':o.kind==='узел'?'Проверить · ':''}{topicLabel(o.topic,o.kind)}
          {o.failed && <small>Не удалось сформулировать вопрос</small>}</span>
        </div>
        <span>{o.bits==null?'—':number(o.bits,3)}</span>
        <span className="probability"><Meter value={o.probability}/><b>{percent(o.probability)}</b></span>
      </div>)}
    </div>
    <div className="result-line"><b>Выход · {best.letter}{best!==selected?' → выбран '+selected.letter:''}</b>
      <span>Исключено {excluded} из {f.options.length}</span></div>
    {excluded>0 && <p className="note">Вероятности до фильтрации. {f.options.some(o=>!o.allowed) && 'Зачёркнутые гипотезы противоречат ответам игрока.'}</p>}
  </>
}

function Wording({f}) {
  const attempts = f.generations || []
  return <>
    <h3>03 <span>{f.final?'Итоговая гипотеза':'Qwen · Генерация вопроса'}</span></h3>
    {attempts.map((d,i)=><section className="draft" key={i}>
      <div className="result-line"><b>Попытка {i+1}{d.adapter==='base'?' · без адаптера':''}</b>
        {d.accepted ? <span className="badge ok">Принято</span> :
          <span className="badge reject">Отклонено · {d.reason==='согласование'?'ошибка согласования':d.reason}</span>}
      </div>
      <Prompt text={d.prompt}/>
      <div className="output">{d.accepted?<Check className="positive"/>:<X className="negative"/>}<span>{d.output || 'Пустой ответ'}</span></div>
    </section>)}
    {f.final && <>
      {f.options && <p>Сервер показывает текст выбранной гипотезы. Отдельной генерации фразы нет.</p>}
      <div className="output"><Check className="positive"/>{f.text}</div>
      {!!f.evidence?.length && <p>Ответы в поддержку версии · {f.evidence.join(', ')}</p>}
    </>}
    {!f.final && attempts.length===0 && <p>{f.text}</p>}
  </>
}

export default function Trace({index,trace,final,showAll,jump}) {
  const f = trace.frames?.[index]
  const [open,setOpen] = useState(false)
  const id = 'decision-'+index
  const panel = useRef(null)
  const loaded = Boolean(f)
  useLayoutEffect(()=>{
    if(open && loaded) panel.current.scrollIntoView({block:'start'})
  },[open,loaded])
  return <details className="inspector" id={id} ref={panel} onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary><ChevronDown/><Network/>{final?'Как выбрана гипотеза':'Как выбран вопрос '+(index+1)}
      <span className="model">Qwen3-4B</span><ChevronRight/></summary>
    {open && (trace.error ? <button className="plain" onClick={trace.reload}>Не удалось загрузить разбор. Повторить</button>
    : !f ? <p>Загружаю ход…</p> : <>
      <AgentState frames={trace.frames.slice(0,index+1)} showAll={showAll} jump={jump}/>
      <Decision f={f}/>
      <Wording f={f}/>
      <h3>04 <span>Техническая информация</span></h3>
      <div className="metrics">
        <span>Адаптер выбора<b>{f.mode?.toUpperCase() || 'Алгоритм'}</b></span>
        <span>Адаптер текста<b>{f.final&&f.options?'—':f.writer}</b></span>
        <span>Время хода<b>{number(f.seconds)} с</b></span>
        <span>Попыток<b>{f.generations?.length || f.drafts}</b></span>
      </div>
    </>)}
  </details>
}
