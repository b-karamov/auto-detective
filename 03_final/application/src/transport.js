// Секрет остаётся у игрока. Передаются только ответ и номер хода.
export async function playTurn(game, yes, send = fetch) {
  const url = '/api/game' + (game ? '/' + game.id : '')
  if (game) {
    const check = await send(url, {cache:'no-store'})
    if (check.ok) {
      const current = await check.json()
      if (current.turn !== game.turn || current.action.action === 'guess') return current
    }
  }
  const body = game ? {yes, turn:game.turn} : {}
  const response = await send(url, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  })
  if (!response.ok) throw Error(response.status === 404 ? 'Дело истекло. Начните заново.' : 'Пока не удалось получить ход.')
  return response.json()
}
