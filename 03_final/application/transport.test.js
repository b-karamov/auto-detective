import test from 'node:test'
import assert from 'node:assert/strict'
import {playTurn} from './src/transport.js'

test('identical answers produce the same requests, ignoring extra local state', async () => {
  for (const secret of ['аккумулятор', 'зеркало', undefined]) {
    const requests = []
    const send = async (url, opts) => {
      requests.push([url, opts.method || 'GET', opts.body])
      return {ok:true, json:async () => ({turn:1, id:'random', action:{action:'ask'}})}
    }
    const game = await playTurn(null, undefined, send)
    await playTurn({...game, secret, history:[['local',true]]},false,send)
    assert.deepEqual(requests, [
      ['/api/game','POST','{}'],
      ['/api/game/random','GET',undefined],
      ['/api/game/random','POST','{"yes":false,"turn":1}']
    ])
  }
})
