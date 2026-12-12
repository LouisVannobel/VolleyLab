import assert from 'node:assert/strict'
import test from 'node:test'
import { analysisFrame, mediaFrame, seekTime } from '../src/time.js'

test('a paused seek lands inside the exact frame sampled by the decoder', () => {
  for (const [mediaFps, fps, start, indices] of [
    [24, 24, 0.36, [9, 10, 11, 12, 13]],
    [24, 12, 1 / 48, [1, 3, 5, 7, 9]],
    [30, 24, 0.36, [11, 12, 13, 15, 16]],
  ]) {
    const view = { mediaFps, start }
    indices.forEach((index, k) => {
      assert.equal(mediaFrame(view, k, fps), index)
      const position = seekTime(view, k, fps) * mediaFps
      assert.ok(position > index && position < index + 1)
    })
  }
})

test('playback holds the previous overlay until the next analysed video frame appears', () => {
  const view = { mediaFps: 30, start: 0.36 }
  const presented = [11, 12, 13, 14, 15, 16].map((i) => Math.floor((i * 1e6) / 30) / 1e6)
  assert.deepEqual(
    presented.map((s) => analysisFrame(view, s, 24)),
    [0, 1, 2, 2, 3, 4],
  )
})
