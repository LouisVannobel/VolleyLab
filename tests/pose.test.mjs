import test from 'node:test'
import assert from 'node:assert/strict'
import { angles, poseCsv } from '../src/pose.js'

test('2D angles ignore scores and missing joints stay unmeasured', () => {
  const points = [[1, 0, 0.4], null, [0, 0, 0.9], null, [0, 1, 0.6]]
  assert.deepEqual(angles(points, false), [90, null, null, null])
  points[4] = [0, 0, 0.6]
  assert.equal(angles(points, false)[0], null)
})

test('camera pixels and triangulated positions occupy distinct columns', () => {
  const poses = {
    joints: ['wristLeft'],
    views: [{ A3: [null, [[80, 12, 0.87]]] }],
    space: { A3: [null, [[1, -2, 3]]] },
  }
  const [, screen, court] = poseCsv({ poses, fps: 10 }).split('\r\n')
  assert.equal(screen, '0,1000;A3;1;wristLeft;80,000;12,000;0,870;;;;')
  assert.equal(court, '0,1000;A3;;wristLeft;;;;1,000;-2,000;3,000;')
})

test('CSV angles match the chart in 2D and 3D and leave partial limbs blank', () => {
  const points = [[0.5, 0, 1], null, [0, 0, 0.5], null, [0, 0.5, 1]]
  const track = { A1: [points, null, points.slice(0, 3)] }
  const poses = { joints: ['shoulder', null, 'elbow', null, 'wrist'], views: [track], space: track }
  const exported = poseCsv({ poses, fps: 10 })
    .split('\r\n')
    .filter((row) => row.includes(';elbow;'))
    .map((row) => row.split(';').at(-1))
  assert.deepEqual(exported, ['90', '', '60', ''])
  assert.equal(angles(points, true)[0], 60)
})
