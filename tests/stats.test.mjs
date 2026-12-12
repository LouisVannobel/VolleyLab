import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { trackStats, partAt, segments } from '../src/stats.js'
import { chart, heatmap } from '../src/charts.js'
import { ballCsv, csv, summaryCsv } from '../src/csv.js'
import { trackLabel } from '../src/review.js'

// Exports contain numbers and fixed labels, without quoted delimiters.
function csvRecords(text, lastColumn) {
  const [header, ...lines] = text.replace(/^\uFEFF/, '').split('\r\n')
  const labels = header.split(';')
  if (lastColumn) assert.equal(labels.at(-1), lastColumn)
  return lines.map((line) => {
    const cells = line.split(';')
    assert.equal(cells.length, labels.length, line)
    return Object.fromEntries(labels.map((label, i) => [label, cells[i]]))
  })
}

test('per-camera export preserves offsets, sampled frames and missing detections', () => {
  const d = {
    n: 2,
    fps: 10,
    views: [
      { start: 2, offset: 120, mediaFps: 30, ball: [null, [1, 2, 0.8]] },
      { start: 0.36, mediaFps: 24, ball: [null, null] },
    ],
  }
  const rows = csvRecords(ballCsv(d))
  assert.deepEqual(
    rows.map((r) => r.image_video),
    ['60', '9', '63', '11'],
  )
  assert.equal(rows[2].temps_fichier_s, '122,1000')
  assert.equal(rows[2].x_px, '1,00')
  assert.equal(rows[3].x_px, '')
  assert.equal(rows[3].y_px, '')
})

test('arc-assisted observations stay distinct in each camera export', () => {
  const d = {
    n: 2,
    fps: 24,
    views: [
      { start: 0, ball: [[10, 11, 0.3], null], ballSearch: [0] },
      { start: 0, ball: [[3, 5, 0.8], null] },
    ],
  }
  const rows = csvRecords(ballCsv(d), 'recherche_arc')
  assert.deepEqual(
    rows.map((r) => r.recherche_arc),
    ['1', '0', '', ''],
  )
})

function rally(id, path, fps) {
  return { players: [{ id, path }], fps, n: path.length, ball: Array(path.length).fill(null) }
}

const path = [[1, 0, 1], [1.5, 0, 0], [2, 0, 1], null, null, [8, 0, 1], [8, 0.25, 1]]
const sample = rally('B1', path, 12)

test('screen tracks use pixels, never court units or height', () => {
  const image = {
    ...sample,
    imageOnly: true,
    views: [{ ball: [[602, 115, 0.8], null, null, null, null, null, null] }],
  }
  const lines = csv(image).split('\r\n')
  assert.match(lines[0], /x_px;y_px/)
  assert.ok(lines.every((line) => line.split(';').length === 6))
  assert.match(lines[2], /ballon;602,00;115,00;detection;/)
  assert.doesNotMatch(summaryCsv(image), /distance|vitesse|hauteur/)
  const stats = trackStats(path, sample.fps, true)
  assert.equal(stats.parts[0].duration, 0.25)
  assert.ok(!('distance' in stats.parts[0]))
})
test('a break separates distances and never creates a velocity', () => {
  const m = trackStats(path, sample.fps)
  assert.deepEqual(segments(path), [
    [0, 3],
    [5, 7],
  ])
  assert.equal(m.coverage, 57)
  assert.equal(partAt(m, 3).distance, 1)
  assert.equal(partAt(m, 5).distance, 0.25)
  assert.equal(partAt(m, 6).peak, null)
  assert.equal(partAt(m, 6).mean, 3)
})
test('both CSV files identify the same portions and keep missing values empty', () => {
  const summary = csvRecords(summaryCsv(sample))
  assert.deepEqual(
    summary.map((s) => s.distance_m),
    ['1,00', '0,25'],
  )
  assert.equal(summary[1].pointe_m_s, '')
  assert.equal(summary[0].distance_entre_detections_m, '')
  assert.equal(summary[1].distance_entre_detections_m, '0,25')
  assert.equal(summary[0].detections_pointe, '')
  assert.equal(summary[1].portion, '2')
  assert.equal(summary[1].debut_s, '0,4167')
  const player = csvRecords(csv(sample)).filter((r) => r.id === 'B1')
  assert.deepEqual(
    player.map((r) => r.portion),
    ['1', '1', '1', '', '', '2', '2'],
  )
  assert.equal(player[5].temps_s, summary[1].debut_s)
  assert.equal(player[3].x_m, '')
  assert.equal(player[3].y_m, '')
})

test('a shirt belongs to one track portion, including zero and video-only tracks', () => {
  const players = [...sample.players, { id: 'B2', path }]
  const review = { shirts: [{ id: 'B1', start: 5, number: 0 }] }
  assert.ok(!summaryCsv(sample).includes('maillot'))
  for (const imageOnly of [false, true]) {
    const rows = csvRecords(summaryCsv({ ...sample, players, imageOnly, review }))
    assert.deepEqual(
      rows.map((s) => s.maillot),
      ['', '0', '', ''],
    )
  }
})

test('a shirt label appears only on its assigned portion of the track', () => {
  const player = { id: 'B4', segments: segments(path) }
  const review = { shirts: [{ id: 'B4', start: 5, number: 17 }] }
  assert.equal(trackLabel(review, player, 2), 'B4')
  assert.equal(trackLabel(review, player, 4), 'B4')
  assert.equal(trackLabel(review, player, 5), 'B4 · 17')
})

test('a disputed identity separates distances, peak windows and shirt labels in both exports', () => {
  const path = Array.from({ length: 16 }, (_, i) => [i < 8 ? 0 : 0.1, 0, 1])
  const data = {
    ...rally('A1', path, 12),
    review: { shirts: [{ id: 'A1', start: 0, number: 4 }] },
    identityChecks: [{ ids: ['A1', 'A6'], frame: 8 }],
  }
  const parts = csvRecords(summaryCsv(data), 'maillot')
  assert.deepEqual(
    parts.map((r) => [r.distance_m, r.pointe_m_s, r.maillot]),
    [
      ['0,00', '0,00', '4'],
      ['0,00', '0,00', ''],
    ],
  )
  const positions = csvRecords(csv(data), 'portion').filter((r) => r.id === 'A1')
  assert.equal(positions[7].portion, '1')
  assert.equal(positions[8].portion, '2')
})

test('portions retain their frame indices after leading and internal gaps', () => {
  const points = [null, ...path, null]
  const track = trackStats(points, 24)
  assert.deepEqual(segments(points), [
    [1, 4],
    [6, 8],
  ])
  assert.equal(partAt(track, 5).index, 0)
  assert.equal(partAt(track, 6).index, 1)
  assert.equal(partAt(track, 8).index, 1)
  assert.equal(partAt(trackStats([null, null], 12), 1), undefined)
})

test('Belgorod retains its original frame indices', { skip: process.env.VOLLEY_RECORDINGS !== '1' }, () => {
  const data = JSON.parse(readFileSync('work/belgorod.rally.json', 'utf8'))
  const pl = data.players.find((p) => p.id === 'A1')
  assert.deepEqual(segments(pl.path), [
    [2, 47],
    [116, 214],
    [227, 243],
  ])
  assert.equal(partAt(trackStats(pl.path, data.fps), 116).index, 1)
})

test('a peak requires two detected endpoints and at least two thirds direct samples', () => {
  const run = (flags) =>
    trackStats(
      flags.map((flag, i) => [i / 10, 0, flag]),
      15,
    ).parts[0]
  for (const flags of [
    [0, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 0],
    [1, 0, 0, 0, 1, 1],
  ]) {
    const m = run(flags)
    assert.equal(m.peak, null)
    assert.equal(m.peakStart, null)
    assert.equal(m.peakDetections, null)
    assert.equal(m.peakGapStart, null)
    assert.equal(m.reliableWindows, 0)
    assert.equal(m.possibleWindows, 1)
    assert.equal(m.distance, 0.5)
  }
  const mixed = run([1, 0, 0, 1, 1, 1])
  assert.equal(mixed.peak, 1.5)
  assert.equal(mixed.peakDetections, 4)
  assert.equal(mixed.assistedDistance, 0.3)
  assert.equal(mixed.peakStart, 0)
  assert.equal(mixed.peakEnd, 5)
})

test('a faster interval with too few detections can be reviewed without replacing the peak', () => {
  const path = [
    null,
    ...[0, 0.5, 1, 1.5, 2, 2.25, 2.5, 2.75, 3].map((x) => [x, 0, x === 0 || x >= 2 ? 1 : 0]),
  ]
  const m = trackStats(path, 12).parts[0]
  assert.equal(m.peak, 3)
  assert.equal(m.peakStart, 5)
  assert.equal(m.peakGapStart, 1)
  const [row] = csvRecords(summaryCsv(rally('B6', path, 12)))
  assert.equal(row.debut_intervalle_rapide_ecarte_s, '0,0833')
  assert.equal(row.detections_pointe, '5')
  assert.equal(row.distance_entre_detections_m, '1,00')
  assert.equal(row.distance_avec_interpolation_m, '2,00')
  const constantSpeed = path.map((p, i) => p && [i / 4, 0, p[2]])
  assert.equal(trackStats(constantSpeed, 12).parts[0].peakGapStart, null)
})

test('a 10 m/s step stays excluded after translating the same path on court', () => {
  for (const from of [0, 1]) {
    const path = [[from, 0, 1], ...Array(8).fill([from + 0.4, 0, 1])]
    const [row] = csvRecords(summaryCsv(rally('B1', path, 25)))
    const map = heatmap({ id: 'B1', path: path.slice(0, 2) }, '#00f', 25)
    assert.doesNotMatch(map, /M[\d.,-]+ L/)
    assert.equal(row.pas_ecartes, '1')
    assert.equal(row.distance_m, '0,00')
    assert.equal(row.pointe_m_s, '')
  }
})

test('a rejected step invalidates every crossing window and no later window', () => {
  const points = [0, 0.1, 1.1, 1.2, 1.3, 1.4].map((x) => [x, 0, 1])
  const m = trackStats([null, ...points], 10).parts[0]
  assert.equal(m.rejectedSteps, 1)
  assert.equal(m.peakGapStart, null)
  assert.equal(m.reliableWindows, 1)
  assert.equal(m.possibleWindows, 3)
  assert.equal(m.peakStart, 3)
  assert.equal(m.peakEnd, 6)
  assert.ok(Math.abs(m.distance - 0.4) < 1e-10)
  assert.ok(Math.abs(m.peak - 1) < 1e-10)
})

test('summary distinguishes missing, stationary and moving peaks on both axes', () => {
  const data = {
    fps: 12,
    players: [
      { id: 'B1', path: [null, ...Array(5).fill([1, 0, 1])] },
      { id: 'B2', path: Array(6).fill(null) },
      { id: 'B3', path: [[0, 0, 1], null, null, null, null, null] },
      { id: 'B4', path: Array.from({ length: 6 }, (_, i) => [1 + i / 2, 0, 1]) },
      { id: 'B5', path: Array.from({ length: 6 }, (_, i) => [1, i / 2, i === 2 ? 0 : 1]) },
    ],
  }
  const [stationary, missing, single, forward, lateral] = csvRecords(summaryCsv(data))
  assert.equal(forward.pointe_m_s, '6,00')
  assert.equal(lateral.pointe_m_s, '6,00')
  assert.equal(lateral.part_distance_avec_interpolation_pct, '40,0')
  assert.equal(stationary.part_distance_avec_interpolation_pct, '')
  assert.equal(stationary.pointe_m_s, '0,00')
  assert.equal(stationary.debut_pointe_s, '0,0833')
  assert.equal(stationary.fin_pointe_s, '0,4167')
  assert.equal(stationary.fenetres_retenues, '1')
  assert.equal(stationary.fenetres_possibles, '1')
  assert.equal(stationary.distance_avec_interpolation_m, '0,00')
  assert.equal(stationary.distance_entre_detections_m, '0,00')
  assert.equal(stationary.debut_intervalle_rapide_ecarte_s, '')
  assert.equal(stationary.pas_ecartes, '0')
  assert.equal(missing.pointe_m_s, '')
  assert.equal(missing.suivi_pct, '0')
  assert.equal(single.pointe_m_s, '')
  assert.equal(single.fenetres_possibles, '0')
  assert.equal(single.distance_avec_interpolation_m, '')
})

test('service positions stay inside the player map beyond the baseline', () => {
  const path = [
    [-13, 4, 1],
    [-12.9, 4, 0],
  ]
  const svg = heatmap({ id: 'A1', path }, '#fff', 24)
  const [left, top, width, height] = svg
    .match(/viewBox="([^"]+)"/)[1]
    .split(' ')
    .map(Number)
  assert.ok(left < -54 && left + width > 342 && top < 14 && top + height > 176)
  assert.match(svg, /stroke="#ffbc78"/)
  assert.doesNotMatch(svg, /NaN/)
})

test('geometry flags stay on the corresponding frames and original camera numbers', () => {
  const d = {
    n: 3,
    fps: 24,
    views: [{ start: 0, ball: [[8, 8, 0.9], null, [11, 12, 'extra']] }],
    players: [{ id: 'B1', path: path.slice(0, 3) }],
    ball: [[-1, 0, 1, 'guided'], null, [1, 0, 2, 'multi']],
    ballGeometry: [
      { views: [1, 3], angleDeg: 18.53, shift2PxM: 0.313, fragile: true },
      null,
      { views: [1, 2, 3], angleDeg: 69, shift2PxM: 0.022, fragile: false },
    ],
    ballRefinements: [{ frame: 2 }],
  }
  const rows = csvRecords(csv(d))
  const ball = rows.filter((r) => r.id === 'ballon')
  assert.deepEqual(
    ball.map((r) => r.statut),
    ['triangulation_aidee', 'absent', 'triangulation'],
  )
  const geometry = (r) => [
    r.vues_concordantes,
    r.angle_deg,
    r.deplacement_2px_m,
    r.profondeur_fragile,
    r.recalcule,
    r.synchro_a_verifier,
  ]
  assert.deepEqual(geometry(rows[0]), ['', '', '', '', '', ''])
  assert.deepEqual(geometry(ball[0]), ['2', '18,53', '0,3130', '1', '0', '0'])
  assert.deepEqual(geometry(ball[1]), ['', '', '', '', '', ''])
  assert.deepEqual(geometry(ball[2]), ['3', '69,00', '0,0220', '0', '1', '0'])
  assert.deepEqual(
    csvRecords(ballCsv(d)).map((r) => r.vue_ajoutee),
    ['0', '', '1'],
  )
  const svg = chart(d)
  assert.match(svg, /Profondeur fragile/)
  assert.match(svg, /Vue supplémentaire/)
})

test('a single frame has a finite time coordinate in both ball charts', () => {
  const data = { n: 1, fps: 24, ball: [[0, 0, 2, 'guided']], views: [{ ball: [[50, 80, 1]] }] }
  for (const video of [true, false]) assert.doesNotMatch(chart(data, video), /NaN|Infinity/)
})

test('a likely jump and a timing warning retain separate reasons in the export', () => {
  const data = {
    n: 2,
    fps: 24,
    players: [{ id: 'A1', path: [null, null], airborne: [[0, 1]] }],
    ball: [[1, 0, 2, 'multi'], null],
    ballGeometry: [{ views: [1, 2], angleDeg: 18, shift2PxM: 0.1, syncRisk: true, fragile: true }, null],
  }
  const [jump, ball, absent] = csvRecords(csv(data))
  assert.equal(jump.statut, 'saut_probable')
  assert.equal(jump.x_m, '')
  assert.equal(absent.statut, 'absent')
  assert.equal(ball.synchro_a_verifier, '1')
  assert.match(chart(data), /Synchronisation à vérifier/)
})

test('simulated players are labelled explicitly in the export', () => {
  const exported = csv({ ...rally('B2', [[1, 2, 1]], 24), synthetic: true })
  assert.match(exported, /;simulation;/)
  assert.doesNotMatch(exported, /detection/)
})
