import { fmt } from './stats.js'

export const bones = [
  [0, 1],
  [0, 2],
  [2, 4],
  [1, 3],
  [3, 5],
  [0, 6],
  [1, 7],
  [6, 7],
  [6, 8],
  [8, 10],
  [7, 9],
  [9, 11],
]

const angleJoints = [2, 3, 8, 9] // Elbows, then knees, left before right.

function jointAngle(points, j, spatial) {
  const a = points?.[j - 2],
    b = points?.[j],
    c = points?.[j + 2]
  if (!a || !b || !c) return null
  const dimensions = spatial ? 3 : 2
  const difference = (point) => point.slice(0, dimensions).map((v, i) => v - b[i])
  const u = difference(a),
    v = difference(c)
  const length = Math.hypot(...u) * Math.hypot(...v)
  if (!length) return null
  const cos = u.reduce((sum, n, i) => sum + n * v[i], 0) / length
  return Math.round((Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI)
}

export function angles(points, spatial) {
  return angleJoints.map((j) => jointAngle(points, j, spatial))
}

export function poseCsv({ poses, fps }) {
  const rows = ['temps_s;id;camera;articulation;x_px;y_px;score;x_m;y_m;z_m;angle_deg']
  function add(tracks, camera) {
    for (const [id, path] of Object.entries(tracks)) {
      path.forEach((points, k) =>
        points?.forEach((p, j) => {
          if (!p) return
          const xyz = p.map((v) => fmt(v, 3))
          const values = camera ? [...xyz, '', '', ''] : ['', '', '', ...xyz]
          const degrees = angleJoints.includes(j) ? jointAngle(points, j, camera === '') : null
          rows.push([fmt(k / fps, 4), id, camera, poses.joints[j], ...values, degrees].join(';'))
        }),
      )
    }
  }
  poses.views.forEach((view, i) => add(view, i + 1))
  add(poses.space, '')
  return '\ufeff' + rows.join('\r\n')
}

export function drawSkeleton(ctx, points, color) {
  ctx.save()
  ctx.setLineDash([])
  ctx.lineCap = 'round'
  ctx.beginPath()
  for (const [a, b] of bones) {
    if (!points[a] || !points[b]) continue
    ctx.moveTo(points[a][0], points[a][1])
    ctx.lineTo(points[b][0], points[b][1])
  }
  ctx.strokeStyle = '#10171bdd'
  ctx.lineWidth = 5
  ctx.stroke()
  ctx.strokeStyle = color
  ctx.lineWidth = 2.6
  ctx.stroke()
  ctx.fillStyle = 'white'
  for (const p of points) {
    if (!p) continue
    ctx.beginPath()
    ctx.arc(p[0], p[1], 2.2, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.restore()
}

export function poseReadout(poses, selected, frame, mode, camera) {
  const spatial = mode !== 'source'
  const positions = spatial ? poses.space : poses.views[camera]
  const points = positions[selected]?.[frame]
  const prefix = selected + ' · ' + (spatial ? '3D estimée' : 'Cam. ' + (camera + 1) + ' · 2D')
  if (!points) return prefix + ' · Posture indisponible sur cette image'
  const [le, re, lk, rk] = angles(points, spatial).map((a) => (a === null ? '—' : a + '°'))
  return prefix + ' · Coudes G/D ' + le + ' / ' + re + ' · Genoux G/D ' + lk + ' / ' + rk
}
