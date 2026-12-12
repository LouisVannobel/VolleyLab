import { trackLabel } from './review.js'
import { drawSkeleton } from './pose.js'

// Camera coordinates refer to the 1280 x 720 letterboxed video, before CSS scaling.
export function drawOverlay(ctx, { data, view, frame, selected, options, tint, recovered, extra }) {
  ctx.clearRect(0, 0, 1280, 720)
  const P = view.matrices[frame]
  if (!P && !data.imageOnly) return
  function proj(p, z = 0) {
    if (data.imageOnly) return [p[0], p[1]]
    const q = P.map((a) => a[0] * p[0] + a[1] * p[1] + a[2] * z + a[3])
    return [q[0] / q[2], q[1] / q[2]]
  }
  function mark(x, y, r, color, dash = []) {
    ctx.beginPath()
    ctx.setLineDash(dash)
    ctx.arc(x, y, r, 0, 2 * Math.PI)
    ctx.strokeStyle = color
    ctx.lineWidth = 3
    ctx.stroke()
  }
  function trail(path, color, xy) {
    ctx.beginPath()
    ctx.strokeStyle = color
    ctx.lineWidth = 3
    ctx.setLineDash([])
    for (let k = Math.max(0, frame - Math.round(data.fps * 0.65)); k <= frame; k++) {
      if (!path[k]) continue
      const [x, y] = xy(path[k])
      if (path[k - 1]) ctx.lineTo(x, y)
      else ctx.moveTo(x, y)
    }
    ctx.stroke()
  }
  if (options.line || options.all)
    for (const pl of data.players)
      if (pl.path[frame] && (options.all || pl.id === selected))
        trail(pl.path, pl.id === selected ? '#c1fb65' : tint(pl.id), proj)
  const poses = options.poses && data.poses?.views[data.views.indexOf(view)]
  if (poses) {
    for (const pl of data.players) {
      const joints = poses[pl.id]?.[frame]
      if (joints) drawSkeleton(ctx, joints, pl.id === selected ? '#c1fb65' : tint(pl.id))
    }
  }
  if (options.tags)
    for (const pl of data.players) {
      const p = pl.path[frame]
      if (!p) continue
      const [x, floor] = proj(p)
      const y = poses?.[pl.id]?.[frame] ? Math.min(floor + 16, 708) : floor
      const color = pl.id === selected ? '#c1fb65' : tint(pl.id)
      const label = trackLabel(data.review, pl, frame)
      const width = label === pl.id ? 36 : 66
      ctx.fillStyle = '#10171bea'
      ctx.fillRect(x - width / 2, y - 10, width, 21)
      ctx.fillStyle = color
      ctx.font = 'bold 15px Inter'
      ctx.textAlign = 'center'
      ctx.fillText(label, x, y + 6)
    }
  if (options.ball) {
    const q = data.ball[frame],
      b = view.ball[frame]
    if (q) mark(...proj(q, q[2]), 22, '#fff', [5, 5])
    if (b) {
      trail(view.ball, '#ffe056', (p) => p)
      mark(b[0], b[1], 16, extra ? '#64e0ce' : recovered ? '#ff954a' : '#ffe056')
    }
  }
}
