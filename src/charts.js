import { belowSpeedLimit, fmt } from './stats.js'

function pathD(data, xy) {
  return data.map((p, i) => (p ? (data[i - 1] ? 'L' : 'M') + xy(p, i).join(',') : '')).join(' ')
}
export function imageMap(pl, tint) {
  const xy = (p) => [p[0] / 4, p[1] / 4]
  return `<svg viewBox="0 0 320 180" role="img" aria-label="Trace dans la vidéo de ${pl.id}">
    <rect width="320" height="180" rx="8" fill="#121519"/>
    <path d="M80 0V180M160 0V180M240 0V180M0 45H320M0 90H320M0 135H320" stroke="#313941"/>
    <path d="${pathD(pl.path, xy)}" fill="none" stroke="${tint}" stroke-width="2"/>
    <circle id="spotNow" fill="${tint}" stroke="white" stroke-width="2" r="5"/>
  </svg>`
}
export function heatmap(pl, tint, fps) {
  const px = (p) => [180 + p[0] * 18, 95 + p[1] * 18],
    p = pl.path.find(Boolean)
  // Keep the entire service approach and out-of-court recoveries visible.
  const scale = pl.path.reduce(
    (s, v) => (v ? Math.max(s, (18 * Math.abs(v[0]) + 13) / 180, (18 * Math.abs(v[1]) + 13) / 95) : s),
    1,
  )
  const area = [180 * (1 - scale), 95 * (1 - scale), 360 * scale, 190 * scale]
  const stroke = (assisted) =>
    pl.path
      .map((v, i) => {
        const prev = pl.path[i - 1]
        if (!v || !prev || (v[2] !== 1 || prev[2] !== 1) !== assisted) return ''
        if (!belowSpeedLimit(Math.hypot(v[0] - prev[0], v[1] - prev[1]) * fps)) return ''
        return 'M' + px(prev).join(',') + ' L' + px(v).join(',')
      })
      .join(' ')
  const spots = pl.path
    .filter((p) => p?.[2] === 1)
    .filter((_, i) => !(i % 3))
    .map((v) => {
      const [x, y] = px(v)
      return '<circle cx="' + x + '" cy="' + y + '" r="13" fill="url(#spot)"/>'
    })
    .join('')
  return `<svg viewBox="${area.join(' ')}" role="img" aria-label="Carte de présence de ${pl.id}">
    <defs><radialGradient id="spot"><stop stop-color="${tint}" stop-opacity=".22"/><stop offset="1" stop-color="${tint}" stop-opacity="0"/></radialGradient></defs>
    <rect x="${area[0]}" y="${area[1]}" width="${area[2]}" height="${area[3]}" rx="9" fill="#121519"/>
    <path d="M18 14H342V176H18Z" fill="#212831" stroke="#73808f" stroke-width="1.5"/>
    <path d="M126 14V176M234 14V176" stroke="#63707e" stroke-width="1.3"/>
    <path d="M180 7V183" stroke="#a3acb6" stroke-width="2.5"/>
    ${spots}<path d="${stroke(true)}" fill="none" stroke="#ffbc78" stroke-width="2.5" stroke-linecap="round"/>
    <path d="${stroke(false)}" fill="none" stroke="${tint}" stroke-width="2" stroke-linecap="round"/>
    ${p ? '<circle cx="' + px(p)[0] + '" cy="' + px(p)[1] + '" r="4" fill="#101216" stroke="white" stroke-width="1.6"/>' : ''}
    <circle id="spotNow" fill="${tint}" stroke="white" stroke-width="2" r="5"/>
  </svg>`
}
export function chartX(frame, count) {
  return 41 + (847 * frame) / Math.max(1, count - 1)
}

export function chart(data, videoChart = data.imageOnly) {
  if (videoChart) {
    const path = data.views[0].ball
    if (!path.some(Boolean))
      return '<p>Pas de trajectoire de ballon suffisamment continue dans cet extrait.</p>'
    const d = pathD(path, (p, i) => [chartX(i, data.n), 8 + (68 * p[1]) / 720])
    return `<span class="axis" style="top:8px">0 px</span><span class="axis" style="top:76px">720 px</span>
      <svg viewBox="0 0 900 85" preserveAspectRatio="none">
      <path d="M41 8H888M41 42H888M41 76H888" stroke="#30353d"/>
      <path d="${d}" stroke="#ffdc57" fill="none" stroke-width="2.2" vector-effect="non-scaling-stroke"/>
      <path id="cursor" stroke="white" stroke-opacity=".62" d="M0 4V80"/><circle id="chartdot" r="4" fill="#ffdc57" stroke="#fffbea"/></svg>`
  }
  if (!data.ball.some(Boolean))
    return '<p>Hauteur indisponible sur cet échange. La vue Vidéo montre les détections 2D disponibles.</p>'
  const max = Math.max(4, Math.ceil(Math.max(...data.ball.map((p) => p?.[2] || 0))))
  const y = (z) => 76 - (68 * z) / max,
    xy = (p, i) => [chartX(i, data.n), y(p[2])]
  const d = pathD(data.ball, xy)
  const checks = (data.ballGeometry || [])
    .map((g, i) =>
      g?.fragile
        ? `<path d="M${chartX(i, data.n)} 78v6" stroke="#ff9a94" stroke-width="2" vector-effect="non-scaling-stroke"><title>${g.syncRisk ? 'Synchronisation à vérifier' : 'Profondeur fragile'} · ${fmt(i / data.fps, 2)} s</title></path>`
        : '',
    )
    .join('')
  const refined = (data.ballRefinements || [])
    .map(({ frame: i }) => {
      const [x, h] = xy(data.ball[i], i)
      return `<circle cx="${x}" cy="${h}" r="3" fill="#64e0ce" stroke="#181b20"><title>Vue supplémentaire · ${fmt(i / data.fps, 2)} s</title></circle>`
    })
    .join('')
  const guided = data.ball
    .map((p, i) => {
      if (p?.[3] !== 'guided') return ''
      const [x, h] = xy(p, i)
      return `<circle cx="${x}" cy="${h}" r="3" fill="#ff954a" stroke="#181b20"><title>Triangulation aidée · ${fmt(i / data.fps, 2)} s</title></circle>`
    })
    .join('')
  const grid = [0, 2.43, max]
    .map(
      (v) =>
        `<path d="M41 ${y(v)}h847" stroke="${v === 2.43 ? '#68747b' : '#30353d'}" stroke-dasharray="${v === 2.43 ? '5 5' : '0'}"/>`,
    )
    .join('')
  const axis = [0, 2.43, max]
    .map((v) => `<span class="axis" style="top:${y(v)}px">${v === 2.43 ? 'Filet' : v + ' m'}</span>`)
    .join('')
  return `${axis}<svg viewBox="0 0 900 85" preserveAspectRatio="none" fill="#a4acb5" font-size="12">
  <defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#ffdc57" stop-opacity=".19"/><stop offset="1" stop-color="#ffdc57" stop-opacity=".01"/></linearGradient></defs>
  ${grid}${d
    .split('M')
    .slice(1)
    .map((s) => '<path d="M' + s + ' V76 H' + s.split(',')[0] + ' Z" fill="url(#area)"/>')
    .join('')}
  <path d="${d}" stroke="#ffdc57" stroke-width="2.2" fill="none" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
  ${guided}${checks}${refined}
  <path id="cursor" stroke="white" stroke-opacity=".62" d="M0 4V80"/><circle id="chartdot" r="4" fill="#ffdc57" stroke="#fffbea" data-max="${max}"/></svg>`
}
