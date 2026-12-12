import { airborneAt, trackStats, partAt, fmt, identityBreaks } from './stats.js'
import { heatmap, imageMap } from './charts.js'
import { shirtFor } from './review.js'

export const tint = (id) => (id.startsWith('B') ? '#ff796a' : '#69b5ff')

export function playerPanel({ $, esc, playback, onSelect }) {
  const roster = $('roster')
  let data, tracks, rows, active, displayedPart, displayedReview

  function open(next) {
    data = next
    tracks = data.players.map((player) => {
      const breaks = identityBreaks(data.identityChecks, player.id)
      const track = trackStats(player.path, data.fps, data.imageOnly, breaks)
      // Labels and exports use the same boundaries as the displayed statistics.
      player.segments = track.parts.map(({ start, end }) => [start, end])
      return { player, ...track }
    })
    active = null
    choose(best(data.imageOnly ? 'P' : 'A'))
  }
  function showRoster(team) {
    const squad = tracks.filter(({ player }) => player.id.startsWith(team))
    $('A').classList.toggle('on', team === 'A')
    $('B').classList.toggle('on', team === 'B')
    roster.style.setProperty('--tint', tint(team))
    roster.innerHTML =
      (data.imageOnly
        ? '<div class="player top"><span>Piste</span><span>Durée (s)</span><span>Images</span><span>Suivi</span></div>'
        : '<div class="player top"><span>Piste</span><span>Dist. (m)</span><span title="Pointe sur les intervalles retenus en mètres par seconde">Pic (m/s)</span><span>Suivi</span></div>') +
      squad
        .map(({ player, coverage }) => {
          const id = esc(player.id)
          return `<button data-id="${id}" class="player"><b>${id}<small></small></b><span></span><span></span><span class="pct ${coverage < 50 ? 'low' : ''}">${coverage} %</span></button>`
        })
        .join('')
    rows = [...roster.querySelectorAll('[data-id]')].map((row, i) => {
      row.onclick = () => select(row.dataset.id)
      return { ...squad[i], row, part: null }
    })
    if (!data.imageOnly && squad.some(({ parts }) => parts.length > 1))
      roster.insertAdjacentHTML(
        'beforeend',
        '<small class="roster-note">En cas de coupure, distance et vitesse sont affichées par portion.</small>',
      )
    if (squad.some(({ coverage }) => coverage < 50)) {
      roster.insertAdjacentHTML(
        'beforeend',
        '<small class="low-note">En orange, moins de 50 % des images suivies.</small>',
      )
    }
    $('numbering').hidden = data.imageOnly || data.synthetic
    $('numbering').textContent =
      Array.isArray(data.spatialTeams) && data.spatialTeams.includes(team)
        ? 'Pistes numérotées selon le placement initial.'
        : 'Numéros de piste provisoires pour cette analyse.'
  }
  function select(id) {
    choose(id)
    onSelect()
  }
  function choose(id) {
    if (active?.player.id[0] !== id[0]) showRoster(id[0])
    else active.row.classList.remove('selected')
    active = rows.find(({ player }) => player.id === id)
    active.row.classList.add('selected')
    const { parts } = active
    $('who').textContent = 'Trajet de ' + id
    $('portion').hidden = parts.length < 2
    $('portion').innerHTML = parts
      .map(
        (p) =>
          `<option value="${p.index}">Portion ${p.index + 1}/${parts.length} · ${fmt(p.start / data.fps, 2)} – ${fmt((p.end - 1) / data.fps, 2)} s</option>`,
      )
      .join('')
    $('portion').onchange = (e) => playback.seek(parts[+e.target.value].start)
    displayedPart = null
  }
  function render() {
    const { frame } = playback
    for (const entry of rows) {
      const { row, parts } = entry
      const segment = partAt(entry, frame)
      if (entry.part === segment) continue
      entry.part = segment
      if (parts.length > 1) row.querySelector('small').textContent = segment.index + 1 + '/' + parts.length
      row.children[1].textContent = data.imageOnly ? fmt(segment?.duration, 2) : fmt(segment?.distance)
      row.children[2].textContent = data.imageOnly ? segment?.points.length || '—' : fmt(segment?.peak)
    }
    const { player, part } = active
    if (part !== displayedPart || data.review !== displayedReview) {
      showShirt(player.id, part)
      displayedReview = data.review
    }
    if (part !== displayedPart) {
      showStats(player.id, part)
      displayedPart = part
    }
    showPosition(player, frame)
  }
  function showStats(selected, part) {
    const m = part || {}
    $('portion').value = String(m.index ?? '')
    $('map').innerHTML = (data.imageOnly ? imageMap : heatmap)(
      { id: esc(selected), path: m.points || [] },
      tint(selected),
      data.fps,
    )
    $('motionStats').hidden = data.imageOnly || !part
    if (!data.imageOnly && part) {
      displayPeak(m)
    }
    $('metrics').innerHTML = (
      data.imageOnly
        ? [
            ['Début', fmt(m.start / data.fps, 2) + ' s'],
            ['Durée', fmt(m.duration, 2) + ' s'],
            ['Images', String(m.points?.length || 0)],
          ]
        : [
            ['Distance', fmt(m.distance) + ' m'],
            ['Moy. trajet', fmt(m.mean) + ' m/s'],
            ['Près du filet', fmt(m.front, 0) + ' %'],
          ]
    )
      .map(([label, v]) => '<span>' + label + '<b>' + (v.startsWith('—') ? '—' : v) + '</b></span>')
      .join('')
  }
  function displayPeak(m) {
    const jump = $('peakJump')
    jump.hidden = m.peak === null
    jump.onclick = null
    if (m.peak !== null) {
      const start = fmt(m.peakStart / data.fps, 2)
      jump.textContent = 'Revoir le pic · ' + start + ' s'
      const end = fmt(m.peakEnd / data.fps, 2)
      jump.title = `${fmt(m.peak, 2)} m/s de ${start} à ${end} s`
      jump.onclick = () => playback.replayAround(m.peakStart, m.peakEnd)
    }
    const windows = m.possibleWindows === 1 ? 'intervalle retenu' : 'intervalles retenus'
    const reason = m.possibleWindows ? 'suivi insuffisant' : 'portion trop courte'
    $('peakSupport').textContent =
      m.peak === null
        ? `Pointe indisponible · ${reason}`
        : `${m.peakDetections}/${m.peakEnd - m.peakStart + 1} images avec détection · ${m.reliableWindows}/${m.possibleWindows} ${windows}`
    const gap = $('peakGap')
    gap.hidden = m.peakGapStart === null
    if (!gap.hidden) {
      gap.textContent =
        'Revoir un passage plus rapide exclu du pic · ' + fmt(m.peakGapStart / data.fps, 2) + ' s'
      gap.title = 'Moins de deux tiers des images avec détection.'
      gap.onclick = () => playback.replayAround(m.peakGapStart, m.peakGapStart + m.peakEnd - m.peakStart)
    }
    $('assistance').hidden = !m.assistedDistance
    $('assistance').textContent = m.assistedDistance
      ? (m.directDistance === null ? '' : fmt(m.directDistance, 2) + ' m entre détections · ') +
        (m.assistedDistance < 0.01 ? '< 0,01' : fmt(m.assistedDistance, 2)) +
        ' m avec interpolation (' +
        fmt(m.assistedPct, 0) +
        ' % du trajet)'
      : ''
    $('discarded').hidden = !m.rejectedSteps
    $('discarded').textContent =
      m.rejectedSteps + (m.rejectedSteps === 1 ? ' pas écarté' : ' pas écartés') + ' (≥ 10 m/s)'
    $('peakNotice').hidden =
      m.peak === null || m.mean == null || Number(m.peak.toFixed(1)) >= Number(m.mean.toFixed(1))
  }
  function best(side) {
    const { frame } = playback
    return tracks
      .filter(({ player }) => player.id[0] === side)
      .sort(
        (a, b) => Number(!!b.player.path[frame]) - Number(!!a.player.path[frame]) || b.coverage - a.coverage,
      )[0].player.id
  }
  for (const side of ['A', 'B']) $(side).onclick = () => select(best(side))

  function showShirt(selected, part) {
    const shirt = shirtFor(data.review, selected, part?.start)
    $('shirt').hidden = !data.review || !part
    $('shirt').textContent = shirt ? 'N° ' + shirt.number : '+ Maillot'
  }

  function showPosition(player, frame) {
    const p = player.path[frame]
    const dot = $('spotNow')
    dot.style.display = p ? '' : 'none'
    if (p) {
      dot.setAttribute('cx', data.imageOnly ? p[0] / 4 : 180 + p[0] * 18)
      dot.setAttribute('cy', data.imageOnly ? p[1] / 4 : 95 + p[1] * 18)
    }
    $('status').textContent = data.synthetic
      ? 'Simulé'
      : p
        ? p[2]
          ? 'Détecté'
          : 'Interpolé'
        : airborneAt(player, frame)
          ? 'Saut probable'
          : 'Non détecté'
  }
  return {
    open,
    select,
    render,
    get selected() {
      return active.player.id
    },
    get part() {
      return active.part
    },
  }
}
