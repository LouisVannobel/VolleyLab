import { airborneAt, fmt, trackStats, identityBreaks } from './stats.js'
import { mediaFrame } from './time.js'

const decimal = (n, d) => (Number.isFinite(n) ? fmt(n, d) : '')
const encode = (rows) => '\ufeff' + rows.map((row) => row.join(';')).join('\r\n')

export function summaryCsv({ players, fps, imageOnly, review, identityChecks }) {
  const columns = imageOnly
    ? 'id;portion;debut_s;derniere_image_s;images;suivi_pct'
    : 'id;distance_m;vitesse_moyenne_m_s;pointe_m_s;suivi_pct;avant_pct;portion;debut_s;derniere_image_s;' +
      'suivi_portion_pct;debut_pointe_s;fin_pointe_s;fenetres_retenues;fenetres_possibles;' +
      'distance_avec_interpolation_m;pas_ecartes;part_distance_avec_interpolation_pct;' +
      'distance_entre_detections_m;detections_pointe;debut_intervalle_rapide_ecarte_s'
  const header = columns.split(';')
  const shirts = new Map(review?.shirts?.map(({ id, start, number }) => [id + ':' + start, number]))
  if (shirts.size) header.push('maillot')
  const rows = [header]
  const time = (frame) => (frame == null ? '' : fmt(frame / fps, 4))
  for (const { id, path } of players) {
    const { parts, coverage } = trackStats(path, fps, imageOnly, identityBreaks(identityChecks, id))
    if (!parts.length) {
      const row = Array(header.length).fill('')
      row[0] = id
      row[header.indexOf('suivi_pct')] = 0
      if (imageOnly) row[header.indexOf('images')] = 0
      rows.push(row)
    }
    for (const s of parts) {
      const interval = [s.index + 1, time(s.start), time(s.end - 1)]
      const shirt = shirts.size ? [shirts.get(id + ':' + s.start) ?? ''] : []
      if (imageOnly) {
        rows.push([id, ...interval, s.points.length, coverage, ...shirt])
        continue
      }
      rows.push([
        id,
        decimal(s.distance, 2),
        decimal(s.mean, 2),
        decimal(s.peak, 2),
        coverage,
        decimal(s.front, 1),
        ...interval,
        s.coverage,
        time(s.peakStart),
        time(s.peakEnd),
        s.reliableWindows,
        s.possibleWindows,
        decimal(s.assistedDistance, 2),
        s.rejectedSteps,
        decimal(s.assistedPct, 1),
        decimal(s.directDistance, 2),
        s.peakDetections ?? '',
        time(s.peakGapStart),
        ...shirt,
      ])
    }
  }
  return encode(rows)
}

export function ballCsv(d) {
  const extended = d.views.some((v) => v.ballSearch?.length)
  const extra = d.ballRefinements?.length
  const indexed = d.views.some((v) => v.mediaFps)
  const header = ['temps_s', 'camera', 'temps_fichier_s', 'x_px', 'y_px']
  if (indexed) header.push('image_video')
  if (extra) header.push('vue_ajoutee')
  if (extended) header.push('recherche_arc')
  const rows = [header]
  for (let k = 0; k < d.n; k++) {
    d.views.forEach((v, i) => {
      const p = v.ball[k]
      rows.push([
        fmt(k / d.fps, 4),
        i + 1,
        fmt((v.offset || 0) + v.start + k / d.fps, 4),
        decimal(p?.[0], 2),
        decimal(p?.[1], 2),
        ...(indexed ? [v.mediaFps ? mediaFrame(v, k, d.fps) : ''] : []),
        ...(extra ? [p ? Number(p[2] === 'extra') : ''] : []),
        ...(extended ? [p ? Number(!!v.ballSearch?.includes(k)) : ''] : []),
      ])
    })
  }
  return encode(rows)
}
function playerStatus(player, frame, data) {
  const point = player.path[frame]
  if (!point) return airborneAt(player, frame) ? 'saut_probable' : 'absent'
  if (data.synthetic) return 'simulation'
  if (data.imageOnly) return 'detection'
  return point[2] ? 'detection_lissee' : 'interpolation'
}

const ballMethods = { model: 'modele', guided: 'triangulation_aidee', multi: 'triangulation' }

function geometryFields(g, improved) {
  if (!g) return ['', '', '', '', '', '']
  return [
    g.views.length,
    decimal(g.angleDeg, 2),
    decimal(g.shift2PxM, 4),
    Number(g.fragile),
    Number(improved),
    Number(!!g.syncRisk),
  ]
}

export function csv(d) {
  const cols = d.imageOnly
    ? ['temps_s', 'id', 'x_px', 'y_px', 'statut', 'portion']
    : ['temps_s', 'id', 'x_m', 'y_m', 'hauteur_m', 'statut', 'portion']
  const geometry = !d.imageOnly && d.ballGeometry?.some(Boolean)
  const improved = new Set(d.ballRefinements?.map((row) => row.frame))
  if (geometry)
    cols.push(
      'vues_concordantes',
      'angle_deg',
      'deplacement_2px_m',
      'profondeur_fragile',
      'recalcule',
      'synchro_a_verifier',
    )
  const rows = [cols]
  const parts = new Map(d.players.map((p) => [p.id, 0]))
  const cuts = new Map(d.players.map((p) => [p.id, identityBreaks(d.identityChecks, p.id)]))
  for (let i = 0; i < d.n; i++) {
    const t = fmt(i / d.fps, 4)
    for (const pl of d.players) {
      const p = pl.path[i]
      if (p && (!pl.path[i - 1] || cuts.get(pl.id).has(i))) parts.set(pl.id, parts.get(pl.id) + 1)
      rows.push([
        t,
        pl.id,
        decimal(p?.[0], 3),
        decimal(p?.[1], 3),
        ...(d.imageOnly ? [] : ['']),
        playerStatus(pl, i, d),
        p ? parts.get(pl.id) : '',
        ...(geometry ? geometryFields(null) : []),
      ])
    }
    if (d.imageOnly) {
      const p = d.views[0].ball[i]
      rows.push([t, 'ballon', decimal(p?.[0], 2), decimal(p?.[1], 2), p ? 'detection' : 'absent', ''])
      continue
    }
    const p = d.ball[i]
    const g = d.ballGeometry?.[i]
    rows.push([
      t,
      'ballon',
      ...[0, 1, 2].map((j) => decimal(p?.[j], 3)),
      p ? (ballMethods[p[3]] ?? 'inconnu') : 'absent',
      '',
      ...(geometry ? geometryFields(g, improved.has(i)) : []),
    ])
  }
  return encode(rows)
}
