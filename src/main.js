import './style.css'
import { createIcons } from 'lucide'
import * as icons from './icons.js'
import { drawOverlay } from './overlay.js'
import { poseCsv } from './pose.js'
import { posePanel } from './posePanel.js'
import { createPlayback } from './playback.js'
import { playerPanel, tint } from './playerPanel.js'
import { fmt } from './stats.js'
import { chart, chartX } from './charts.js'
import { ballCsv, csv, summaryCsv } from './csv.js'
import { openImport } from './upload.js'
import { editReview, contactLabel } from './review.js'

createIcons({ icons })
const $ = (id) => document.getElementById(id)
const playback = createPlayback({ $, message, showMode, render })
const { seek, replayAround, setMode, pause } = playback
let data,
  library,
  key,
  options = {},
  fragileFrames = [],
  videoChart = false
let world
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  )
const players = playerPanel({ $, esc, playback, onSelect: render })
async function api(url, init = {}) {
  const res = await fetch('/api/' + url, { ...init, headers: { 'X-Volley': 'local', ...init.headers } })
  if (!res.ok) {
    const info = await res.json().catch(() => ({}))
    throw new Error(
      typeof info.detail === 'string'
        ? info.detail
        : 'Le traitement a échoué. Vérifie le fichier et les réglages.',
    )
  }
  return res.json()
}
function message(text) {
  $('notice').textContent = text
  $('notice').hidden = !text
}
function dialog(title, content) {
  pause()
  $('modal').innerHTML = '<h2>' + esc(title) + '</h2>' + content
  if (!$('dialog').open) $('dialog').showModal()
}
$('close').onclick = () => $('dialog').close()
$('dialog').addEventListener('click', (e) => {
  if (e.target === $('dialog')) {
    const r = $('dialog').getBoundingClientRect()
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      $('dialog').close()
  }
})
function showLibrary() {
  const entries = library
  dialog(
    'Séquences locales',
    '<p>Les analyses sont conservées sur ce PC.</p><div class="stack">' +
      entries
        .map(
          (r, i) =>
            `<button class="outline" data-key="${i}"><span>${esc(r.name)}<small>${fmt(r.duration, 2)} s · ${r.views} caméra${r.views > 1 ? 's' : ''}${r.imageOnly ? ' · Suivi en pixels' : ''}</small></span>${key === r.key ? 'Ouverte' : 'Ouvrir'}</button>`,
        )
        .join('') +
      '</div>',
  )
  document
    .querySelectorAll('[data-key]')
    .forEach((b) => (b.onclick = () => load(entries[+b.dataset.key].key)))
}
$('library').onclick = $('choose').onclick = showLibrary
$('analysis').onclick = () => {
  if (!data || data.imageOnly) return
  setMode('d3')
  world.reset('persp')
  $('angle').value = 'persp'
}
function guide() {
  const angleGuide =
    'À 180°, le membre est tendu. Plus l’angle diminue, plus le coude ou le genou se plie. En vidéo, compare les gestes sur une même caméra.'
  const search = data?.views.some((v) => v.ballSearch?.length)
    ? '<p>En vidéo, un cercle orange indique un pointage retrouvé près d’un arc de vol. Il correspond à un mouvement repéré dans l’image et peut être moins précis. Le CSV du ballon le signale par « recherche_arc ».</p>'
    : ''
  if (data?.imageOnly) {
    dialog(
      'Suivi dans l’image',
      `<p>${esc(data.notes)}</p>
      <p>Le point de chaque personne est placé au bas de la boîte de détection. Les pistes sont séparées à chaque interruption. Une même étiquette peut ensuite désigner une autre personne. « Suivi » donne la part des images renseignées sur la séquence.</p>
      <p>Les coordonnées sont celles de la vidéo de travail de 1 280 × 720 pixels, bandes noires comprises. L’origine est en haut à gauche. X augmente vers la droite, Y vers le bas. Le cercle jaune indique le ballon détecté.</p>
      <p>Les squelettes et angles sont estimés dans le plan de la vidéo. ${angleGuide}</p>
      ${search}<p>Pour obtenir des mesures sur le terrain, utilise « Placer les repères du terrain » si deux points par ligne de touche sont visibles.</p>`,
    )
    return
  }
  dialog(
    'Lire une analyse',
    `<p>Tourne le terrain à la souris et zoome à la molette. Clique sur un joueur pour afficher sa trajectoire. Utilise <b>Espace</b> pour la lecture et les <b>flèches</b> pour avancer ou reculer d’une image analysée.</p>
    <h3>Terrain et joueurs</h3><p>Le repère couvre 18 × 9 m, avec un filet à 2,43 m. L’origine est sous le centre du filet. L’axe X va du camp A au camp B et Y suit le filet. La caméra est recalée sur le décor. Les pieds détectés sont projetés au sol. Les silhouettes servent de repères de position. Avec <b>Squelettes</b>, les articulations visibles sont estimées dans chaque vidéo, puis triangulées si plusieurs angles concordent. Un disque seul signale une posture 3D indisponible. ${angleGuide} En 3D, les angles peuvent varier de plus de 15° selon les vues disponibles. Vérifie les mouvements brusques sur la vidéo. Les courbes séparent les côtés gauche et droit sur la portion sélectionnée. Clique sur une courbe pour revoir l’image correspondante.</p>
    <p>A1 à B6 désignent des pistes de suivi. Un saut, une occultation ou deux joueurs qui se croisent peuvent fausser une position ou inverser deux pistes. Des interruptions jusqu’à environ 0,45 s sont interpolées. Quand les six pistes sont bien visibles et distinctes au début, leur numérotation dépend du placement initial. Elle peut changer si tu coupes le début de la vidéo. « Maillot » permet de confirmer un numéro pour une portion seulement.</p>
    <h3>Statistiques de la séquence</h3><p>« Suivi » indique la part des images de toute la séquence avec détection directe, avant interpolation. Après une coupure, le même identifiant peut désigner une autre personne. Chaque portion a donc ses propres distances, vitesses et carte. Le numéro 1/2 désigne la première de deux portions. Choisis une portion pour rejoindre son début. Pendant une coupure, les chiffres restent ceux de la portion précédente.</p>
    <p>La distance cumule les déplacements lissés. Sur la carte, le point blanc indique le départ. En orange, les pas dont au moins une extrémité a été interpolée comptent dans la distance. Tout pas d’au moins 10 m/s est écarté de la distance, de la moyenne et de la pointe. En vue unique, un saut probable peut couper une portion. Un saut non repéré peut gonfler la distance, même avec 100 % de suivi. « Près du filet » indique la part des positions à trois mètres ou moins du filet. La rotation et le statut avant ou arrière ne sont pas déduits.</p>
    <p>La pointe est la vitesse la plus élevée sur les intervalles retenus d’environ 0,33 s. Chaque intervalle exige une détection aux deux extrémités, au moins deux tiers d’images avec détection et aucun pas écarté. « Revoir le pic » lit la vidéo avec une seconde de contexte de chaque côté, puis revient au début de la pointe. Un passage plus rapide mais insuffisamment détecté est proposé séparément. Un suivi intermittent peut masquer les courses les plus rapides. La moyenne du trajet inclut les pas interpolés et peut alors dépasser la pointe observée. Un changement de joueur peut fausser les chiffres.</p>
    <h3>Contacts</h3><p>Pour les vues synchronisées, les changements brusques de trajectoire peuvent être proposés sous la courbe. Clique sur un instant pour revoir la vidéo, puis sur « Contacts » pour annoter l’image en pause. Coche « Incertain » si besoin. La liste donne accès à tous les repères manuels, même ceux trop proches pour être affichés sur la frise. Les suggestions seules ne confirment aucun geste.</p>
    <h3>Ballon</h3><p>Sur une caméra, la hauteur reste approximative. Le tracé seul ne permet pas de confirmer un contact ou un changement de camp. Un arc trop court, incohérent ou mal contraint peut rester visible en vidéo sans donner de position 3D. Deux vues calibrées et synchronisées permettent une triangulation. En vidéo, un cercle jaune indique le ballon pointé dans l’image et un cercle blanc en pointillés indique sa reprojection 3D. Les points orange sur la courbe signalent les triangulations aidées par un arc de vol pour rechercher le ballon sur plusieurs vues. « Action au filet à revoir » ouvre la vidéo quand le tracé coupe le plan du filet sous la hauteur de référence. Le calcul ignore la déformation du filet. Vérifie les autres angles. Ces estimations ne permettent pas de conclure à une faute.</p>
    ${data?.ballGeometry?.some(Boolean) ? '<h3>Profondeur du ballon</h3><p>Le graphique indique le plus grand angle de croisement entre les vues concordantes. Le test déplace une seule coordonnée de deux pixels à la fois et affiche le plus grand déplacement 3D obtenu. Il mesure la sensibilité du calcul et ne donne aucune garantie de précision. Un trait rose indique un angle inférieur à 12°, un déplacement d’au moins 25 cm, un calcul instable ou un doute sur la synchronisation. Le bouton « à vérifier » passe à la suivante.</p>' : ''}
    ${
      data?.syncWarnings?.length
        ? '<h3>Synchronisation à vérifier</h3>' +
          data.syncWarnings
            .map(
              ({ views, offsetFrames, samples }) =>
                `<p>Caméras ${esc(views.join(' et '))} · Sur ${esc(samples)} instants comparés, l’accord est meilleur avec l’image ${offsetFrames < 0 ? 'précédente' : 'suivante'} de la caméra ${esc(views[1])}. Les temps restent inchangés. Vérifie le contact de balle sur les deux vues.</p>`,
            )
            .join('')
        : ''
    }
    ${data?.ballRefinements?.length ? '<p>La couleur turquoise signale un nouveau calcul avec au moins une vue supplémentaire. Le cercle turquoise en vidéo indique le pointage ajouté.</p>' : ''}
    ${search}<h3>Cette séquence</h3><p>${esc(data?.notes || 'Analyse automatique locale. Compare les projections à la vidéo avant d’interpréter les mesures.')}</p>
    <p>${data?.views.map((v, i) => 'Caméra ' + (i + 1) + ' · recalage sur ' + fmt(100 * v.coverage, 0) + ' % des images · écart sur les repères ' + fmt(v.error) + ' px' + (v.weak ? ' · profondeur incertaine' : '')).join('<br>') || ''}</p>
    ${data?.url ? '<p><a target="_blank" rel="noopener" href="' + esc(data.url) + '">' + esc(data.credit) + '</a>' + (data.date ? ' · ' + esc(data.date) : '') + '</p>' : ''}`,
  )
}
$('guide').onclick = $('info').onclick = $('method').onclick = guide
function edit(field) {
  editReview(
    {
      $,
      dialog,
      api,
      data,
      key,
      frame: playback.frame,
      selected: players.selected,
      part: players.part,
      jump: (k) => {
        seek(k)
        setMode('source')
      },
      refresh: () => {
        events()
        showChanges()
        render()
      },
    },
    field,
  )
}
$('contacts').onclick = () => edit('contacts')
$('shirt').onclick = () => edit('shirts')
function download(text, type, filename) {
  const url = URL.createObjectURL(new Blob([text], { type })),
    a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}
$('export').onclick = () => {
  dialog(
    'Exporter l’analyse',
    '<p>Les valeurs absentes restent vides. Les positions sont en ' +
      (data.imageOnly
        ? 'pixels dans la vidéo de travail (1 280 × 720, origine en haut à gauche)'
        : 'mètres') +
      ' et les temps en secondes. Le CSV du ballon donne ses pointages dans chaque vidéo de travail (1 280 × 720).</p><div class="stack"><button id="points" class="outline">Positions image par image <b>CSV</b></button><button id="ballCsv" class="outline">Ballon par caméra en pixels <b>CSV</b></button><button id="summary" class="outline">Statistiques par portion <b>CSV</b></button><button id="json" class="outline">Analyse complète <b>JSON</b></button></div>',
  )
  $('points').onclick = () => download(csv(data), 'text/csv', key + '-positions.csv')
  $('ballCsv').onclick = () => download(ballCsv(data), 'text/csv', key + '-ballon.csv')
  $('summary').onclick = () => download(summaryCsv(data), 'text/csv', key + '-stats.csv')
  if (data.poses) {
    const joints = document.createElement('button')
    joints.className = 'outline'
    joints.innerHTML = 'Articulations par image <b>CSV</b>'
    joints.onclick = () => download(poseCsv(data), 'text/csv', key + '-articulations.csv')
    $('json').before(joints)
  }
  $('json').onclick = () => download(JSON.stringify(data), 'application/json', key + '.json')
}
function setOptions() {
  options = {
    poses: $('poseAction').getAttribute('aria-pressed') === 'true',
    tags: $('tagToggle').checked,
    ball: $('ballToggle').checked,
    line: $('lineToggle').checked,
    all: $('showAll').checked,
  }
  if (data) render()
}
setOptions()
$('layerpanel').onchange = setOptions
$('layers').onclick = () => {
  $('layerpanel').hidden = !$('layerpanel').hidden
}
$('full').onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : document.querySelector('.stage').requestFullscreen()
$('angle').onchange = () => world.reset($('angle').value)
$('reset').onclick = () => {
  const { mode } = playback
  if (mode === 'd3') $('angle').value = 'persp'
  world.reset(mode === 'd2' ? 'top' : 'persp')
}
function showMode(mode) {
  const film = mode === 'source'
  if (!film) {
    $('ballLegend').classList.remove('recovered', 'extra')
    $('ballLegend').textContent = 'Ballon'
  }
  for (const id of ['d3', 'd2', 'source']) $(id).classList.toggle('on', id === mode)
  $('movie').hidden = !film
  $('labels').hidden = film
  $('world').style.visibility = film ? 'hidden' : 'visible'
  $('angle').hidden = mode !== 'd3'
  $('camera').hidden = !film || !!data.imageOnly
  $('reset').hidden = film
  $('layerpanel').hidden = true
  if (!film) world.reset(mode === 'd2' ? 'top' : $('angle').value)
}
for (const id of ['d3', 'd2', 'source']) $(id).onclick = () => setMode(id)
const postures = posePanel({
  $,
  api,
  seek,
  show(visible, requestedMode) {
    options = { ...options, poses: visible }
    if (requestedMode || (visible && playback.mode === 'd2')) setMode(requestedMode || 'source')
    else render()
  },
})
function overlay(frame, camera, selected) {
  const view = data.views[camera],
    ctx = $('movie').querySelector('canvas').getContext('2d')
  const recovered = options.ball && !!view.ballSearch?.includes(frame)
  const extra = options.ball && view.ball[frame]?.[2] === 'extra'
  $('ballLegend').classList.toggle('recovered', recovered)
  $('ballLegend').classList.toggle('extra', extra)
  $('ballLegend').textContent = extra
    ? 'Ballon · vue ajoutée'
    : recovered
      ? 'Ballon · pointage aidé'
      : 'Ballon'
  drawOverlay(ctx, { data, view, frame, selected, options, tint, recovered, extra })
}
function nearNetTape(point) {
  if (!point) return false
  const [x, y, z] = point
  return Math.abs(y) <= 4.5 && Math.hypot(x, z - (data.net ?? 2.43)) <= 0.15
}
function depthInfo(frame) {
  const g = data.ballGeometry?.[frame]
  const el = $('depthRead')
  const refined = data.ballRefinements?.find((r) => r.frame === frame)
  const nearTape = nearNetTape(data.ball[frame])
  el.classList.toggle('fragile', !!g?.fragile || nearTape)
  el.classList.toggle('extra', !!refined)
  if (!g) {
    el.textContent = 'Pas de triangulation vérifiable sur cette image'
    el.removeAttribute('title')
    return
  }
  let detail = refined ? 'Calcul renforcé · ' : ''
  if (g.fragile) detail = 'Profondeur fragile · '
  if (g.syncRisk) detail = 'Synchro à vérifier · '
  if (nearTape) detail += 'Près de la bande · Côté incertain · '
  const test = g.shift2PxM == null ? 'Test instable' : 'Test de 2 px → ' + fmt(g.shift2PxM * 100, 1) + ' cm'
  el.textContent = detail + g.views.length + ' vues · ' + fmt(g.angleDeg) + '° · ' + test
  el.title = 'Caméras ' + g.views.join(', ') + '. Déplacement maximal en 3D si une coordonnée change de 2 px.'
}
$('nextWeak').onclick = () => {
  if (fragileFrames.length) seek(fragileFrames.find((k) => k > playback.frame) ?? fragileFrames[0])
}
function render() {
  const { frame, mode, camera } = playback
  players.render()
  const { selected, part } = players
  postures.render(selected, frame, mode, camera, part)
  const b = videoChart ? data.views[0].ball[frame] : data.ball[frame],
    d = $('chartdot')
  $('altitude').textContent = b ? (videoChart ? fmt(b[1], 0) + ' px' : fmt(b[2], 2) + ' m') : '—'
  $('ballType').textContent = b?.[3] === 'guided' ? 'Triangulation aidée' : $('ballType').dataset.method
  $('ballType').classList.toggle('assisted', b?.[3] === 'guided')
  if (!$('depth').hidden) depthInfo(frame)
  if (d) {
    const x = chartX(frame, data.n)
    $('cursor').setAttribute('transform', 'translate(' + x + ' 0)')
    d.style.display = b ? '' : 'none'
    if (b) {
      d.setAttribute('cx', x)
      d.setAttribute('cy', videoChart ? 8 + (68 * b[1]) / 720 : 76 - (68 * b[2]) / +d.dataset.max)
    }
  }
  if (mode === 'source') overlay(frame, camera, selected)
  else world.update(data, frame, selected, options, part)
}
$('altplot').onclick = (e) => {
  const r = $('altplot').querySelector('svg')?.getBoundingClientRect()
  if (r && videoChart) setMode('source')
  if (r) seek(Math.round(((((e.clientX - r.left) / r.width) * 900 - 41) / 847) * (data.n - 1)))
}
let pendingLoad
function load(id) {
  pendingLoad?.abort()
  pendingLoad = new AbortController()
  const { signal } = pendingLoad
  pause()
  message(data ? '' : 'Chargement…')
  $('dialog').close()
  return loadSequence(id, signal).catch((error) => {
    if (!signal.aborted) message(error.message)
  })
}
function showWorkspace(ready) {
  message('')
  $('checks').hidden = true
  $('empty').hidden = ready
  $('analysis').disabled = !ready
  for (const el of document.querySelectorAll('.headline, .layout, footer')) el.hidden = !ready
}
async function loadSequence(id, signal) {
  library = await api('library', { signal })
  $('library').disabled = !library.length
  if (!library.length) {
    data = null
    playback.open(null)
    showWorkspace(false)
    return
  }
  const requested = id || new URLSearchParams(location.search).get('sequence')
  if (requested && !library.some((r) => r.key === requested))
    throw new Error('Séquence introuvable. Choisis un autre échange dans « Séquences ».')
  // Library order breaks ties in favour of the most recent analysis.
  const nextKey = requested || library.reduce((best, row) => (row.views > best.views ? row : best)).key
  const next = await api('rally/' + nextKey, { signal })
  if (!next.imageOnly && !world) {
    const { makeWorld } = await import('./world.js')
    if (signal.aborted) return
    world = makeWorld(players.select)
  }
  key = nextKey
  data = next
  if (id) {
    const url = new URL(location.href)
    url.searchParams.set('sequence', id)
    history.replaceState(null, '', url)
  }
  showWorkspace(true)
  showReplay()
}
function showReplay() {
  playback.open(data)
  postures.open(data, key)
  options = { ...options, poses: !!data.poses }
  $('title').textContent = data.name
  $('contacts').disabled = !data.review
  if (!data.review)
    message(
      data.review === null
        ? 'Annotations illisibles. Les fichiers sont conservés.'
        : 'Redémarre le serveur pour activer les annotations.',
    )
  showChecks(data)
  showChanges()
  const pixels = !!data.imageOnly
  for (const el of document.querySelectorAll('#d3,#d2,.teams,.legend .teamA,.legend .teamB'))
    el.hidden = pixels
  $('imageHelp').hidden = !pixels
  videoChart =
    pixels || (data.views.length === 1 && !data.ball.some(Boolean) && data.views[0].ball.some(Boolean))
  $('ballTitle').textContent = videoChart ? 'Ballon dans l’image' : 'Hauteur du ballon'
  $('meta').innerHTML = (
    pixels
      ? ['Suivi vidéo', 'Positions en pixels', data.fps + ' i/s']
      : [
          data.date,
          '6 contre 6',
          'Filet de référence ' + fmt(data.net ?? 2.43, 2) + ' m',
          data.views.length + ' caméra' + (data.views.length > 1 ? 's' : ''),
          data.fps + ' i/s',
        ]
  )
    .filter(Boolean)
    .map((s) => '<b>' + esc(s) + '</b>')
    .join('<em>•</em>')
  events()
  $('altplot').innerHTML = chart(data, videoChart)
  $('depth').hidden = !data.ballGeometry?.some(Boolean)
  fragileFrames =
    data.ballGeometry?.flatMap((g, i) => (g && (g.fragile || nearNetTape(data.ball[i])) ? [i] : [])) || []
  $('nextWeak').hidden = !fragileFrames.length
  $('nextWeak').textContent = fragileFrames.length + ' à vérifier ›'
  $('ballType').dataset.method = videoChart
    ? 'Y depuis le haut'
    : data.ball.some((p) => p?.[3] === 'model')
      ? 'Estimation 3D'
      : data.ball.some(Boolean)
        ? 'Triangulation'
        : 'Non mesurée'
  $('foot').textContent = sourceSummary(data)
  players.open(data)
  setMode(videoChart || (data.poses && !Object.keys(data.poses.space).length) ? 'source' : 'd3')
}
function showChanges() {
  const panel = $('changes')
  const candidates = data.contactCandidates || []
  panel.hidden = !candidates.length
  panel.textContent = 'Changements de trajectoire à revoir'
  for (const k of candidates) {
    const b = document.createElement('button')
    const contact = data.review?.contacts.find((c) => c.frame === k)
    b.textContent = fmt(k / data.fps, 2) + ' s' + (contact ? ' · ' + contactLabel(contact) : '')
    b.title = contact
      ? 'Revoir le repère manuel'
      : 'Revoir la vidéo puis utiliser « Contacts » pour annoter cette image.'
    b.onclick = () => replayAround(k)
    panel.append(b)
  }
}
function showChecks(data) {
  const checks = []
  const { rotated = [], uncertain = [] } = data.orientation || {}
  if (rotated.length) {
    checks.push(
      `Camps alignés sur la caméra 1. Rotation automatique de 180° sur ${rotated.length === 1 ? 'la vue' : 'les vues'} ${rotated.join(', ')}.`,
    )
  }
  if (uncertain.length) {
    checks.push(
      `Vérifie les camps A et B sur ${uncertain.length === 1 ? 'la vue' : 'les vues'} ${uncertain.join(', ')} avant d’interpréter les mesures.`,
    )
  }
  if (data.syncWarnings?.length) {
    const pairs = data.syncWarnings.map(({ views }) => views.join(' et ')).join(', ')
    checks.push(
      `Décalage possible entre les caméras ${pairs}. Vérifie le même contact de balle avant d’utiliser la 3D.`,
    )
  }
  if (data.players.some((p) => p.airborne?.length)) {
    checks.push('Sauts probables exclus des déplacements. Les chiffres portent sur chaque portion au sol.')
  }
  const panel = $('checks')
  if (data.identityChecks?.length)
    checks.push('Les statistiques et les maillots sont séparés au croisement signalé.')
  if (!data.imageOnly && data.views.length === 1 && data.views[0].ball.some((p, i) => p && !data.ball[i]))
    checks.push('Profondeur incertaine sur une partie du trajet. Vérifie le ballon en vidéo.')
  panel.textContent = checks.join(' ')
  function reviewButton(label, frame, detail) {
    const button = document.createElement('button')
    button.textContent = `${label} · ${fmt(frame / data.fps, 2)} s`
    button.title = detail
    button.onclick = () => replayAround(Math.round(frame))
    panel.append(' ', button)
  }
  for (const { frame, height, sameSide } of data.netReviews || []) {
    const side = sameSide ? ' Le tracé revient du même côté.' : ''
    reviewButton(
      'Action au filet à revoir',
      frame,
      `Le tracé coupe le plan du filet à ${fmt(height, 2)} m.${side} Le calcul ignore la déformation du filet.`,
    )
  }
  for (const { frame, ids } of data.identityChecks || []) {
    reviewButton(
      'Croisement à vérifier · ' + ids.join(' et '),
      frame,
      'Les pistes ont pu échanger leurs identités. Vérifie les maillots.',
    )
  }
  panel.hidden = !panel.textContent
}
function sourceSummary(data) {
  const guided = data.ball.filter((p) => p?.[3] === 'guided').length
  const recovered = data.views.reduce((n, v) => n + (v.ballSearch?.length || 0), 0)
  const parts = [data.credit || 'Analyse locale']
  if (data.synthetic && data.events.length) parts.push('Contacts prédéfinis pour la démo')
  if (data.views.length === 1) {
    parts.push(`Ballon repéré sur ${data.views[0].ball.filter(Boolean).length}/${data.n} images`)
    if (!data.imageOnly)
      parts.push(`Hauteur estimée sur ${data.ball.filter(Boolean).length}/${data.n} images`)
  } else {
    parts.push(`Ballon triangulé sur ${data.ball.filter(Boolean).length}/${data.n} images`)
  }
  if (guided) parts.push(`${guided} avec aide (points orange)`)
  if (recovered) parts.push(`${recovered} ${recovered > 1 ? 'pointages aidés' : 'pointage aidé'} en vidéo`)
  return parts.join(' · ')
}
function events() {
  if (!data) return
  $('events').innerHTML = ''
  const manual = data.review?.contacts || []
  $('contacts').querySelector('span').textContent = manual.length ? 'Contacts · ' + manual.length : 'Contacts'
  const markers = new Map(data.events)
  for (const c of manual) markers.set(c.frame, contactLabel(c))
  let end = -5
  for (const [k, name] of [...markers].sort(([a], [b]) => a - b)) {
    const b = document.createElement('button'),
      frac = k / Math.max(data.n - 1, 1)
    if (manual.some((c) => c.frame === k)) b.className = 'manual'
    b.textContent = name
    b.onclick = () => seek(k)
    $('events').appendChild(b)
    const width = $('seek').clientWidth
    const x = Math.max(0, Math.min(width - b.clientWidth, frac * width - b.clientWidth / 2))
    if (x < end) {
      b.remove()
      continue
    }
    b.style.left = x + 'px'
    b.style.setProperty('--pin', frac * width - x + 'px')
    end = x + b.clientWidth + 4
  }
}
new ResizeObserver(events).observe($('seek'))
$('import').onclick = () => openImport({ $, api, dialog, load, esc, message })
$('firstImport').onclick = () => $('import').click()
$('recalibrate').onclick = () => openImport({ $, api, dialog, load, esc, message }, data)
load()
