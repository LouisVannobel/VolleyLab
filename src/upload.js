import { frameIndex } from './time.js'

const refs = [
  [-9, -4.5],
  [9, -4.5],
  [9, 4.5],
  [-9, 4.5],
  [0, -4.5],
  [0, 4.5],
  [-3, -4.5],
  [-3, 4.5],
  [3, -4.5],
  [3, 4.5],
]
const wait = (ms) => new Promise((r) => setTimeout(r, ms))
const draftKey = 'volleylab.import.v1'
function restoreDraft() {
  try {
    const draft = JSON.parse(sessionStorage.getItem(draftKey))
    if (draft?.views?.[draft.index] && draft.views.every((v) => Array.isArray(v.points)))
      return { ...draft, polling: false }
  } catch {
    // Browsers can disable storage for a local origin.
  }
  return null
}
let current = restoreDraft()
function saveDraft() {
  try {
    if (current) sessionStorage.setItem(draftKey, JSON.stringify(current))
    else sessionStorage.removeItem(draftKey)
  } catch {
    // The form remains usable in memory.
  }
}
window.addEventListener('pagehide', saveDraft)
const padded = (points) => Array.from({ length: 10 }, (_, i) => points[i] || null)
export function openImport({ $, api, dialog, load, esc, message }, existing = null) {
  if (existing?.imageOnly && !current) {
    const v = existing.views[0]
    const duration = existing.n / existing.fps
    current = {
      name: existing.name,
      fps: existing.fps,
      duration,
      index: 0,
      views: [
        {
          key: v.key,
          mediaFps: v.mediaFps,
          offset: v.offset || 0,
          start: v.start,
          duration: v.duration ?? v.start + duration,
          ref: v.start,
          points: padded([]),
        },
      ],
    }
  }
  if (current) {
    show()
    return
  }
  dialog(
    'Nouvelle analyse',
    `<p>Choisis un à quatre angles du <b>même échange</b>. Les vidéos restent sur ce PC. Jusqu’à 600 Mo par fichier et 60 secondes d’analyse à la fois.</p>
    <div class="stack"><input type="file" id="files" multiple accept="video/*,.mkv,.webm,.mov,.mp4,.ogv,.avi,.mts,.m4v"><p class="message" id="issue"></p>
    <div class="row"><label>Début dans le fichier (s) <input id="offset" type="number" step="any" min="0" max="86399" value="0"></label>
    <label>Durée max. (s) <input id="window" type="number" step="any" min="0.125" max="60" value="60"></label></div>
    <button class="accent" id="auto">Analyser automatiquement</button>
    <button class="outline" id="prepare">Régler l’extrait et les repères</button></div>
    <p>En automatique, une caméra suffit. L’analyse se fait à 24 i/s. Si le terrain est incertain, les trajectoires restent en pixels. Pour plusieurs angles, vérifie d’abord la synchronisation.</p>`,
  )
  $('auto').onclick = () => submit(() => upload(true))
  $('prepare').onclick = () => submit(() => upload(false))
  async function submit(action) {
    // Closing the modal leaves the upload running. Keep all entry points locked until it settles.
    const controls = [
      $('import'),
      $('firstImport'),
      $('recalibrate'),
      ...$('modal').querySelectorAll(':enabled'),
    ]
    for (const control of controls) control.disabled = true
    try {
      await action()
    } catch (e) {
      if ($('dialog').open && $('issue')) $('issue').textContent = e.message
      else message(e.message)
    } finally {
      for (const control of controls) control.disabled = false
    }
  }
  async function discard(batch) {
    if (batch) await api('discard', { method: 'POST', headers: { 'X-Import': batch }, keepalive: true })
  }
  async function upload(automatic) {
    const files = [...$('files').files]
    const offset = $('offset').valueAsNumber
    const duration = $('window').valueAsNumber
    if (!(offset >= 0 && offset < 86400 && duration >= 0.125 && duration <= 60)) {
      $('issue').textContent = 'Vérifie le début et choisis une durée de 0,125 à 60 secondes.'
      return
    }
    if (!files.length || files.length > 4 || files.some((f) => f.size > 600 * 1024 * 1024)) {
      $('issue').textContent = 'Choisis de 1 à 4 vidéos de 600 Mo maximum chacune.'
      return
    }
    const button = $(automatic ? 'auto' : 'prepare')
    const batch = crypto.randomUUID()
    const views = []
    try {
      for (const file of files) {
        button.textContent = 'Préparation de la caméra ' + (views.length + 1) + ' sur ' + files.length + '…'
        const form = new FormData()
        form.append('file', file)
        const length = automatic && files.length === 1 ? duration : 120
        const v = await api(`upload?offset=${offset}&length=${length}`, {
          method: 'POST',
          headers: { 'X-Import': batch },
          body: form,
        })
        views.push({
          ...v,
          points: padded(v.points),
          fixed: false,
          flip: false,
        })
      }
      current = {
        batch,
        views,
        name: files[0].name.replace(/\.[^.]*$/, '').slice(0, 90) || 'Échange',
        fps: 24,
        duration,
        index: 0,
      }
      saveDraft()
      if (automatic && views.length === 1) {
        current.duration = Math.min(duration, views[0].duration)
        await launch(current, !views[0].automatic, true)
      } else if ($('dialog').open && button.isConnected) show()
    } catch (e) {
      if (!current) await discard(batch)
      if ($('dialog').open && button.isConnected) $('issue').textContent = e.message
      else message(e.message)
      button.textContent = 'Réessayer'
    }
  }
  function show(im = new Image()) {
    const project = current
    if (project.job) {
      monitor(project)
      return
    }
    const { views, index } = project,
      v = views[index]
    let revision = 0
    let pin = v.points.findIndex((p) => !p)
    if (pin === -1) pin = 0
    const dots = refs
      .map(
        ([x, y], i) =>
          `<g data-pin="${i}" style="cursor:pointer"><circle cx="${120 + 10 * x}" cy="${60 + 10 * y}" r="9" stroke="#f4f6fb"/><text x="${120 + 10 * x}" y="${64 + 10 * y}" font-size="10" text-anchor="middle" fill="white">${i + 1}</text></g>`,
      )
      .join('')
    dialog(
      'Calibrer les angles',
      `<div class="row"><input class="grow" id="name" maxlength="90" value="${esc(project.name)}" aria-label="Nom de la séquence"><select id="views" aria-label="Caméra">${views.map((v, i) => '<option value="' + i + '" ' + (i === index ? 'selected' : '') + '>Caméra ' + (i + 1) + '</option>').join('')}</select></div>
      <p>${v.matched ? 'Cadrage reconnu dans les séquences locales. Vérifie la position des repères récupérés.' : v.score ? 'Terrain proposé automatiquement. Vérifie que le tracé correspond aux lignes.' : 'Terrain incomplet. Sélectionne un numéro sur le plan, puis son emplacement dans la vidéo. Place au moins deux points sur chaque ligne de touche.'}</p>
      <div class="row"><svg viewBox="0 0 240 120" class="sample"><rect x="30" y="15" width="180" height="90" fill="#996541" stroke="white"/><path d="M90 15V105M120 15V105M150 15V105" stroke="white"/><g fill="white" font-size="13"><text x="54" y="64">A</text><text x="172" y="64">B</text></g>${dots}</svg>
      <div class="grow"><p class="pin" id="pin"></p><label>Image de référence (s) <input type="number" step=".04" min="0" max="${v.duration - 0.04}" id="ref" value="${v.ref}"></label>
      <button id="clear" class="outline">Effacer les points</button>
      <button id="detect" class="outline">Redétecter sur l’extrait</button></div></div>
      <canvas id="frame" width="1280" height="720"></canvas>
      <div class="row"><label>Début (s) <input id="start" type="number" step=".04" min="0" max="${v.duration - 0.1}" value="${v.start}"></label>
      <label><input id="fixed" type="checkbox" ${v.fixed ? 'checked' : ''}> Caméra fixe</label>
      <label><input type="checkbox" id="flip" ${v.flip ? 'checked' : ''}> Rotation de 180°</label></div>
      ${
        views.length > 1
          ? `<label><input type="checkbox" id="autoOrient"
        ${views.some((w) => w.flip) ? 'disabled' : views[0].autoOrient !== false ? 'checked' : ''}>
        Aligner les camps sur la caméra 1 si les positions des joueurs le permettent</label>
        <p>Choisis le même contact de balle dans chaque vue et vérifie les camps A et B. Une rotation manuelle désactive l’alignement automatique pour toutes les vues.</p>`
          : ''
      }
      <div class="row"><button id="preview" class="outline">Aperçu du début</button><label>Durée (s) <input type="number" id="length" step=".1" min=".5" max="60"></label><select id="rate"><option value="6">6 i/s</option><option value="12">12 i/s</option><option value="24">24 i/s</option></select></div>
      <p>À 24 i/s, le mouvement, la couleur et le contraste aident à retrouver le ballon. Les cadences plus basses accélèrent le calcul.</p>
      ${views.length === 1 ? '<button class="outline" id="pixels">Suivre dans la vidéo sans repères · pixels</button>' : ''}
      <p id="issue" class="message"></p><div class="row"><button id="cancel">Abandonner</button><button id="launch" class="accent grow">Analyser en local</button></div>`,
    )
    const canvas = $('frame'),
      ctx = canvas.getContext('2d')
    let preview = false
    const resetImage = () => {
      im.src = '/api/frame/' + v.key + '?t=' + (preview ? v.start : v.ref)
    }
    function draw() {
      if (!canvas.isConnected || !im.naturalWidth) return
      ctx.drawImage(im, 0, 0)
      ctx.lineWidth = 3
      $('pin').textContent = preview
        ? 'Aperçu · ' + v.start + ' s'
        : 'Repère ' + (pin + 1) + ' · ' + v.points.filter(Boolean).length + ' placés'
      document
        .querySelectorAll('[data-pin]')
        .forEach((g) =>
          g
            .querySelector('circle')
            .setAttribute(
              'fill',
              +g.dataset.pin === pin ? '#476f13' : v.points[+g.dataset.pin] ? '#267db0' : '#303740',
            ),
        )
      if (preview) return
      for (const [a, b] of [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [6, 7],
        [8, 9],
      ]) {
        if (!v.points[a] || !v.points[b]) continue
        ctx.strokeStyle = '#c1fb65'
        ctx.beginPath()
        ctx.moveTo(...v.points[a])
        ctx.lineTo(...v.points[b])
        ctx.stroke()
      }
      v.points.forEach((p, i) => {
        if (!p) return
        ctx.beginPath()
        ctx.arc(...p, 14, 0, Math.PI * 2)
        ctx.fillStyle = i === pin ? '#476f13' : '#10202c'
        ctx.fill()
        ctx.strokeStyle = '#fff'
        ctx.stroke()
        ctx.font = 'bold 17px Inter'
        ctx.textAlign = 'center'
        ctx.fillStyle = '#fff'
        ctx.fillText(i + 1, p[0], p[1] + 6)
      })
    }
    im.onload = draw
    im.onerror = () => {
      if (canvas.isConnected) $('issue').textContent = 'Image indisponible. Choisis un autre instant.'
    }
    if (im.naturalWidth) draw()
    else resetImage()
    document.querySelectorAll('[data-pin]').forEach(
      (g) =>
        (g.onclick = () => {
          pin = +g.dataset.pin
          draw()
        }),
    )
    canvas.onclick = (e) => {
      if (preview || !im.naturalWidth) return
      revision++
      const r = canvas.getBoundingClientRect()
      v.points[pin] = [((e.clientX - r.left) * 1280) / r.width, ((e.clientY - r.top) * 720) / r.height]
      const next = v.points.findIndex((p) => !p)
      pin = next >= 0 ? next : (pin + 1) % 10
      draw()
    }
    $('clear').onclick = () => {
      revision++
      v.points.fill(null)
      pin = 0
      draw()
    }
    for (const id of ['start', 'length', 'ref']) $(id).oninput = () => revision++
    let detecting = false
    $('detect').onclick = async (e) => {
      const button = e.currentTarget
      const requested = revision
      const valid = () =>
        button.isConnected && $('dialog').open && !$('launch').disabled && requested === revision
      detecting = true
      button.disabled = true
      button.textContent = 'Détection…'
      try {
        const proposal = await api(
          'prepare/' + v.key + '?start=' + v.start + '&duration=' + project.duration,
          { method: 'POST' },
        )
        if (!valid()) return
        if (!proposal.points.length)
          throw new Error(
            'Repères insuffisants sur cet extrait. Tu peux conserver les points actuels ou choisir le suivi en pixels pour une seule vue.',
          )
        Object.assign(v, proposal, { matched: !!proposal.matched, points: padded(proposal.points) })
        show()
      } catch (err) {
        if (valid()) $('issue').textContent = err.message
      } finally {
        button.textContent = 'Redétecter sur l’extrait'
        detecting = false
        if (button.isConnected) button.disabled = $('launch').disabled
      }
    }
    $('rate').value = project.fps
    $('rate').onchange = (e) => {
      project.fps = +e.target.value
      duration()
    }
    $('name').oninput = (e) => (project.name = e.target.value)
    $('views').onchange = (e) => {
      project.index = +e.target.value
      show()
    }
    $('ref').onchange = (e) => {
      const ref = e.target.valueAsNumber
      e.target.value = v.ref
      if (!(ref >= 0 && ref < v.duration)) {
        $('issue').textContent = 'Image de référence hors de la vidéo. Les repères sont conservés.'
        return
      }
      if (frameIndex(ref, v.mediaFps) === frameIndex(v.ref, v.mediaFps)) return
      const requested = revision
      submit(async () => {
        const next = new Image()
        next.src = '/api/frame/' + v.key + '?t=' + ref
        try {
          await next.decode()
        } catch {
          throw new Error('Image indisponible. Les repères sont conservés.')
        }
        if (!canvas.isConnected || !$('dialog').open || requested !== revision) return
        Object.assign(v, { ref, points: padded([]), score: 0, matched: false })
        show(next)
      })
    }
    $('preview').onclick = () => {
      preview = !preview
      $('preview').textContent = preview ? 'Revenir aux repères' : 'Aperçu du début'
      resetImage()
    }
    function duration() {
      const max = Math.min(60, ...views.map((w) => w.duration - w.start))
      project.requestedDuration ??= project.duration > 0 ? project.duration : 60
      const length = Math.min(project.requestedDuration, max)
      const valid = views.every((w) => w.start >= 0) && length * project.fps >= 3 - 0.0013
      for (const id of ['pixels', 'launch']) if ($(id)) $(id).disabled = !valid
      $('detect').disabled = detecting || !valid
      $('issue').textContent = valid
        ? ''
        : 'Vérifie le début et la durée. Prévois au moins trois images dans chaque vidéo.'
      if (valid) project.duration = length
      $('length').value = valid ? length : project.requestedDuration
    }
    duration()
    $('start').onchange = (e) => {
      v.start = e.target.valueAsNumber
      duration()
      if (preview) resetImage()
    }
    $('length').onchange = (e) => {
      project.requestedDuration = +e.target.value
      duration()
    }
    $('fixed').onchange = (e) => (v.fixed = e.target.checked)
    if ($('autoOrient'))
      $('autoOrient').onchange = (e) => {
        for (const view of views) view.autoOrient = e.target.checked
      }
    $('flip').onchange = (e) => {
      v.flip = e.target.checked
      if ($('autoOrient')) {
        $('autoOrient').disabled = views.some((w) => w.flip)
        $('autoOrient').checked = !$('autoOrient').disabled && views[0].autoOrient !== false
      }
    }
    $('cancel').onclick = (e) => {
      const button = e.currentTarget
      submit(async () => {
        await discard(project.batch)
        current = null
        saveDraft()
        if (button.isConnected) $('dialog').close()
      })
    }
    if ($('pixels')) $('pixels').onclick = () => submit(() => launch(project, true))
    $('launch').onclick = () => {
      const missing = views.findIndex((w) => w.points.filter(Boolean).length < 4)
      if (missing >= 0) {
        $('issue').textContent = 'Complète les repères de la caméra ' + (missing + 1) + '.'
        return
      }
      submit(() => launch(project, false))
    }
  }
  async function launch(project, imageOnly, automatic = false) {
    const origin = $(automatic ? 'auto' : 'launch')
    const visible = () => $('dialog').open && !!origin?.isConnected
    Object.assign(project, { imageOnly, automatic })
    try {
      const res = await api('analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(project),
      })
      project.job = res.key
      saveDraft()
      monitor(project, visible())
    } catch (e) {
      if (visible()) {
        show()
        $('issue').textContent = e.message
      } else message(e.message)
    }
  }
  async function monitor(project, visible = true) {
    if (visible)
      dialog(
        'Analyse en cours',
        (project.imageOnly
          ? '<p>Suivi des personnes et du ballon dans l’image, en pixels…</p>'
          : '<p>Recalage des caméras, suivi des joueurs et recherche du ballon…</p>') +
          '<div class="stack"><progress id="progress" max="100"></progress><p id="percent"></p></div>',
      )
    if (project.polling) return
    project.polling = true
    try {
      while (true) {
        const job = await api('jobs/' + project.job)
        if (job.status === 'error') throw new Error(job.detail)
        if (job.status === 'done') {
          current = null
          saveDraft()
          if ($('dialog').open && $('progress')) await load(job.key)
          else message('Analyse terminée. Recharge la page pour la retrouver dans Séquences.')
          return
        }
        if ($('progress')) {
          $('progress').value = job.progress
          $('percent').textContent = job.status === 'queued' ? 'En attente…' : job.progress + ' %'
        }
        await wait(700)
      }
    } catch (e) {
      project.job = null
      project.polling = false
      saveDraft()
      if ($('dialog').open && $('progress')) {
        show()
        $('issue').textContent = e.message
      } else message(e.message)
    }
  }
}
