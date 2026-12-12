import { angles, poseReadout } from './pose.js'
import { fmt } from './stats.js'

export function posePanel({ $, api, show, seek }) {
  const button = $('poseAction'),
    info = $('poseDetails'),
    choice = $('jointChoice'),
    chart = $('jointHistory')
  let current, path, portion, is3d
  const spatial = () => Object.keys(current.poses.space).length > 0
  function display(visible) {
    button.setAttribute('aria-pressed', String(visible))
    button.textContent = current.poses ? 'Squelettes' : 'Calculer les squelettes'
    info.textContent = current.poses
      ? 'Afficher les articulations estimées sur les joueurs.'
      : 'Estimation locale des coudes, poignets, épaules, hanches, genoux et chevilles.'
    choice.hidden = chart.hidden = true
  }
  async function compute(sequence, job) {
    const analysis = current
    button.disabled = true
    try {
      const task = job || (await api('poses/' + sequence, { method: 'POST' })).key
      while (current === analysis) {
        const state = await api('jobs/' + task)
        if (current !== analysis) return
        if (state.status === 'error') throw new Error(state.detail)
        if (state.status === 'done') break
        button.textContent =
          state.status === 'queued' ? 'En attente…' : 'Articulations · ' + state.progress + ' %'
        await new Promise((resolve) => setTimeout(resolve, 900))
      }
      if (current !== analysis) return
      const result = await api('rally/' + sequence)
      if (current !== analysis) return
      if (!result.poses) throw new Error('Données indisponibles. Relance le calcul.')
      current.poses = result.poses
      display(true)
      show(true, spatial() ? 'd3' : 'source')
    } catch (error) {
      if (current === analysis) {
        display(false)
        info.textContent = error.message
      }
    } finally {
      if (current === analysis) button.disabled = false
    }
  }
  function open(data, key) {
    current = data
    path = portion = null
    $('posePanel').hidden = !!data.synthetic
    button.disabled = false
    display(!!data.poses)
    button.onclick = () => {
      if (!data.poses) return compute(key)
      const visible = button.getAttribute('aria-pressed') !== 'true'
      display(visible)
      show(visible, visible && !spatial() ? 'source' : null)
    }
    if (data.poseJob) compute(key, data.poseJob)
  }
  function plot() {
    const { start, end } = portion
    const values = path.slice(start, end).map((points) => angles(points, is3d))
    const x = (i) => (900 * i) / (end - start - 1)
    for (const [side, id] of ['leftJoint', 'rightJoint'].entries()) {
      const at = Number(choice.value) + side
      const line = values
        .map((row, i) => {
          if (row[at] === null) return ''
          const point = x(i).toFixed(1) + ' ' + (100 - row[at] / 1.8).toFixed(1)
          if (i && values[i - 1][at] !== null) return 'L' + point
          // A round zero-length stroke keeps a single observation visible.
          return 'M' + point + (values[i + 1]?.[at] == null ? 'h0' : '')
        })
        .join(' ')
      $(id).setAttribute('d', line)
    }
    $('jointPeriod').textContent =
      fmt(start / current.fps, 2) + ' – ' + fmt((end - 1) / current.fps, 2) + ' s'
    chart.querySelector('svg').onclick = (e) => {
      const rect = e.currentTarget.getBoundingClientRect()
      seek(start + Math.round(((e.clientX - rect.left) / rect.width) * (end - start - 1)))
    }
  }
  choice.onchange = plot
  function render(selected, frame, mode, camera, part) {
    if (!current.poses || button.getAttribute('aria-pressed') !== 'true') return
    const tracks = mode === 'source' ? current.poses.views[camera] : current.poses.space
    const next = tracks[selected]
    info.textContent = !next
      ? 'Articulations disponibles en vidéo uniquement.'
      : mode === 'd2'
        ? 'Articulations visibles en vidéo ou en 3D.'
        : poseReadout(current.poses, selected, frame, mode, camera)
    choice.hidden = chart.hidden = mode === 'd2' || !next || !part || part.end - part.start < 2
    if (chart.hidden) return
    if (path !== next || portion !== part) {
      path = next
      is3d = mode === 'd3'
      portion = part
      plot()
    }
    const x = (900 * (frame - part.start)) / (part.end - part.start - 1)
    $('jointCursor').setAttribute('transform', 'translate(' + x + ' 0)')
  }
  return { open, render }
}
