import { fmt } from './stats.js'
import { analysisFrame, seekTime } from './time.js'

const clock = (s) => String(Math.floor(s / 60)).padStart(2, '0') + ':' + fmt(s % 60, 2).padStart(5, '0')
const playbackError = 'Lecture impossible. Vérifie le fichier source et les autorisations du navigateur.'

export function createPlayback({ $, message, showMode, render }) {
  const video = $('movie').querySelector('video')
  let data,
    mode = 'd3',
    camera = 0,
    frame = 0,
    playing = false,
    loop = false,
    replay = null,
    pos = 0,
    stamp = 0,
    animation

  function open(next) {
    pause()
    data = next
    if (!data) {
      video.removeAttribute('src')
      video.load()
      return
    }
    $('camera').innerHTML = data.views
      .map((v, i) => '<option value="' + i + '">Caméra ' + (i + 1) + '</option>')
      .join('')
    $('duration').textContent = clock((data.n - 1) / data.fps)
    $('time').max = data.n - 1
    frame = data.preview || 0
    changeVideo(0)
  }

  function changeVideo(index) {
    camera = index
    video.src = '/api/media/' + data.views[camera].key
  }
  $('camera').onchange = () => {
    changeVideo(+$('camera').value)
    render()
  }
  video.onloadedmetadata = () => {
    if (!data) return
    if ($('notice').textContent === playbackError) message('')
    sync()
    if (mode === 'source') {
      render()
      if (playing) startVideo()
    }
  }
  function sync() {
    if (!video.readyState) return
    const t = seekTime(data.views[camera], frame, data.fps)
    if (Math.abs(video.currentTime - t) > 0.001) video.currentTime = t
  }

  function setMode(next) {
    if (!data) return
    if (playing) {
      cancelTick()
      // Loading a camera can leave the last video callback several seconds behind.
      if (mode === 'source') {
        pos = frame
        stamp = performance.now()
      }
    }
    mode = data.imageOnly ? 'source' : next
    showMode(mode)
    if (mode === 'source') {
      sync()
      if (video.error) playbackFailed()
      else if (playing) startVideo()
    } else video.pause()
    update(frame)
    if (playing) scheduleTick()
  }

  function update(k) {
    frame = Math.max(0, Math.min(k, data.n - 1))
    $('time').value = frame
    $('time').style.setProperty('--at', (frame / Math.max(1, data.n - 1)) * 100 + '%')
    $('elapsed').textContent = clock(frame / data.fps)
    if (mode === 'source' && !playing) sync()
    render()
  }
  function seek(k) {
    pause()
    update(k)
  }
  function replayAround(start, end = start) {
    seek(Math.max(0, start - Math.round(data.fps)))
    setMode('source')
    replay = { start, stop: Math.min(data.n - 1, end + Math.round(data.fps)) }
    play()
  }
  function pause() {
    replay = null
    video.pause()
    if (!playing) return
    playing = false
    cancelTick()
    if (mode === 'source') sync()
    $('play').setAttribute('aria-pressed', 'false')
  }
  function playbackFailed() {
    pause()
    message(playbackError)
  }
  video.onerror = () => {
    // A camera can fail before loadedmetadata has a chance to resume playback.
    if (data && mode === 'source' && video.error) playbackFailed()
  }
  function startVideo() {
    const source = video.src
    video.playbackRate = +$('speed').value
    video.play().catch((error) => {
      if (error.name === 'AbortError' || source !== video.src || !playing || mode !== 'source') return
      playbackFailed()
    })
  }
  function play() {
    if (!data) return
    if (playing) return pause()
    pos = frame === data.n - 1 ? 0 : frame
    update(pos)
    playing = true
    scheduleTick()
    if (mode === 'source') startVideo()
    stamp = performance.now()
    $('play').setAttribute('aria-pressed', 'true')
  }

  function scheduleTick() {
    animation =
      mode === 'source' && video.requestVideoFrameCallback
        ? video.requestVideoFrameCallback(animate)
        : requestAnimationFrame(animate)
  }
  function cancelTick() {
    if (mode === 'source' && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(animation)
    else cancelAnimationFrame(animation)
  }
  video.onended = () => {
    if (playing && mode === 'source') {
      cancelTick()
      animate(performance.now())
    }
  }
  function animate(now, presented) {
    if (!playing) return
    // Video follows the presented image. Court views keep a fractional position between ticks.
    const film = mode === 'source'
    const ended = film && video.ended
    if (film && !video.paused && !video.seeking)
      pos = analysisFrame(data.views[camera], presented?.mediaTime ?? video.currentTime, data.fps)
    else if (!film) pos += (Math.max(0, now - stamp) * +$('speed').value * data.fps) / 1000
    stamp = now
    if (replay && (pos >= replay.stop || ended)) return seek(replay.start)
    if (pos >= data.n || ended) {
      if (!loop) return seek(data.n - 1)
      pos = 0
      update(0)
      if (film) {
        sync()
        startVideo()
      }
    } else if (Math.floor(pos) !== frame) update(Math.floor(pos))
    scheduleTick()
  }

  $('home').onclick = () => seek(0)
  $('end').onclick = () => seek(data.n - 1)
  $('back').onclick = () => seek(frame - 1)
  $('forward').onclick = () => seek(frame + 1)
  $('play').onclick = play
  $('loop').onclick = () => {
    $('loop').classList.toggle('on', (loop = !loop))
  }
  $('speed').onchange = () => (video.playbackRate = +$('speed').value)
  $('time').oninput = (e) => seek(+e.target.value)
  document.addEventListener('keydown', (e) => {
    if (!data || $('dialog').open || ['INPUT', 'SELECT'].includes(e.target.tagName)) return
    if (['Space', 'ArrowLeft', 'ArrowRight'].includes(e.code)) {
      e.preventDefault()
      if (e.code === 'Space') play()
      else seek(frame + (e.code === 'ArrowLeft' ? -1 : 1))
    }
  })

  return {
    open,
    setMode,
    seek,
    replayAround,
    pause,
    get frame() {
      return frame
    },
    get mode() {
      return mode
    },
    get camera() {
      return camera
    },
  }
}
