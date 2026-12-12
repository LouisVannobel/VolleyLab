// Match Video.index in volley/video.py, including exact half-frame ties.
export function frameIndex(seconds, rate = 24) {
  return Math.floor(seconds * rate + 0.5 + 1e-9)
}

export function mediaFrame(view, frame, fps) {
  return frameIndex(view.start + frame / fps, view.mediaFps)
}

export function seekTime(view, frame, fps) {
  // Seek inside the selected frame to avoid landing on the preceding image.
  return (mediaFrame(view, frame, fps) + 0.5) / (view.mediaFps || 24)
}

export function analysisFrame(view, seconds, fps) {
  const rate = view.mediaFps || 24
  // Allow for timestamp truncation to microseconds plus floating-point rounding.
  const source = Math.floor((seconds + 2e-6) * rate)
  // Keep the latest analysed sample until its successor appears on screen.
  const nearest = Math.max(0, Math.round((source / rate - view.start) * fps))
  return nearest > 0 && mediaFrame(view, nearest, fps) > source ? nearest - 1 : nearest
}
