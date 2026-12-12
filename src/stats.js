export const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d).replace('.', ',') : '—')
export const coverage = (path) => Math.round((100 * path.filter((p) => p && p[2] === 1).length) / path.length)
export function airborneAt(player, frame) {
  return player.airborne?.some(([start, end]) => start <= frame && frame < end) ?? false
}
// A missing interval is longer than the short interpolations already performed in tracking.
// Recompute on older and trimmed recordings as well, without altering the source file.
export function identityBreaks(checks, id) {
  return new Set(checks?.filter((c) => c.ids.includes(id)).map((c) => c.frame))
}
export function segments(path, breaks) {
  const runs = []
  for (let i = 0; i < path.length; i++) {
    if (!path[i]) continue
    if (!path[i - 1] || breaks?.has(i)) runs.push([i, i + 1])
    else runs.at(-1)[1] = i + 1
  }
  return runs
}
// Subtracting decimal court coordinates can put an exact 10 m/s step just below the cutoff.
export const belowSpeedLimit = (speed) => speed < 10 - 1e-12

function stats(path, fps, start) {
  let distance = 0,
    directDistance = null,
    assistedDistance = 0,
    front = 0,
    peak = null,
    peakStart = null,
    peakEnd = null,
    peakDetections = null,
    fastestGap = null,
    reliableWindows = 0,
    lastRejected = -1,
    steps = 0
  const gap = Math.max(1, Math.round(0.33 * fps))
  const possibleWindows = Math.max(0, path.length - gap)
  let detected = 0
  path.forEach((p, i) => {
    // This function receives one uninterrupted portion. The rolling count
    // includes both endpoints of the displacement window.
    detected += Number(p[2] === 1)
    if (i > gap) detected -= Number(path[i - gap - 1][2] === 1)
    if (Math.abs(p[0]) <= 3) front++
    if (!path[i - 1]) return
    const travel = Math.hypot(p[0] - path[i - 1][0], p[1] - path[i - 1][1])
    if (belowSpeedLimit(travel * fps)) {
      distance += travel
      if (p[2] === 1 && path[i - 1][2] === 1) directDistance = (directDistance ?? 0) + travel
      else assistedDistance += travel
      steps++
    } else lastRejected = i
    // A window cannot bridge a step already discarded from the distance.
    if (i < gap || lastRejected > i - gap || p[2] !== 1 || path[i - gap][2] !== 1) return
    const speed = (Math.hypot(p[0] - path[i - gap][0], p[1] - path[i - gap][1]) * fps) / gap
    if (!belowSpeedLimit(speed)) return
    if (3 * detected < 2 * (gap + 1)) {
      if (!fastestGap || speed > fastestGap.speed) fastestGap = { speed, start: start + i - gap }
      return
    }
    reliableWindows++
    if (peak === null || speed > peak) {
      peak = speed
      peakStart = start + i - gap
      peakEnd = start + i
      peakDetections = detected
    }
  })
  return {
    distance: steps ? distance : null,
    directDistance,
    assistedDistance: steps ? assistedDistance : null,
    assistedPct: distance > 0 ? (100 * assistedDistance) / distance : null,
    rejectedSteps: path.length - 1 - steps,
    possibleWindows,
    reliableWindows,
    peak,
    peakStart,
    peakEnd,
    peakDetections,
    peakGapStart: peak !== null && fastestGap?.speed > peak ? fastestGap.start : null,
    coverage: coverage(path),
    front: (100 * front) / path.length,
    mean: steps ? (distance * fps) / steps : null,
  }
}
export function trackStats(path, fps, imageOnly = false, breaks) {
  const runs = segments(path, breaks)
  return {
    coverage: coverage(path),
    parts: runs.map(([start, end], index) => {
      const points = path.slice(start, end)
      if (imageOnly) return { index, start, end, points, duration: points.length / fps }
      return { index, start, end, points, ...stats(points, fps, start) }
    }),
  }
}
export function partAt(track, frame) {
  // Keep the last portion visible during a gap. The position itself stays absent.
  return track.parts.findLast((s) => s.start <= frame) || track.parts[0]
}
