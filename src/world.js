import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { trackLabel } from './review.js'
import { bones } from './pose.js'

const V = (x, y, z) => new T.Vector3(x, y, z),
  PI = Math.PI
const colors = [0x298bfa, 0xfb594e]
function material(color, opts = {}) {
  return new T.MeshStandardMaterial({ color, roughness: 0.78, ...opts })
}
const flat = (color, opts = {}) => new T.MeshBasicMaterial({ color, ...opts })
function mesh(parent, geo, mat, x = 0, y = 0, z = 0) {
  const m = new T.Mesh(geo, mat)
  m.position.set(x, y, z)
  parent.add(m)
  return m
}
const box = (g, w, h, d, m, ...p) => mesh(g, new T.BoxGeometry(w, h, d), m, ...p)
const sphere = (g, r, m, ...p) => mesh(g, new T.SphereGeometry(r, 16, 12), m, ...p)
function line(g, points, color, opacity = 1) {
  const m = new T.Line(
    new T.BufferGeometry().setFromPoints(points),
    new T.LineBasicMaterial({ color, opacity, transparent: opacity < 1 }),
  )
  g.add(m)
  return m
}
function cylinder(g, r, mat, a, b, r2 = r) {
  const dir = b.clone().sub(a)
  const obj = mesh(
    g,
    new T.CylinderGeometry(r2, r, dir.length(), 12),
    mat,
    ...a.clone().lerp(b, 0.5).toArray(),
  )
  obj.quaternion.setFromUnitVectors(V(0, 1, 0), dir.normalize())
  return obj
}
function paint(w, h, draw) {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  draw(c.getContext('2d'))
  const tex = new T.CanvasTexture(c)
  tex.colorSpace = T.SRGBColorSpace
  tex.anisotropy = 4
  return tex
}
function floor(g, w, h, mat, y = 0) {
  const ob = mesh(g, new T.PlaneGeometry(w, h), mat, 0, y, 0)
  ob.rotation.x = -PI / 2
  return ob
}
function court(scene) {
  const ground = paint(2048, 1024, (ctx) => {
    let seed = 41
    const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
    ctx.fillStyle = '#dd9766'
    ctx.fillRect(0, 0, 2048, 1024)
    for (let y = 0; y < 1024; y += 19) {
      for (let x = -rand() * 240; x < 2048; x += 240) {
        ctx.fillStyle =
          rand() < 0.48 ? 'rgba(152,74,20,' + rand() * 0.13 + ')' : 'rgba(255,255,255,' + rand() * 0.15 + ')'
        ctx.fillRect(x, y, 239, 18)
        for (let l = 0; l < 15; l++) {
          ctx.fillStyle = rand() < 0.5 ? '#ffffff0d' : '#812f0909'
          ctx.fillRect(x + rand() * 130, y + rand() * 18, 40 + rand() * 70, 1)
        }
      }
    }
    ctx.fillStyle = '#df794f38'
    ctx.fillRect(2048 / 3, 0, 2048 / 3, 1024)
    ctx.strokeStyle = '#fffaf2'
    ctx.lineWidth = 7
    ctx.strokeRect(3, 3, 2042, 1018)
    for (const x of [2048 / 3, 1024, 4096 / 3]) {
      ctx.beginPath()
      ctx.moveTo(x, 0)
      ctx.lineTo(x, 1024)
      ctx.stroke()
    }
  })
  const apron = material(0x246e75)
  const tile = box(scene, 22, 0.2, 12.6, apron, 0, -0.116, 0)
  tile.receiveShadow = true
  box(scene, 22.03, 0.095, 12.63, material(0x173b47), 0, -0.23, 0)
  floor(scene, 18, 9, material(0xffffff, { map: ground })).receiveShadow = true
  const white = material(0xfafafa)
  for (const s of [-1, 1]) {
    for (const side of [-1, 1]) {
      for (let j = 0; j < 5; j++) box(scene, 0.05, 0.01, 0.15, white, s * 3, -0.007, side * (4.75 + j * 0.31))
      box(scene, 0.18, 0.01, 0.06, white, s * 9.3, -0.007, side * 4.5)
    }
  }
  const lines = new T.GridHelper(100, 50, 0x8997a4, 0x8393a4)
  lines.position.y = -0.31
  lines.material.transparent = true
  lines.material.opacity = 0.085
  scene.add(lines)
  const net = new T.Group()
  scene.add(net)
  const netmap = paint(1900, 200, (c) => {
    c.lineWidth = 2.2
    c.strokeStyle = '#0a1018b3'
    c.beginPath()
    for (let i = 0; i < 1900; i += 20) {
      c.moveTo(i, 0)
      c.lineTo(i, 200)
    }
    for (let i = 0; i < 200; i += 20) {
      c.moveTo(0, i)
      c.lineTo(1900, i)
    }
    c.stroke()
  })
  const n = mesh(
    net,
    new T.PlaneGeometry(9.5, 1),
    flat(0xffffff, { map: netmap, transparent: true, side: T.DoubleSide, depthWrite: false }),
    0,
    1.93,
    0,
  )
  n.rotation.y = PI / 2
  for (const y of [2.403, 1.45]) box(net, 0.035, y > 2 ? 0.065 : 0.04, 10.3, white, 0, y, 0)
  for (const s of [-1, 1]) {
    const z = 5.13 * s
    cylinder(net, 0.068, white, V(0, 0, z), V(0, 2.52, z))
    cylinder(net, 0.137, material(0x1d385d), V(0, 0, z), V(0, 2.08, z))
    for (let j = 0; j < 9; j++)
      cylinder(
        net,
        0.019,
        j % 2 ? white : flat(0xf1473f),
        V(0, 2.43 + j * 0.09, 4.5 * s),
        V(0, 2.52 + j * 0.09, 4.5 * s),
      )
  }
  return net
}
const shadowMap = paint(128, 128, (c) => {
  const glow = c.createRadialGradient(64, 64, 5, 64, 64, 64)
  glow.addColorStop(0, '#2c130a80')
  glow.addColorStop(1, '#29130a00')
  c.fillStyle = glow
  c.fillRect(0, 0, 128, 128)
})
function shadow(g, r) {
  return floor(g, r, r, flat(0xffffff, { map: shadowMap, transparent: true, depthWrite: false }), 0.014)
}
function skeleton(parent, color) {
  const g = new T.Group()
  parent.add(g)
  const kit = flat(color)
  const limbs = bones.map(() => mesh(g, new T.CylinderGeometry(0.047, 0.047, 1, 8), kit))
  const joint = flat(0xffffff)
  const markers = Array.from({ length: 12 }, () => sphere(g, 0.061, joint))
  const up = V(0, 1, 0)
  return (points, origin, selected) => {
    g.visible = !!points
    if (!points) return
    kit.color.set(selected ? 0xc1fb65 : color)
    points.forEach((p, j) => {
      markers[j].visible = !!p
      if (p) markers[j].position.set(p[0] - origin[0], p[2], p[1] - origin[1])
    })
    bones.forEach(([a, b], j) => {
      const segment = limbs[j]
      segment.visible = !!points[a] && !!points[b]
      if (!segment.visible) return
      const start = markers[a].position,
        end = markers[b].position
      segment.position.lerpVectors(start, end, 0.5)
      segment.scale.y = start.distanceTo(end)
      segment.quaternion.setFromUnitVectors(up, V().subVectors(end, start).normalize())
    })
  }
}
function figure(scene, i) {
  const g = new T.Group(),
    model = new T.Group()
  scene.add(g)
  g.add(model)
  const kit = material(colors[+(i >= 6)]),
    shorts = material(i < 6 ? 0x162d58 : 0x492532)
  const skin = material([0xc78a65, 0xe6b28b, 0x99573e, 0xd39872, 0x94583c, 0xdda17c][i % 6])
  const white = material(0xfaf8f4),
    dark = material(0x241d24)
  shadow(g, 1.38)
  const ring = mesh(
    g,
    new T.RingGeometry(0.44, 0.49, 48),
    flat(0xc1fb65, { side: T.DoubleSide }),
    0,
    0.035,
    0,
  )
  ring.rotation.x = -PI / 2
  const torso = cylinder(model, 0.175, kit, V(-0.06, 0.92, 0), V(0.06, 1.45, 0), 0.239)
  torso.scale.x = 0.64
  cylinder(model, 0.178, shorts, V(-0.075, 0.81, 0), V(-0.06, 1, 0), 0.18).scale.x = 0.8
  cylinder(model, 0.079, skin, V(0.05, 1.42, 0), V(0.105, 1.57, 0))
  sphere(model, 0.142, skin, 0.13, 1.66, 0).scale.y = 1.13
  sphere(model, 0.145, dark, 0.102, 1.74, 0).scale.y = 0.76
  for (const s of [-1, 1]) {
    const hip = V(-0.06, 0.93, 0.092 * s),
      knee = V(0.115, 0.51, 0.19 * s),
      ankle = V(-0.04, 0.12, 0.27 * s)
    cylinder(model, 0.108, skin, hip, knee, 0.078)
    cylinder(model, 0.121, shorts, hip, hip.clone().lerp(knee, 0.55), 0.108)
    sphere(model, 0.087, shorts, ...knee.toArray())
    cylinder(model, 0.077, skin, knee, ankle, 0.048)
    cylinder(model, 0.055, white, ankle, ankle.clone().lerp(knee, 0.36), 0.07)
    sphere(model, 0.102, white, 0.014, 0.078, 0.27 * s).scale.set(1.48, 0.72, 0.82)
    const shoulder = V(0.052, 1.39, 0.214 * s),
      elbow = V(0.125, 1.13, 0.348 * s),
      hand = V(0.406, 1.05, 0.252 * s)
    cylinder(model, 0.076, skin, shoulder, elbow, 0.057)
    sphere(model, 0.088, kit, ...shoulder.toArray())
    cylinder(model, 0.087, kit, shoulder, shoulder.clone().lerp(elbow, 0.51), 0.078)
    cylinder(model, 0.062, skin, elbow, hand, 0.044)
    sphere(model, 0.058, skin, ...hand.toArray())
  }
  const disc = mesh(g, new T.CircleGeometry(0.33, 32), flat(colors[+(i >= 6)]), 0, 0.05, 0)
  disc.rotation.x = -PI / 2
  const label = document.createElement('button')
  document.querySelector('#labels').appendChild(label)
  return { g, model, disc, ring, label, showPose: skeleton(g, colors[+(i >= 6)]) }
}
function plotLine(scene, coords, clr, y, r) {
  if (coords.length < 2) return
  const pts = coords.map((p) => V(p[0], y ?? p[2], p[1]))
  mesh(
    scene,
    new T.TubeGeometry(new T.CatmullRomCurve3(pts), Math.min(256, pts.length * 2), r, 6, false),
    flat(clr, { transparent: true, opacity: 0.85 }),
  )
}
function segments(path, cb) {
  let group = []
  for (const p of [...path, null]) {
    if (p) group.push(p)
    else {
      if (group.length > 1) cb(group)
      group = []
    }
  }
}

export function makeWorld(onSelect) {
  const host = document.querySelector('#world'),
    scene = new T.Scene()
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  host.appendChild(renderer.domElement)
  const camera = new T.PerspectiveCamera(33, 1, 0.1, 220),
    controls = new OrbitControls(camera, renderer.domElement)
  const net = court(scene)
  scene.add(new T.HemisphereLight(0xfffaf4, 0xe5eaff, 1.75))
  const sun = new T.DirectionalLight(0xfffcf4, 2.1)
  sun.position.set(-5, 12, 8)
  scene.add(sun)
  const players = Array.from({ length: 12 }, (_, i) => figure(scene, i))
  const trails = new T.Group()
  scene.add(trails)
  const ball = sphere(scene, 0.157, flat(0xffe346)),
    halo = sphere(scene, 0.26, flat(0xffed75, { transparent: true, opacity: 0.24, depthWrite: false }))
  const drop = shadow(scene, 1)
  const marker = line(scene, [V(0, 0, 0), V(0, 1, 0)], 0xffed80, 0.8)
  const badge = mesh(scene, new T.RingGeometry(0.14, 0.2, 28), flat(0xffed5d), 0, 0.03, 0)
  badge.rotation.x = -PI / 2
  let pending = false
  let view = 'persp',
    data,
    k,
    selected,
    selectedPart,
    options,
    W,
    H
  controls.minPolarAngle = 0.03
  controls.maxPolarAngle = PI * 0.492
  controls.minDistance = 5
  controls.maxDistance = 80
  controls.addEventListener('change', requestFrame)
  function reset(v) {
    view = v
    const planar = v === 'top'
    controls.enabled = !planar
    net.visible = !planar
    const direction = {
      persp: [-5, 16, 23],
      a: [-26, 12, 0],
      b: [26, 12, 0],
      side: [0, 8, 26],
      top: [0, 28, 0.001],
    }[v]
    const vector = V(...direction).normalize(),
      target = V(0, planar ? 0 : 0.75, 0)
    controls.target.copy(target)
    camera.position.copy(vector.clone().multiplyScalar(30).add(target))
    camera.lookAt(target)
    let dist = 10
    const inv = camera.quaternion.clone().invert()
    const factor = Math.tan((camera.fov * PI) / 360)
    for (const x of [-11, 11])
      for (const z of [-6.3, 6.3])
        for (const y of [0, 1.95]) {
          const p = V(x, y, z).sub(target).applyQuaternion(inv)
          dist = Math.max(
            dist,
            p.z + (Math.abs(p.x) / factor / camera.aspect) * 1.07,
            p.z + (Math.abs(p.y) / factor) * (planar ? 1.27 : 1.12),
          )
        }
    camera.position.copy(vector.multiplyScalar(dist).add(target))
    camera.lookAt(target)
    controls.update()
    requestFrame()
  }
  function size() {
    W = host.clientWidth
    H = host.clientHeight
    if (!W || !H) return
    renderer.setSize(W, H)
    camera.aspect = W / H
    camera.updateProjectionMatrix()
    reset(view)
  }
  new ResizeObserver(size).observe(host)
  size()
  function paths() {
    for (const child of trails.children) {
      child.geometry.dispose()
      child.material.dispose()
    }
    trails.clear()
    if (!data) return
    data.players.forEach((pl, i) => {
      if ((pl.id === selected && options.line) || options.all)
        segments(pl.id === selected && selectedPart ? selectedPart.points : pl.path, (s) =>
          plotLine(trails, s, pl.id === selected ? 0xc1fb65 : colors[+(i >= 6)], 0.045, 0.04),
        )
    })
    if (options.ball) segments(data.ball, (s) => plotLine(trails, s, 0xffdc46, null, 0.034))
  }
  function update(d, index, id, opts, part) {
    const changed = d !== data || id !== selected || opts !== options || part !== selectedPart
    selectedPart = part
    data = d
    k = index
    selected = id
    options = opts
    if (changed) paths()
    requestFrame()
  }
  function requestFrame() {
    if (pending) return
    pending = true
    requestAnimationFrame(draw)
  }
  function draw() {
    pending = false
    if (!data || !W) return
    const used = [],
      top = view === 'top'
    const order = data.players
      .map((_, i) => i)
      .sort((a, b) => +(data.players[b].id === selected) - +(data.players[a].id === selected))
    for (const i of order) {
      const pl = data.players[i],
        p = pl.path[k],
        { g, model, disc, ring, label } = players[i]
      g.visible = !!p
      label.hidden = !p || !options.tags
      if (!p) continue
      const active = pl.id === selected
      const skeletonMode = !top && options.poses && data.poses?.space[pl.id]
      const points = skeletonMode && skeletonMode[k]
      players[i].showPose(points, p, active)
      model.visible = !top && !skeletonMode
      disc.visible = top || (!!skeletonMode && !points)
      ring.visible = active
      g.position.set(p[0], 0, p[1])
      model.rotation.y = (i >= 6 ? PI : 0) + Math.atan2((i >= 6 ? -1 : 1) * p[1], 3 + Math.abs(p[0]))
      if (!label.hidden) {
        const vp = V(p[0], top ? 0.08 : 2.02, p[1]).project(camera)
        const x = (vp.x + 1) * W * 0.5
        let y = (1 - vp.y) * H * 0.5 + (top ? -11 : 0)
        if (vp.z > 1 || vp.z < 0) {
          label.hidden = true
          continue
        }
        const text = trackLabel(data.review, pl, k)
        const halfWidth = text === pl.id ? 13 : 25
        while (used.some(([a, b, w]) => Math.abs(a - x) < halfWidth + w && Math.abs(b - y) < 18)) y -= 18
        used.push([x, y, halfWidth])
        label.style.left = x + 'px'
        label.style.top = y + 'px'
        label.textContent = text
        label.className = 'tag ' + (i >= 6 ? 'red ' : '') + (active ? 'selected' : '')
        label.onclick = () => onSelect(pl.id)
      }
    }
    const p = data.ball[k]
    for (const el of [drop, ball, marker, badge, halo]) el.visible = !!p && options.ball
    if (p) {
      ball.position.set(p[0], p[2], p[1])
      halo.position.copy(ball.position)
      marker.position.set(p[0], 0.03, p[1])
      marker.scale.y = p[2]
      badge.position.copy(marker.position)
      drop.position.set(p[0], 0.015, p[1])
    }
    renderer.render(scene, camera)
  }
  return { reset, update }
}
