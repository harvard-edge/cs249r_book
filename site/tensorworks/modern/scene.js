import * as T from "three";
import { machine } from "./machines.js";
import { coast } from "./coast.js";

function lighting(scene, shadows) {
  scene.add(new T.HemisphereLight(0xe6f5ff, 0x92afde, 1.58));
  const sun = new T.DirectionalLight(0xffebcc, 2.35);
  sun.position.set(7, 11, -3);
  sun.castShadow = shadows;
  Object.assign(sun.shadow.camera, {
    left: -11,
    right: 11,
    bottom: -11,
    top: 11,
    near: 0.1,
    far: 40,
  });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.normalBias = 0.015;
  sun.shadow.bias = -0.00025;
  scene.add(sun);
  const rim = new T.DirectionalLight(0xa5faff, 1.06);
  rim.position.set(-3, 3, -6);
  scene.add(rim);
  return sun;
}
function camera() {
  const cam = new T.OrthographicCamera(-0.82, 0.82, 0.82, -0.82, 0.1, 150);
  cam.position.set(24, 24 * Math.sqrt(2 / 3), 24);
  cam.lookAt(0, 0, 0);
  return cam;
}
function icons(renderer) {
  const cache = new Map(),
    studio = new T.Scene(),
    cam = camera();
  lighting(studio, false);
  cam.position.y += 0.43;
  renderer.setSize(150, 150, false);
  return (canvas, k) => {
    if (!cache.has(k)) {
      const model = machine(k);
      studio.add(model);
      renderer.render(studio, cam);
      studio.remove(model);
      const copy = document.createElement("canvas");
      copy.width = copy.height = 150;
      copy.getContext("2d").drawImage(renderer.domElement, 0, 0);
      cache.set(k, copy);
    }
    canvas
      .getContext("2d")
      .drawImage(cache.get(k), 0, 0, canvas.width, canvas.height);
  };
}
export function create(overlay) {
  const canvas = document.createElement("canvas");
  canvas.style.cssText =
    "position:fixed;inset:0;width:100%;height:100%;pointer-events:none";
  overlay.before(canvas);
  const context = canvas.getContext("webgl2", { alpha: true, antialias: true });
  if (!context) {
    const warning = document.createElement("dialog");
    warning.textContent =
      "Copper Valley 3D requires WebGL 2. Enable graphics acceleration in your browser and reload.";
    document.body.append(warning);
    warning.showModal();
    warning.oncancel = (e) => e.preventDefault();
    return { icon() {}, render() {}, hit() {} };
  }
  const renderer = new T.WebGLRenderer({
    canvas,
    context,
    alpha: true,
    antialias: true,
  });
  const icon = icons(renderer);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const cam = camera(),
    scene = new T.Scene(),
    picker = new T.Raycaster(),
    kit = new T.Group();
  const sun = lighting(scene, true);
  scene.add(kit);
  const worlds = new Map(),
    markers = [],
    packets = [];
  const tile = new T.BoxGeometry(0.96, 0.036, 0.96),
    dot = new T.OctahedronGeometry(0.104);
  const colors = new Map();
  function color(c) {
    if (!colors.has(c)) colors.set(c, new T.MeshBasicMaterial({ color: c }));
    return colors.get(c);
  }
  function marker(pool, n, geo, c, x, y, z) {
    if (!pool[n]) {
      pool[n] = new T.Mesh(geo, color(c));
      scene.add(pool[n]);
    }
    const m = pool[n];
    m.material = color(c);
    m.visible = true;
    m.position.set(x, y, z);
    return m;
  }
  const ghostMaterial = new T.MeshBasicMaterial({
    color: 0x16e6d2,
    transparent: true,
    opacity: 0.49,
    depthWrite: false,
  });
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let site,
    key = "",
    width,
    height,
    ghost;
  function render({
    state,
    load,
    line,
    flat,
    tool,
    chosen,
    moving,
    glow,
    scale,
    ox,
    oy,
    t,
    anchor,
    targetTile,
    fast,
  }) {
    const w = innerWidth,
      h = innerHeight;
    if (w !== width || h !== height) {
      width = w;
      height = h;
      renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
      renderer.setSize(w, h, false);
    }
    const px = 48 * Math.SQRT2 * scale;
    Object.assign(cam, {
      left: -ox / px,
      right: (w - ox) / px,
      top: oy / px,
      bottom: (oy - h) / px,
    });
    cam.updateProjectionMatrix();
    const large = state.level >= 3;
    if (!worlds.has(large))
      worlds.set(large, large ? coast(9, 8) : coast(5, 5));
    if (site !== worlds.get(large)) {
      if (site) scene.remove(site.group);
      site = worlds.get(large);
      scene.add(site.group);
      renderer.shadowMap.needsUpdate = true;
    }
    const time = still.matches ? 0 : t;
    site.animate(time, load);
    sun.color.set(
      load?.data
        ? 0x829aff
        : load?.agent
          ? 0x99bddd
          : load?.bot
            ? 0xb9eaff
            : 0xffebcc,
    );
    sun.intensity = load?.data ? 1.15 : 2.35;
    const layout =
      flat + JSON.stringify(state.built.map((b) => [b.i, b.j, b.k, b.rank]));
    if (key !== layout) {
      kit.clear();
      key = layout;
      renderer.shadowMap.needsUpdate = true;
      for (const b of state.built) {
        const model = machine(b.k, b.rank);
        model.position.set(b.i, 0.025, b.j);
        model.scale.y = flat ? 0.16 : 1;
        kit.add(model);
      }
    }
    markers.forEach((m) => (m.visible = false));
    packets.forEach((m) => (m.visible = false));
    let count = 0;
    function light(i, j, c) {
      marker(markers, count++, tile, c, i, 0.006, j);
    }
    kit.children.forEach((m, i) => {
      const b = state.built[i];
      m.userData.item = b;
      const load =
        b.k === "power"
          ? line.used / line.supply
          : (line.rate * (line.need[b.k] || 1)) / Math.max(line.caps[b.k], 1);
      m.userData.animate(time, Math.min(1, load));
      if (b === chosen || b === moving || b === glow) light(b.i, b.j, 0xffcd62);
    });
    for (const point of fast) light(...point, 0xb599ff);
    if (anchor && (!tool || tool === "gpu")) light(...anchor, 0x40ffc6);
    if (ghost) ghost.visible = false;
    if (targetTile) {
      const k = tool || moving?.k;
      light(...targetTile, k ? 0x68ffed : 0xd0f4ff);
      if (k && !flat) {
        if (ghost?.name !== k) {
          if (ghost) scene.remove(ghost);
          ghost = machine(k);
          ghost.name = k;
          ghost.traverse((m) => {
            if (m.isMesh) {
              m.material = ghostMaterial;
              m.castShadow = false;
            }
          });
          scene.add(ghost);
        }
        ghost.visible = true;
        ghost.position.set(targetTile[0], 0.03, targetTile[1]);
        ghost.scale.setScalar(0.75);
      }
    }
    if (!flat && !tool && !moving && line.rate > 0) {
      const stages = Object.keys(line.need);
      let n = 0;
      stages.slice(1).forEach((stage, i) => {
        const net = stage === "net",
          from = state.built.filter((b) => b.k === (net ? stage : stages[i]));
        if (!from.length) return;
        for (const b of state.built.filter(
          (b) => b.k === (net ? stages[i] : stage),
        )) {
          const dist = (m) => Math.abs(m.i - b.i) + Math.abs(m.j - b.j);
          const a = from.reduce((u, v) => (dist(u) < dist(v) ? u : v));
          const f = (time * 0.8 + i * 0.19) % 1,
            p = net ? 1 - f : f;
          marker(
            packets,
            n++,
            dot,
            net && dist(a) > 2 ? 0xff9911 : 0x36ffeb,
            a.i + (b.i - a.i) * p,
            0.79 + 0.66 * Math.sin(Math.PI * p),
            a.j + (b.j - a.j) * p,
          );
        }
      });
    }
    renderer.render(scene, cam);
  }
  function hit(x, y) {
    picker.setFromCamera(
      { x: (2 * x) / innerWidth - 1, y: 1 - (2 * y) / innerHeight },
      cam,
    );
    let m = picker.intersectObjects(kit.children, true)[0]?.object;
    while (m && !m.userData.item) m = m.parent;
    return m?.userData.item;
  }
  return { render, hit, icon };
}
