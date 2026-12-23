import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const accents = {
  data: 0x00e8fc,
  cpu: 0xff882b,
  gpu: 0x24ffaf,
  power: 0xffdb26,
  net: 0x328fff,
  agent: 0xbd85ff,
  bot: 0xff5196,
};
const shell = 0xf0f5fa,
  trim = 0x91a9bd,
  dark = 0x233548,
  glass = 0x0a1a29;
const Y = new THREE.Vector3(0, 1, 0);

// Pack parts by finish so every stationary assembly takes just two draws.
function assembly(parent, accent) {
  const group = new THREE.Group();
  parent.add(group);
  const surfaces = [[], []];
  function part(geometry, color, x, y, z, rotation) {
    if (rotation?.isQuaternion) geometry.applyQuaternion(rotation);
    else if (rotation) geometry.rotateZ(rotation);
    geometry.translate(x, y, z);
    const rgb = new THREE.Color(color ?? accent);
    const colors = new THREE.BufferAttribute(
      new Float32Array(geometry.attributes.position.count * 3),
      3,
    );
    for (let i = 0; i < colors.count; i++)
      colors.setXYZ(i, rgb.r, rgb.g, rgb.b);
    geometry.setAttribute("color", colors);
    surfaces[color == null ? 1 : 0].push(
      geometry.index ? geometry.toNonIndexed() : geometry,
    );
  }
  function box(color, w, h, d, x, y, z, r = 0, rotation) {
    part(
      r
        ? new RoundedBoxGeometry(w, h, d, 1, r)
        : new THREE.BoxGeometry(w, h, d),
      color,
      x,
      y,
      z,
      rotation,
    );
  }
  function disk(color, r, h, x, y, z, axis = Y) {
    part(
      new THREE.CylinderGeometry(r, r, h, 32),
      color,
      x,
      y,
      z,
      new THREE.Quaternion().setFromUnitVectors(Y, axis),
    );
  }
  function rod(color, r, start, end) {
    const a = new THREE.Vector3(...start),
      b = new THREE.Vector3(...end);
    const center = a.clone().lerp(b, 0.5);
    disk(
      color,
      r,
      a.distanceTo(b),
      center.x,
      center.y,
      center.z,
      b.sub(a).normalize(),
    );
  }
  function finish() {
    surfaces.forEach((pieces, index) => {
      if (!pieces.length) return;
      const material = index
        ? new THREE.MeshBasicMaterial({ vertexColors: true })
        : new THREE.MeshStandardMaterial({
            vertexColors: true,
            metalness: 0.26,
            roughness: 0.37,
          });
      const mesh = new THREE.Mesh(mergeGeometries(pieces), material);
      mesh.castShadow = mesh.receiveShadow = !index;
      group.add(mesh);
    });
    return group;
  }
  return { box, disk, rod, part, finish };
}

function build(kind, rank) {
  const root = new THREE.Group();
  const accent = accents[kind];
  const hardware = assembly(root, accent);
  const { box, disk, rod, finish } = hardware;
  const animations = [];
  const sides = [-1, 1];
  box(dark, 0.8, 0.11, 0.8, 0, 0.055, 0, 0.04);
  box(null, 0.74, 0.034, 0.74, 0, 0.12, 0, 0.015);
  box(trim, 0.78, 0.072, 0.78, 0, 0.16, 0, 0.027);
  for (let i = 0; i < rank; i++)
    box(null, 0.048, 0.033, 0.012, 0.265 - i * 0.076, 0.062, 0.402);

  function fan(x, y, z, r) {
    disk(dark, r, 0.04, x, y, z);
    disk(null, r * 0.91, 0.024, x, y + 0.016, z);
    disk(glass, r * 0.82, 0.024, x, y + 0.021, z);
    const rotor = assembly(root, accent);
    for (let i = 0; i < 9; i++) {
      const a = (i * Math.PI * 2) / 9;
      const blade = new THREE.BoxGeometry(r * 0.57, 0.018, r * 0.22);
      blade.rotateX(0.32).rotateY(a + 0.42);
      rotor.part(
        blade,
        trim,
        r * 0.486 * Math.cos(a),
        0,
        -r * 0.486 * Math.sin(a),
      );
    }
    rotor.disk(dark, r * 0.27, 0.035, 0, 0.005, 0);
    rotor.disk(null, r * 0.14, 0.02, 0, 0.016, 0);
    const wheel = rotor.finish();
    wheel.position.set(x, y + 0.046, z);
    animations.push([wheel, "spin"]);
  }

  if (kind === "data") {
    box(dark, 0.64, 0.79, 0.64, 0, 0.57, 0, 0.05);
    for (const s of sides) {
      box(shell, 0.105, 0.81, 0.71, s * 0.305, 0.585, 0, 0.044);
      box(accent, 0.017, 0.58, 0.096, s * 0.358, 0.59, 0.182, 0.008);
    }
    for (let i = 0; i < 5; i++) {
      const y = 0.29 + i * 0.142;
      box(glass, 0.495, 0.123, 0.11, 0, y, 0.307, 0.018);
      box(trim, 0.29, 0.048, 0.045, -0.058, y, 0.364, 0.011);
      box(null, 0.065, 0.043, 0.018, 0.172, y, 0.365, 0.006);
    }
    box(shell, 0.71, 0.087, 0.71, 0, 0.982, 0, 0.04);
    for (const s of sides) {
      box(dark, 0.157, 0.026, 0.49, s * 0.116, 1.028, 0, 0.012);
      box(null, 0.094, 0.012, 0.378, s * 0.116, 1.043, 0);
    }
  } else if (kind === "cpu") {
    box(dark, 0.62, 0.55, 0.62, 0, 0.435, 0, 0.042);
    for (let i = 0; i < 7; i++)
      box(
        i % 2 ? 0xba653d : accent,
        0.69,
        0.038,
        0.69,
        0,
        0.302 + i * 0.06,
        0,
        0.016,
      );
    for (const s of sides)
      box(shell, 0.112, 0.57, 0.717, s * 0.25, 0.461, 0, 0.033);
    box(glass, 0.316, 0.307, 0.083, 0, 0.456, 0.343, 0.036);
    box(null, 0.188, 0.188, 0.016, 0, 0.456, 0.39, 0.008);
    box(dark, 0.114, 0.114, 0.018, 0, 0.456, 0.397, 0.008);
    box(shell, 0.755, 0.124, 0.755, 0, 0.75, 0, 0.048);
    fan(0, 0.824, 0, 0.327);
  } else if (kind === "gpu") {
    box(dark, 0.695, 0.555, 0.67, 0, 0.453, 0, 0.045);
    for (let i = 0; i < 9; i++)
      box(trim, 0.715, 0.022, 0.594, 0, 0.315 + i * 0.044, 0);
    for (const s of sides) {
      box(shell, 0.125, 0.595, 0.724, s * 0.283, 0.486, 0, 0.032);
      box(accent, 0.081, 0.429, 0.025, s * 0.283, 0.485, 0.366, 0.01);
      box(null, 0.317, 0.046, 0.024, 0, 0.466 + s * 0.114, 0.342, 0.008);
      box(shell, 0.36, 0.124, 0.72, s * 0.19, 0.762, 0, 0.042);
      fan(s * 0.19, 0.841, 0, 0.166);
      for (let i = 0; i < 3; i++)
        for (const end of sides)
          box(
            dark,
            0.194,
            0.009,
            0.019,
            s * 0.19,
            0.825,
            end * (0.221 + i * 0.037),
          );
    }
  } else if (kind === "power") {
    disk(dark, 0.324, 0.697, 0, 0.536, 0);
    disk(accent, 0.327, 0.558, 0, 0.57, 0);
    for (let i = 0; i < 7; i++)
      disk(null, 0.332, 0.042, 0, 0.354 + i * 0.073, 0);
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3;
      const x = Math.sin(a) * 0.346,
        z = Math.cos(a) * 0.346;
      rod(shell, 0.059, [x, 0.24, z], [x, 0.873, z]);
    }
    for (const y of [0.25, 0.87]) disk(shell, 0.388, 0.107, 0, y, 0);
    disk(dark, 0.29, 0.052, 0, 0.945, 0);
    disk(null, 0.238, 0.042, 0, 0.974, 0);
    disk(glass, 0.19, 0.034, 0, 0.994, 0);
    const bolt = new THREE.Shape();
    bolt.moveTo(0.048, 0.164);
    for (const [x, z] of [
      [-0.112, -0.02],
      [-0.014, -0.02],
      [-0.061, -0.166],
      [0.12, 0.034],
      [0.015, 0.034],
    ])
      bolt.lineTo(x, z);
    const badge = new THREE.ShapeGeometry(bolt);
    badge.rotateX(-Math.PI / 2);
    hardware.part(badge, null, 0, 1.013, 0);
  } else if (kind === "net") {
    for (let i = 0; i < 3; i++) {
      const y = 0.285 + i * 0.161;
      box(shell, 0.733, 0.142, 0.654, 0, y, 0, 0.041);
      box(glass, 0.652, 0.088, 0.062, 0, y, 0.311, 0.019);
      for (let j = 0; j < 6; j++)
        box(
          j === i ? trim : null,
          0.073,
          0.045,
          0.015,
          0.102 * j - 0.255,
          y,
          0.347,
        );
      box(accent, 0.013, 0.054, 0.456, 0.369, y, 0);
    }
    disk(dark, 0.181, 0.083, 0, 0.704, 0);
    disk(null, 0.149, 0.038, 0, 0.751, 0);
    for (const s of sides) {
      const base = [s * 0.255, 0.654, -0.195],
        tip = [s * 0.31, 1.064, -0.241];
      rod(dark, 0.034, base, tip);
      disk(null, 0.036, 0.05, tip[0], tip[1], tip[2]);
    }
    for (let i = 0; i < 3; i++) {
      const ring = new THREE.TorusGeometry(0.102 + i * 0.049, 0.014, 8, 36);
      ring.rotateX(Math.PI / 2);
      hardware.part(ring, null, 0, 0.818 + i * 0.074, 0);
    }
  } else if (kind === "agent") {
    disk(dark, 0.353, 0.13, 0, 0.254, 0);
    disk(shell, 0.371, 0.078, 0, 0.338, 0);
    disk(glass, 0.29, 0.047, 0, 0.389, 0);
    disk(null, 0.198, 0.018, 0, 0.421, 0);
    for (const s of sides) {
      rod(shell, 0.056, [s * 0.245, 0.341, 0], [s * 0.349, 0.639, 0]);
      disk(null, 0.053, 0.048, s * 0.349, 0.661, 0);
    }
    const jewel = assembly(root, accent);
    jewel.part(
      new THREE.OctahedronGeometry(0.24).scale(1, 1.36, 1),
      accent,
      0,
      0,
      0,
    );
    const halo = new THREE.TorusGeometry(0.299, 0.013, 8, 48);
    halo.rotateX(1.16);
    jewel.part(halo, null, 0, 0, 0);
    const orb = jewel.finish();
    orb.position.y = 0.775;
    animations.push([orb, "float"]);
  } else if (kind === "bot") {
    disk(dark, 0.307, 0.105, 0, 0.237, 0);
    disk(null, 0.279, 0.045, 0, 0.312, 0);
    disk(shell, 0.247, 0.086, 0, 0.377, 0);
    const arm = [
      [0, 0.445, 0],
      [-0.222, 0.804, -0.092],
      [0.154, 1.018, 0.061],
      [0.238, 0.833, 0.153],
    ];
    for (let i = 0; i < arm.length - 1; i++) {
      rod(i === 2 ? dark : shell, i === 2 ? 0.067 : 0.098, arm[i], arm[i + 1]);
      const [x, y, z] = arm[i];
      const r = i === 2 ? 0.101 : 0.124;
      const axis = new THREE.Vector3(0, 0, 1);
      disk(dark, r, 0.234, x, y, z, axis);
      disk(accent, r * 0.8, 0.247, x, y, z, axis);
      disk(glass, r * 0.48, 0.258, x, y, z, axis);
      disk(null, r * 0.24, 0.262, x, y, z, axis);
    }
    box(accent, 0.237, 0.101, 0.154, 0.238, 0.816, 0.153, 0.031);
    for (const s of sides) {
      const x = 0.238 + s * 0.096;
      box(dark, 0.046, 0.147, 0.112, x, 0.72, 0.153, 0.013);
      box(trim, 0.074, 0.044, 0.112, x - s * 0.014, 0.667, 0.153, 0.011);
    }
  }
  finish();
  root.userData.motion = animations.map(([part, type]) => [
    root.children.indexOf(part),
    type,
  ]);
  return root;
}

// Repeated placements share immutable geometry and materials.
const templates = new Map();
export function machine(kind, rank = 1) {
  const key = kind + "-" + rank;
  if (!templates.has(key)) templates.set(key, build(kind, rank));
  const model = templates.get(key).clone();
  model.userData.animate = (time, utilization = 1) => {
    for (const [i, type] of model.userData.motion) {
      const part = model.children[i];
      if (type === "spin") part.rotation.y = -time * (1 + utilization * 7);
      else {
        part.rotation.y = time * 0.94;
        part.position.y = 0.775 + Math.sin(time * 2) * 0.03;
      }
    }
  };
  return model;
}
