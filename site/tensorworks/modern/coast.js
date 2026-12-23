import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

// Bake stationary parts into a single vertex-colored mesh per assembly.
function assembly(parent) {
  const parts = [];
  function add(g, color, x, y, z, angle = 0) {
    if (g.index) g = g.toNonIndexed();
    g.deleteAttribute("uv");
    g.rotateZ(angle);
    g.translate(x, y, z);
    const attr = new T.Float32BufferAttribute(
      new Float32Array(g.attributes.position.count * 3),
      3,
    );
    const c = new T.Color(color);
    for (let i = 0; i < attr.count; i++) attr.setXYZ(i, c.r, c.g, c.b);
    g.setAttribute("color", attr);
    parts.push(g);
  }
  function box(color, x, y, z, w, h, d, r = 0, angle = 0) {
    add(
      r ? new RoundedBoxGeometry(w, h, d, 1, r) : new T.BoxGeometry(w, h, d),
      color,
      x,
      y,
      z,
      angle,
    );
  }
  function cyl(color, x, y, z, top, base, h, n = 16) {
    add(new T.CylinderGeometry(top, base, h, n), color, x, y, z);
  }
  function finish() {
    const mesh = new T.Mesh(
      mergeGeometries(parts),
      new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.76 }),
    );
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
  }
  return { box, cyl, add, finish };
}
const white = 0xe9f5ff,
  navy = 0x203548,
  slate = 0x455b70,
  amber = 0xff942a,
  mint = 0x52ffdf;
function platform(parent, w, d) {
  const { box, cyl, finish } = assembly(parent);
  box(navy, 0, -0.51, 0, w + 0.62, 0.7, d + 0.62, 0.17);
  box(amber, 0, -0.5, 0, w + 0.65, 0.075, d + 0.65, 0.03);
  box(slate, 0, -0.17, 0, w + 0.72, 0.23, d + 0.72, 0.09);
  box(0x213848, 0, -0.09, 0, w + 0.04, 0.15, d + 0.04);
  for (let i = 0; i < w; i++)
    for (let j = 0; j < d; j++) {
      const x = i - (w - 1) / 2,
        z = j - (d - 1) / 2;
      box(
        (i + j) % 2 ? 0x96b2c3 : 0xa4bdca,
        x,
        -0.05,
        z,
        0.979,
        0.1,
        0.979,
        0.034,
      );
      for (const a of [-0.39, 0.39])
        for (const b of [-0.39, 0.39])
          cyl(0x556e82, x + a, 0.001, z + b, 0.014, 0.014, 0.006, 6);
    }
  for (const s of [-1, 1]) {
    for (const flip of [true, false]) {
      const n = flip ? w : d,
        edge = s * ((flip ? d : w) / 2 + 0.18);
      function rail(color, x, y, l, h, b) {
        box(
          color,
          flip ? x : edge,
          y,
          flip ? edge : x,
          flip ? l : b,
          h,
          flip ? b : l,
          0.018,
        );
      }
      for (let i = 0; i < n; i++) {
        const u = i - (n - 1) / 2;
        rail(0x71869a, u, -0.044, 0.97, 0.049, 0.25);
        rail(navy, u, -0.012, 0.73, 0.025, 0.08);
        rail(
          i === 0 || i === n - 1 ? amber : mint,
          u,
          0.004,
          0.49,
          0.014,
          0.034,
        );
      }
      for (let i = 0; i < n + 1; i++) {
        const u = i - n / 2;
        rail(navy, u, -0.42, 0.15, 0.65, 0.4);
        rail(amber, u, -0.19, 0.16, 0.1, 0.42);
      }
    }
    for (const t of [-1, 1]) {
      const x = s * (w / 2 + 0.12),
        z = t * (d / 2 + 0.12);
      cyl(navy, x, -0.44, z, 0.245, 0.27, 0.98);
      cyl(white, x, 0.012, z, 0.22, 0.24, 0.15);
      cyl(amber, x, 0.16, z, 0.09, 0.12, 0.22);
      cyl(white, x, 0.29, z, 0.078, 0.078, 0.06);
    }
  }
  // Cooling banks and glazed operations deck on the far wall.
  const z = -d / 2 - 0.69;
  box(navy, 0, -0.46, z, w - 0.2, 0.66, 1, 0.14);
  box(white, 0, 0.03, z, w - 0.34, 0.49, 0.91, 0.09);
  box(0x0b435b, 0, 0.44, z, w - 0.46, 0.4, 0.83, 0.09);
  box(white, 0, 0.69, z, w - 0.31, 0.12, 0.95, 0.05);
  for (let i = 0; i < w - 1; i++) {
    const x = i - (w - 2) / 2;
    box(navy, x, 0.77, z, 0.87, 0.1, 0.76, 0.035);
    for (let j = -2; j <= 2; j++)
      box(0x397390, x + j * 0.16, 0.828, z, 0.145, 0.035, 0.68);
    box(navy, x, 0.43, z + 0.406, 0.049, 0.4, 0.04);
    box(mint, x + 0.23, 0.32, z + 0.416, 0.3, 0.018, 0.016);
  }
  for (const x of [-w / 2 + 0.52, -w / 2 + 0.8]) {
    cyl(navy, x, 1.08, z, 0.016, 0.037, 0.78);
    cyl(amber, x, 1.49, z, 0.034, 0.034, 0.064);
  }
  finish();
}
function water(parent) {
  const mat = new T.ShaderMaterial({
    uniforms: { clock: { value: 0 }, tint: { value: new T.Vector3(1, 1, 1) } },
    vertexShader: `
 varying vec2 p;
 void main(){p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}
 `,
    fragmentShader: `
 varying vec2 p;
 uniform float clock; uniform vec3 tint;
 float wave(vec2 v){
 return sin(v.x+sin(v.y))+sin(v.y*1.6+cos(v.x*.75))*.65+cos(v.x*2.1+v.y)*.32;
 }
 void main(){
 vec2 q=vec2(p.x+p.y,p.x-p.y);
 float t=clock*.55;
 float swell=wave(q*.58+vec2(t*.1,0.));
 float rip=wave(q*vec2(3.,12.)+vec2(t,-t)+swell);
 float fine=wave(q*vec2(11.,37.)+rip*.65+t);
 vec3 c=mix(vec3(.015,.19,.32),vec3(.04,.71,.73),clamp(.49+.105*swell+.035*rip+.015*fine-.043*q.y,0.,1.));
 float sun=1.-smoothstep(0.,6.,abs(q.x+3.+sin(q.y)));
 c+=vec3(.62,.9,1.)*(.05+sun*.27)*smoothstep(.9,1.9,rip+fine*.52);
 c+=vec3(.82,1.,1.)*smoothstep(2.2,2.62,rip+fine*.6)*(.12+.55*sun);
 gl_FragColor=vec4(c*tint,1.);
 }
 `,
  });
  const sea = new T.Mesh(new T.PlaneGeometry(180, 180), mat);
  sea.rotation.x = -Math.PI / 2;
  sea.position.y = -0.75;
  parent.add(sea);
  const shade = new T.Mesh(
    new T.PlaneGeometry(180, 180),
    new T.ShadowMaterial({ opacity: 0.38, color: 0x002541 }),
  );
  shade.receiveShadow = true;
  shade.rotation.x = -Math.PI / 2;
  shade.position.y = -0.744;
  parent.add(shade);
  return (t, load) => {
    mat.uniforms.clock.value = t;
    const tint = mat.uniforms.tint.value;
    if (load?.data) tint.set(0.74, 0.35, 0.69);
    else if (load?.agent) tint.set(0.76, 0.58, 0.74);
    else if (load?.bot) tint.set(2, 1, 1.28);
    else tint.set(1, 1, 1);
  };
}
export function coast(w, d) {
  const group = new T.Group(),
    ocean = water(group),
    fans = [];
  group.position.set((w - 1) / 2, 0, (d - 1) / 2);
  platform(group, w, d);
  const { box, cyl, add, finish } = assembly(group);
  let seed = 81;
  function random() {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  }
  function rock(x, z, r) {
    const h = r * (0.48 + random() * 0.55);
    cyl(0x37a6a9, x, -0.751, z, r * 1.07, r * 1.07, 0.018, 13);
    add(
      new T.DodecahedronGeometry(1).scale(r, h, r * 0.95).rotateY(random() * 5),
      random() > 0.45 ? 0x53657a : 0x34495a,
      x,
      -0.79,
      z,
    );
    if (r < 0.53) return;
    add(
      new T.DodecahedronGeometry(1).scale(r * 0.88, h * 0.53, r * 0.82),
      0x73a84d,
      x,
      -0.79 + h * 0.53,
      z,
    );
    for (let i = 0; i < 4; i++) {
      const a = x + (random() - 0.5) * r,
        b = z + (random() - 0.5) * r,
        s = 0.45 + random() * 0.82,
        y = h - 0.93;
      cyl(0x614635, a, y + 0.14, b, 0.038, 0.058, 0.5, 6);
      for (let k = 0; k < 3; k++)
        cyl(
          [0x07594f, 0x128465, 0x36ad73][k],
          a,
          y + (0.4 + 0.22 * k) * s,
          b,
          0,
          (0.3 - k * 0.05) * s,
          0.62 * s,
          9,
        );
    }
  }
  for (const [a, b] of [
    [-w / 2 - 4, 1],
    [1, -d / 2 - 5],
    [w / 2 + 6, -1],
    [-2, d / 2 + 7],
    [-6, -6],
    [w / 2 + 6, d / 2 + 6],
  ]) {
    rock(a, b, 1.45);
    for (let k = 0; k < 10; k++) {
      const f = k * 2.4,
        r = 1 + random() * 1.45;
      rock(a + Math.cos(f) * r, b + Math.sin(f) * r, 0.16 + random() * 0.73);
    }
  }
  function turbine(x, z, s) {
    const y = 2.22 * s - 0.4;
    cyl(navy, x, -0.5, z, 0.24, 0.32, 0.68);
    cyl(amber, x, -0.18, z, 0.205, 0.22, 0.24);
    cyl(white, x, y / 2, z, 0.049, 0.112, y + 0.18);
    box(white, x, y, z, 0.23, 0.23, 0.51, 0.08);
    const pivot = new T.Group();
    pivot.position.set(x, y, z + 0.3);
    pivot.rotation.y = 0.62;
    group.add(pivot);
    const rotor = new T.Group();
    pivot.add(rotor);
    fans.push(rotor);
    const blade = assembly(rotor);
    for (let i = 0; i < 3; i++) {
      const a = (i * Math.PI * 2) / 3;
      for (const [h, len, width, color] of [
        [0.61, 1.2, 0.087, white],
        [1.25, 0.11, 0.07, amber],
      ]) {
        blade.box(
          color,
          -Math.sin(a) * h * s,
          Math.cos(a) * h * s,
          0,
          width,
          len * s,
          0.047,
          0.018,
          a,
        );
      }
    }
    blade.add(new T.SphereGeometry(0.121, 12, 8), white, 0, 0, 0.035);
    blade.finish();
    rotor.children[0].castShadow = false;
  }
  turbine(-w / 2 - 1.89, 2.25, 1.05);
  turbine(-w / 2 - 2.35, 4.1, 0.76);
  turbine(2.95, -d / 2 - 2.44, 0.92);
  finish();
  const boat = new T.Group(),
    craft = assembly(boat);
  group.add(boat);
  craft.box(navy, 0, 0, 0, 1.42, 0.29, 0.6, 0.13);
  craft.box(amber, 0, 0.12, 0, 1.39, 0.13, 0.61, 0.06);
  craft.box(white, 0.1, 0.23, 0, 0.81, 0.16, 0.51, 0.055);
  craft.box(0x134462, 0.16, 0.38, 0, 0.6, 0.19, 0.46, 0.065);
  craft.box(white, 0.16, 0.5, 0, 0.71, 0.06, 0.53, 0.029);
  craft.cyl(navy, 0.07, 0.64, 0, 0.018, 0.018, 0.3);
  for (const s of [-1, 1])
    for (let n = 0; n < 13; n++)
      craft.box(
        0x91efef,
        -0.66 - n * 0.135,
        0,
        s * (0.25 + n * 0.04),
        0.24,
        0.035,
        0.055 + random() * 0.08,
      );
  craft.finish();
  boat.children[0].castShadow = false;
  return {
    group,
    animate(t, load) {
      ocean(t, load);
      fans.forEach((r, i) => (r.rotation.z = t * (0.63 + i * 0.13) + i));
      boat.position.set(
        ((t * 0.48 + 12) % 32) - 10,
        -0.69 + 0.025 * Math.sin(t * 3),
        d / 2 + 1.59,
      );
      boat.rotation.z = 0.034 * Math.sin(t * 2);
    },
  };
}
