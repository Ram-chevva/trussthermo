"""Build the inline 3D viewer (HTML fragment, three.js r128) from viewer.json (scripts/viewer_data.py).

Example: python scripts/viewer_html.py viewer.json viewer_fragment.html
"""
import json
import sys

TEMPLATE = r"""<h2 class="sr-only">Interactive 3D viewer of the best and worst steered truss designs for shear efficiency and cross decoupling, with their strut-model properties.</h2>
<div style="display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin:0 0 12px;">
<select id="tv-obj" aria-label="Objective"><option value="shear_efficiency">Shear efficiency</option><option value="cross_decoupled">Cross decoupling</option></select>
<select id="tv-end" aria-label="Group"><option value="top">Best designs</option><option value="bottom">Worst designs</option></select>
<div id="tv-ranks" style="display:flex; gap:6px;"></div>
<label style="font-size:14px; color:var(--text-secondary); display:flex; align-items:center; gap:6px;"><input type="checkbox" id="tv-tile"> 2 × 2 × 2 cells</label>
</div>
<div id="tv-view" style="width:100%; height:400px; border-radius:12px; background:var(--bg-neutral); position:relative;"></div>
<div style="display:flex; gap:16px; font-size:13px; color:var(--text-secondary); margin:8px 0 12px;">
<span><span style="display:inline-block; width:14px; height:3px; background:#D85A30; vertical-align:middle; margin-right:6px;"></span>x</span>
<span><span style="display:inline-block; width:14px; height:3px; background:#1D9E75; vertical-align:middle; margin-right:6px;"></span>y</span>
<span><span style="display:inline-block; width:14px; height:3px; background:#534AB7; vertical-align:middle; margin-right:6px;"></span>z</span>
<span>Drag to rotate, scroll to zoom</span>
</div>
<div id="tv-cards" style="display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:12px;"></div>
<p id="tv-meta" style="font-size:13px; color:var(--text-secondary); margin:10px 0 0;"></p>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const D = __DATA__;
const NAMES = {shear_efficiency: "Shear efficiency", cross_decoupled: "Cross decoupling"};
const view = document.getElementById("tv-view");
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.setClearColor(0x000000, 0);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
scene.add(new THREE.AmbientLight(0xffffff, 0.65));
const sun = new THREE.DirectionalLight(0xffffff, 0.75); sun.position.set(4, 6, 5); scene.add(sun);
const strutMat = new THREE.MeshStandardMaterial({color: 0x888780, roughness: 0.55, metalness: 0.05});
let group = null;
const state = {obj: "shear_efficiency", end: "top", rank: 1, tile: false};

function cylinder(a, b, r) {
  const va = new THREE.Vector3(a[0], a[2], a[1]), vb = new THREE.Vector3(b[0], b[2], b[1]);
  const len = va.distanceTo(vb);
  const g = new THREE.CylinderGeometry(r, r, len, 10, 1);
  const m = new THREE.Mesh(g, strutMat);
  m.position.copy(va.clone().add(vb).multiplyScalar(0.5));
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize());
  return m;
}
function line(pts, color) {
  const g = new THREE.BufferGeometry().setFromPoints(pts.map(p => new THREE.Vector3(p[0], p[2], p[1])));
  return new THREE.Line(g, new THREE.LineBasicMaterial({color: color}));
}
function build(d) {
  if (group) { scene.remove(group); group.traverse(o => { if (o.geometry) o.geometry.dispose(); }); }
  group = new THREE.Group();
  const n = state.tile ? 2 : 1;
  for (let ix = 0; ix < n; ix++) for (let iy = 0; iy < n; iy++) for (let iz = 0; iz < n; iz++) {
    const s = [2 * ix, 2 * iy, 2 * iz];
    for (let q = 0; q < d.e.length; q += 2) {
      const i = d.e[q], j = d.e[q + 1];
      const a = [0, 1, 2].map(k => d.v[3 * i + k] / 100 + s[k]), b = [0, 1, 2].map(k => d.v[3 * j + k] / 100 + s[k]);
      group.add(cylinder(a, b, d.r));
    }
  }
  const lo = -1, hi = -1 + 2 * n;
  const c = [[lo,lo,lo],[hi,lo,lo],[hi,hi,lo],[lo,hi,lo],[lo,lo,hi],[hi,lo,hi],[hi,hi,hi],[lo,hi,hi]];
  for (const [i, j] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) group.add(line([c[i], c[j]], 0xB4B2A9));
  const o = [hi + 0.3, hi + 0.3, lo + 0.3], L = 0.7;
  [[1, 0, 0, 0xD85A30], [0, 1, 0, 0x1D9E75], [0, 0, 1, 0x534AB7]].forEach(([dx, dy, dz, col]) => {
    const m = cylinder(o, [o[0] + L * dx, o[1] + L * dy, o[2] + L * dz], 0.035);
    m.material = new THREE.MeshBasicMaterial({color: col}); group.add(m);
  });
  const mid = (lo + hi) / 2;
  group.position.set(-mid, -mid, -mid);
  scene.add(group);
  const dist = 6.3 * n;
  camera.position.set(dist * 0.62, dist * 0.48, dist * 0.78);
  controls.target.set(0, 0, 0);
  controls.update();
}
function card(label, value) {
  return '<div style="background:var(--bg-neutral); border-radius:var(--radius); padding:0.75rem 1rem;"><div style="font-size:13px; color:var(--text-secondary);">' + label + '</div><div style="font-size:22px; font-weight:500;">' + value + '</div></div>';
}
function pick() { return D.find(x => x.obj === state.obj && x.end === state.end && x.rank === state.rank); }
function show() {
  const d = pick(); if (!d) return;
  build(d);
  const val = Math.exp(d.reward);
  const fmt = v => v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(3) : v.toPrecision(2);
  const head = state.obj === "shear_efficiency" ? card("G₂₃ ÷ bound", fmt(val)) : card("Decoupling, z vs x", fmt(val) + "×");
  const ax = ["x", "y", "z"].map((a, i) => card("E/κ along " + a, fmt(d.E[i] / d.k[i])));
  document.getElementById("tv-cards").innerHTML = head + ax.join("");
  document.getElementById("tv-meta").textContent = NAMES[d.obj] + ", " + (d.end === "top" ? "best" : "worst") + " #" + d.rank +
    "  ·  found by " + d.method.replace("_", " ") + " (seed " + d.seed + ")  ·  " + d.struts + " struts, " + d.nodes +
    " nodes  ·  E/Eₛ = " + d.E.map(x => x.toFixed(4)).join(", ") + "  ·  κ/kₛ = " + d.k.map(x => x.toFixed(3)).join(", ");
  document.querySelectorAll("#tv-ranks button").forEach(b => { b.style.background = (+b.dataset.r === state.rank) ? "var(--fill-ghost-selected)" : ""; });
}
const nR = Math.max(...D.map(x => x.rank));
const rk = document.getElementById("tv-ranks");
for (let r = 1; r <= nR; r++) {
  const b = document.createElement("button"); b.textContent = r; b.dataset.r = r; b.style.minWidth = "34px";
  b.setAttribute("aria-label", "Design " + r);
  b.onclick = () => { state.rank = r; show(); }; rk.appendChild(b);
}
document.getElementById("tv-obj").onchange = e => { state.obj = e.target.value; state.rank = 1; show(); };
document.getElementById("tv-end").onchange = e => { state.end = e.target.value; state.rank = 1; show(); };
document.getElementById("tv-tile").onchange = e => { state.tile = e.target.checked; show(); };
function resize() { const w = view.clientWidth, h = view.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); }
window.addEventListener("resize", resize); resize(); show();
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
</script>"""


def main(src, dst):
    with open(src) as f:
        data = json.load(f)
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(dst, "w") as f:
        f.write(html)
    print(f"{len(data)} designs -> {dst} ({len(html) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
