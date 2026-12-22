// ===========================================================================
// lensView.js — popup with a drawing of the loaded lens (side view) and the path of the light through it:
// the refracted path of the sun through all surfaces, or, while a ghost is isolated, the path of that ghost.
// Everything is drawn in the plane that contains the optical axis and the light direction. Uses M (main.js) and the
// lens model of lens.js; no GPU involved.
// ===========================================================================

const LV_MAX_RAYS = 9;         // rays drawn
const LV_SAMPLES = 600;        // launch positions searched for rays that get through
const LV_PHASE_COLORS = ['#2f7fe0', '#e8702a', '#2fa55a'];   // before the first reflection, between the two, after
const LV_FAIL_COLOR = '#8a8d94';
const LV_NORMAL_COLOR = 'rgba(150, 156, 168, 0.75)';   // the normal path drawn under a ghost path

// Trace in the meridional plane. seq: packed steps (optics: bits 0-7 surface, bit 8 reversed, bit 9 reflect).
// p0: launch position on the plane z = 0, (dx, dz): unit direction. A ray that leaves the clear aperture of a surface
// or the open iris is stopped there (ok = false). Returns the polyline [[z, x], ...] and the phase of every segment.
function lensViewTrace(M, seq, ch, p0, dx, dz, irisR) {
  const { LENS, IOR, IRIS_IDX, Z_POS, Z_SENSOR } = M;
  let ox = p0, oz = 0;
  const pts = [[0, p0]], phase = [];
  let ph = 0, ok = true;

  for (const packed of seq) {
    const k = packed & 255;
    const mode = packed >> 8;

    if (k === IRIS_IDX) {
      const t = (Z_POS[k] - oz) / dz;
      ox += t * dx; oz += t * dz;
      pts.push([oz, ox]); phase.push(ph);
      if (Math.abs(ox) > irisR) { ok = false; break; }
      continue;
    }

    if ((dz < 0) !== ((mode & 1) === 1)) { ok = false; break; }   // a ray that was bent past 90 degrees and runs the wrong way never gets to this surface
    const R = LENS[k][0];
    const cz = Z_POS[k] + R;
    const ocz = oz - cz;
    const B = ox * dx + ocz * dz;
    const disc = B * B - (ox * ox + ocz * ocz - R * R);
    if (disc < 0) { ok = false; break; }
    const t = -B - Math.sign(R) * Math.sign(dz) * Math.sqrt(disc);
    ox += t * dx; oz += t * dz;
    pts.push([oz, ox]); phase.push(ph);
    if (Math.abs(ox) > LENS[k][3]) { ok = false; break; }

    let nx = ox, nz = oz - cz;
    const nLen = Math.hypot(nx, nz);
    nx /= nLen; nz /= nLen;
    if (nx * dx + nz * dz > 0) { nx = -nx; nz = -nz; }

    const nBefore = k ? IOR[ch][k - 1] : 1;
    const nAfter = IOR[ch][k];
    const n1 = (mode & 1) ? nAfter : nBefore;
    const n2 = (mode & 1) ? nBefore : nAfter;
    const eta = n1 / n2;
    const cosI = -(nx * dx + nz * dz);
    if (mode & 2) {
      dx += 2 * cosI * nx; dz += 2 * cosI * nz;
      ph++;
    } else {
      const sin2T = eta * eta * (1 - cosI * cosI);
      if (sin2T >= 1) { ok = false; break; }
      const f = eta * cosI - Math.sqrt(1 - sin2T);
      dx = eta * dx + f * nx; dz = eta * dz + f * nz;
    }
  }

  if (ok && dz > 1e-9) {
    const t = (Z_SENSOR - oz) / dz;
    if (t > 0) { pts.push([oz + t * dz, ox + t * dx]); phase.push(ph); } else ok = false;
  } else if (ok) ok = false;
  return { pts, phase, ok };
}

// The rays to draw: up to LV_MAX_RAYS, evenly spread over those of a fine launch scan that get through
function lensViewRays(M, seq, dx, dz, irisR) {
  const [u0, u1] = pupilRegion(M, dx, dz);
  const all = [];
  for (let i = 0; i < LV_SAMPLES; i++) {
    const p = u0 + (u1 - u0) * (i + 0.5) / LV_SAMPLES;
    all.push(lensViewTrace(M, seq, M.GCH, p, dx, dz, irisR));
  }
  const good = all.filter(r => r.ok);
  const pool = good.length ? good : all;
  const n = Math.min(LV_MAX_RAYS, pool.length);
  const picked = [];
  for (let i = 0; i < n; i++) picked.push(pool[n === 1 ? pool.length >> 1 : Math.round(i * (pool.length - 1) / (n - 1))]);
  return { rays: picked, through: good.length, scanned: all.length };
}

// Sun angle of the popup (degrees): null follows the sun of the scene, a number is the value of the popup's own slider
let lensViewAngle = null;
function lensViewState() {
  const L = cam.lightDir;
  const rho = Math.hypot(L[0], L[1]);
  const sceneAngle = Math.atan2(rho, L[2]);
  return {
    angle: lensViewAngle === null ? sceneAngle : lensViewAngle * Math.PI / 180, sceneAngle,
    iso: getVal('iso'), irisR: getVal('iris'), normal: $('lensNormal').checked,
  };
}

// Draw into the canvas; returns the text for the caption below it
function drawLensView(canvas, M, name) {
  const st = lensViewState();
  const { LENS, Z_POS, Z_SENSOR, IRIS_IDX, NUM_SURFACES: N } = M;
  const css = getComputedStyle(document.documentElement);
  const fg = css.getPropertyValue('--fg').trim() || '#222';
  const accent = css.getPropertyValue('--acc').trim() || '#0b57d0';

  const ghostOn = st.iso >= 0 && st.iso < M.NUM_GHOSTS;
  const seq = ghostOn ? M.GHOST_STEPS[st.iso] : Array.from({ length: N }, (_, k) => k);
  const [gi, gj] = ghostOn ? M.ghosts[st.iso] : [-1, -1];

  const sensorHalf = Math.hypot(SENSOR_WIDTH, SENSOR_WIDTH * 2 / 3) / 2;
  const maxSemi = Math.max(...LENS.map(s => s[3]), sensorHalf);
  const zMin = -0.12 * Z_SENSOR, zMax = Z_SENSOR * 1.04;
  const xMax = maxSemi * 1.12;

  const aspect = Math.min(0.8, Math.max(0.3, 2 * xMax / (zMax - zMin)));
  const maxH = Math.max(260, window.innerHeight * 0.96 - 170);   // the card also holds the title, the controls and the caption
  const cssW = Math.round(Math.min(1240, Math.max(520, window.innerWidth * 0.92 - 40), (maxH - 24) / aspect));
  const cssH = Math.round(cssW * aspect + 24);
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = cssW + 'px';
  canvas.style.height = cssH + 'px';
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cssW, cssH);

  const pad = 14;
  const s = Math.min((cssW - 2 * pad) / (zMax - zMin), (cssH - 2 * pad) / (2 * xMax));
  const cx = pad + ((cssW - 2 * pad) - s * (zMax - zMin)) / 2;
  const cy = cssH / 2;
  // wheel zoom and drag pan (lensViewCam) about the middle of the picture
  const V = lensViewCam;
  const X = z => (cx + (z - zMin) * s - cssW / 2) * V.zoom + cssW / 2 + V.panX;
  const Y = x => (cy - x * s - cssH / 2) * V.zoom + cssH / 2 + V.panY;

  // curve of a surface (flat or spherical) over its clear aperture
  const curve = (k, steps = 56) => {
    const h = LENS[k][3];
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const x = -h + 2 * h * i / steps;
      pts.push([Z_POS[k] + sphereSag(LENS[k][0], Math.abs(x)), x]);
    }
    return pts;
  };

  // glass: between a surface and the next one wherever the medium behind it is glass
  for (let k = 0; k < N - 1; k++) {
    if (k === IRIS_IDX || k + 1 === IRIS_IDX || !(LENS[k][2] > 1.0001)) continue;
    const a = curve(k), b = curve(k + 1).reverse();
    g.beginPath();
    [...a, ...b].forEach(([z, x], i) => (i ? g.lineTo(X(z), Y(x)) : g.moveTo(X(z), Y(x))));
    g.closePath();
    g.fillStyle = `hsla(${Math.round(215 - (LENS[k][2] - 1.45) * 160)}, 70%, 58%, 0.30)`;
    g.fill();
    g.strokeStyle = fg;
    g.globalAlpha = 0.5;
    g.lineWidth = 1;
    g.stroke();
    g.globalAlpha = 1;
  }

  // surfaces
  g.lineWidth = 1.4;
  g.strokeStyle = fg;
  for (let k = 0; k < N; k++) {
    if (k === IRIS_IDX) continue;
    const c = curve(k);
    g.beginPath();
    c.forEach(([z, x], i) => (i ? g.lineTo(X(z), Y(x)) : g.moveTo(X(z), Y(x))));
    const reflects = ghostOn && (k === gi || k === gj);
    g.strokeStyle = reflects ? (k === gj ? LV_PHASE_COLORS[1] : LV_PHASE_COLORS[2]) : fg;
    g.lineWidth = reflects ? 3 : 1.4;
    g.stroke();
  }

  // stop: two plates from the open radius outwards
  {
    const z = Z_POS[IRIS_IDX];
    const outer = Math.max(LENS[Math.max(IRIS_IDX - 1, 0)][3], LENS[Math.min(IRIS_IDX + 1, N - 1)][3]) * 1.25;
    g.strokeStyle = fg;
    g.lineWidth = 3.5;
    g.beginPath();
    for (const sgn of [-1, 1]) {
      g.moveTo(X(z), Y(sgn * Math.min(st.irisR, LENS[IRIS_IDX][3])));
      g.lineTo(X(z), Y(sgn * outer));
    }
    g.stroke();
  }

  // optical axis and sensor
  g.save();
  g.strokeStyle = fg;
  g.globalAlpha = 0.7;
  g.lineWidth = 1;
  g.setLineDash([10, 4, 2, 4]);
  g.beginPath();
  g.moveTo(X(zMin), Y(0));
  g.lineTo(X(zMax), Y(0));
  g.stroke();
  g.restore();
  g.strokeStyle = accent;
  g.lineWidth = 2.5;
  g.beginPath();
  g.moveTo(X(Z_SENSOR), Y(-sensorHalf));
  g.lineTo(X(Z_SENSOR), Y(sensorHalf));
  g.stroke();

  // rays: colourOf(ray, segment) gives the colour of a segment of a ray that gets through
  const dir = [Math.sin(st.angle), Math.cos(st.angle)];
  const drawRays = (rays, colourOf, width) => {
    g.lineWidth = width;
    for (const r of rays) {
      // the way in: from the left edge of the picture to the launch point
      const lead = (r.pts[0][0] - zMin) / Math.max(dir[1], 1e-3);
      g.setLineDash(r.ok ? [] : [5, 4]);
      g.strokeStyle = r.ok ? colourOf(0) : LV_FAIL_COLOR;
      g.beginPath();
      g.moveTo(X(zMin), Y(r.pts[0][1] - lead * dir[0]));
      g.lineTo(X(r.pts[0][0]), Y(r.pts[0][1]));
      g.stroke();
      for (let i = 1; i < r.pts.length; i++) {
        g.strokeStyle = r.ok ? colourOf(r.phase[i - 1]) : LV_FAIL_COLOR;
        g.beginPath();
        g.moveTo(X(r.pts[i - 1][0]), Y(r.pts[i - 1][1]));
        g.lineTo(X(r.pts[i][0]), Y(r.pts[i][1]));
        g.stroke();
      }
      if (!r.ok) {   // where it stopped
        const e = r.pts[r.pts.length - 1];
        g.setLineDash([]);
        g.beginPath();
        g.arc(X(e[0]), Y(e[1]), 3, 0, 7);
        g.stroke();
      }
    }
    g.setLineDash([]);
  };
  // the normal path under the ghost's (a ghost is isolated and the box is ticked)
  let normalThrough = -1;
  if (ghostOn && st.normal) {
    const normalSeq = Array.from({ length: N }, (_, k) => k);
    const nr = lensViewRays(M, normalSeq, dir[0], dir[1], st.irisR);
    normalThrough = nr.through;
    drawRays(nr.rays, () => LV_NORMAL_COLOR, 1.2);
  }
  const { rays, through, scanned } = lensViewRays(M, seq, dir[0], dir[1], st.irisR);
  drawRays(rays, ph => LV_PHASE_COLORS[Math.min(ph, 2)], 1.2);

  // surface numbers
  g.fillStyle = fg;
  g.font = '10px system-ui, sans-serif';
  g.textAlign = 'center';
  for (let k = 0; k < N; k++) {
    const top = k === IRIS_IDX ? Math.max(LENS[IRIS_IDX][3] * 1.25, st.irisR) : LENS[k][3];
    const c = curve(k);
    g.globalAlpha = 0.75;
    g.fillText(k === IRIS_IDX ? 'stop' : String(k), X(c[c.length - 1][0]), Y(top) - 4 - (k % 2) * 10);
  }
  g.globalAlpha = 1;
  g.fillStyle = accent;
  g.fillText('sensor', X(Z_SENSOR), Y(sensorHalf) - 6);

  const deg = st.angle * 180 / Math.PI;
  const lines = [`${name} · ${N} surfaces · focal length ${M.FOCAL_LENGTH.toFixed(1)} mm · light ${deg.toFixed(1)}° off axis · iris radius ${st.irisR.toFixed(2)} mm`];
  if (ghostOn) {
    lines.push(`Ghost ${st.iso}: the light reflects at surface ${gj} (orange), then at surface ${gi} (green). ` +
      (through ? `${through} of ${scanned} launch positions reach the sensor` : 'no ray reaches the sensor'));
    if (st.normal) lines.push(normalThrough > 0 ? 'Grey: the normal path of the light (refraction only).' : 'Normal path: no ray reaches the sensor at this angle.');
  } else {
    lines.push(through ? 'Normal path of the light (refraction only). Isolate a ghost with the slider to see its reflection path.'
      : 'No ray reaches the sensor at this angle');
  }
  lines.push('Mouse wheel: zoom, drag: pan, double click: reset.');
  return lines;
}

// Popup wiring: the drawing follows the sun, iris and isolate sliders while it is open
let lensViewTimer = 0, lensViewSig = '';
const lensViewCam = { zoom: 1, panX: 0, panY: 0 };
function lensViewRefresh(force) {
  if (!M || !$('lensPopup').classList.contains('show')) return;
  const st = lensViewState();
  const sig = [lensIndex, M.NUM_GHOSTS, st.iso, st.irisR, st.angle.toFixed(4), st.normal, M.FOCAL_LENGTH, window.innerWidth, window.innerHeight,
    lensViewCam.zoom, lensViewCam.panX, lensViewCam.panY].join();
  if (!force && sig === lensViewSig) return;
  lensViewSig = sig;
  // the sliders show the state (the ghost is the isolate slider of the scene; the angle follows the scene until it is moved here)
  const ghost = $('lensGhost');
  ghost.min = -1; ghost.max = M.NUM_GHOSTS - 1; ghost.value = st.iso;
  $('lensGhostV').textContent = st.iso >= 0 && st.iso < M.NUM_GHOSTS ? `#${st.iso} (surfaces ${M.ghosts[st.iso].join(' and ')})` : 'none';
  const deg = st.angle * 180 / Math.PI;
  $('lensAngle').value = deg;
  $('lensAngleV').textContent = deg.toFixed(1) + '°' + (lensViewAngle === null ? ' (scene)' : '');
  const lines = drawLensView($('lensCanvas'), M, lensLabel(pbrtDatStrings[lensIndex], lensIndex));
  $('lensCaption').textContent = lines.join('\n');
}
function lensViewShow(show) {
  $('lensPopup').classList.toggle('show', show);
  clearInterval(lensViewTimer);
  if (show) {
    lensViewRefresh(true);
    lensViewTimer = setInterval(() => lensViewRefresh(false), 200);
  }
}
$('lensCanvas').addEventListener('wheel', e => {
  e.preventDefault();
  const r = $('lensCanvas').getBoundingClientRect();
  const mx = e.clientX - r.left - r.width / 2, my = e.clientY - r.top - r.height / 2;
  const f = Math.exp(-e.deltaY * 0.0015), z = Math.min(40, Math.max(1, lensViewCam.zoom * f));
  const k = z / lensViewCam.zoom;   // keep the point under the cursor where it is
  lensViewCam.panX = mx - (mx - lensViewCam.panX) * k;
  lensViewCam.panY = my - (my - lensViewCam.panY) * k;
  lensViewCam.zoom = z;
  if (z === 1) lensViewCam.panX = lensViewCam.panY = 0;
  lensViewRefresh(false);
}, { passive: false });
{
  let drag = null;
  $('lensCanvas').addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; $('lensCanvas').setPointerCapture(e.pointerId); });
  $('lensCanvas').addEventListener('pointermove', e => {
    if (!drag) return;
    lensViewCam.panX += e.clientX - drag[0];
    lensViewCam.panY += e.clientY - drag[1];
    drag = [e.clientX, e.clientY];
    lensViewRefresh(false);
  });
  $('lensCanvas').addEventListener('pointerup', () => { drag = null; });
  $('lensCanvas').addEventListener('dblclick', () => { lensViewCam.zoom = 1; lensViewCam.panX = lensViewCam.panY = 0; lensViewRefresh(false); });
}
$('lensAngle').oninput = () => { lensViewAngle = +$('lensAngle').value; lensViewRefresh(false); };
$('lensAngleReset').onclick = () => { lensViewAngle = null; lensViewRefresh(false); };
$('lensGhost').oninput = () => {   // the isolate slider of the scene, so the flare shows the same ghost
  $('iso').value = $('lensGhost').value;
  $('iso').dispatchEvent(new Event('input', { bubbles: true }));
  lensViewRefresh(false);
};
$('lensNormal').onchange = () => lensViewRefresh(false);
$('lensView').onclick = () => lensViewShow(true);
$('lensClose').onclick = () => lensViewShow(false);
$('lensPopup').onclick = e => { if (e.target === $('lensPopup')) lensViewShow(false); };
addEventListener('keydown', e => { if (e.key === 'Escape') lensViewShow(false); });
