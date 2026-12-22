// ---- CPU ray tracer (fitting only; mirrors trace() in the compute shader) ---
// Returns [sensorX, sensorY, apertureX, apertureY, rho, tau] or null on failure.
// The lens is read from flat typed arrays, built once per lens. Hot: about 80% of the fit is spent in here.
const traceTables = new WeakMap();
function traceTable(M) {
  let t = traceTables.get(M.LENS);
  if (t && t.IOR === M.IOR) return t;
  const n = M.LENS.length;
  t = { IOR: M.IOR, R: new Float64Array(n), cz: new Float64Array(n), ap2: new Float64Array(n), z: Float64Array.from(M.Z_POS), before: [], after: [] };
  for (let k = 0; k < n; k++) { t.R[k] = M.LENS[k][0]; t.cz[k] = M.Z_POS[k] + M.LENS[k][0]; t.ap2[k] = M.LENS[k][3] ** 2; }
  for (let c = 0; c < M.NCH; c++) {
    t.after.push(Float64Array.from({ length: n }, (_, k) => M.IOR[c][k]));
    t.before.push(Float64Array.from({ length: n }, (_, k) => k ? M.IOR[c][k - 1] : 1));
  }
  traceTables.set(M.LENS, t);
  return t;
}
function traceCPU(M, seq, ch, px, py, dx, dy, dz) {
  const T = traceTable(M), tR = T.R, tcz = T.cz, tap = T.ap2, before = T.before[ch], after = T.after[ch];
  const iris = M.IRIS_IDX, coatMode = M.coatMode;
  let ox = px, oy = py, oz = 0, tau = 1, rho = 0, ax = 0, ay = 0;
  for (let s = 0; s < seq.length; s++) {
    const packed = seq[s], k = packed & 255, mode = packed >> 8;
    if (k === iris) {
      const t = (T.z[k] - oz) / dz;
      ox += t * dx; oy += t * dy; oz += t * dz;
      ax = ox; ay = oy;
      continue;
    }
    if ((dz < 0) !== ((mode & 1) === 1)) return null;   // a ray that was bent past 90 degrees and runs the wrong way never gets to this surface
    const R = tR[k], cz = tcz[k], ocz = oz - cz;
    const B = ox * dx + oy * dy + ocz * dz;
    const C = ox * ox + oy * oy + ocz * ocz - R * R;
    const disc = B * B - C;
    if (disc < 0) return null;
    const root = Math.sqrt(disc);
    const t = (R > 0) === (dz > 0) ? -B - root : -B + root;
    ox += t * dx; oy += t * dy; oz += t * dz;
    let nx = ox, ny = oy, nz = oz - cz;
    const inv = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
    nx *= inv; ny *= inv; nz *= inv;
    let cosI = -(nx * dx + ny * dy + nz * dz);
    if (cosI < 0) { nx = -nx; ny = -ny; nz = -nz; cosI = -cosI; }
    const h = (ox * ox + oy * oy) / tap[k];
    if (h > rho) rho = h;
    const n1 = (mode & 1) ? after[k] : before[k], n2 = (mode & 1) ? before[k] : after[k];
    if (mode & 2) {
      let Rf;
      if (coatMode === 1) {
        const nCoat = Math.max(Math.sqrt(T.before[M.GCH][k] * T.after[M.GCH][k]), COAT_MIN_INDEX);
        Rf = coatedReflectance(cosI, M.CH.wl[ch], M.coatLambda0[k] / (4 * nCoat), n1, nCoat, n2);
      } else if (coatMode === COAT_MULTI) {
        Rf = coatLUTReflectance(M.coatLUT, coatLutFloats(M.NCH), k, mode & 1, cosI, ch);
      } else Rf = flatReflectance(n1, n2, cosI);
      tau *= Rf;
      dx += 2 * cosI * nx; dy += 2 * cosI * ny; dz += 2 * cosI * nz;
    } else {
      const eta = n1 / n2, sin2T = eta * eta * (1 - cosI * cosI);
      if (sin2T >= 1) return null;
      if (coatMode === 0) tau *= 1 - flatReflectance(n1, n2, cosI);
      const factor = eta * cosI - Math.sqrt(1 - sin2T);
      dx = eta * dx + factor * nx; dy = eta * dy + factor * ny; dz = eta * dz + factor * nz;
    }
  }
  if (!(dz > 0)) return null;
  const tSensor = (M.Z_SENSOR - oz) / dz;
  return [ox + tSensor * dx, oy + tSensor * dy, ax, ay, rho, tau];
}
function flatReflectance(n1, n2, cosI) {
  const eta = n1 / n2, sin2T = eta * eta * (1 - cosI * cosI);
  if (sin2T >= 1) return 1;
  const cosT = Math.sqrt(1 - sin2T);
  const rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT), rp = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
  return 0.5 * (rs * rs + rp * rp) * COAT_FLAT;
}
// The light lies in the xz plane, so the ray from (u, -v) is the mirror image of the one from (u, v): the fit traces one half
// of every (symmetric) sample grid and mirrors it.
const mirrorRay = r => r && [r[0], -r[1], r[2], -r[3], r[4], r[5]];

// ---- Chebyshev basis + linear solver ---------------------------------------
function chebT(x) {
  const t = [1, x];
  for (let i = 2; i < 6; i++) t.push(2 * x * t[i - 1] - t[i - 2]);
  return t;
}

// Terms ordered by total degree, so the first (d+1)(d+2)/2 terms are the degree-d basis.
function chebBasis2D(a, b) {
  const p = chebT(a), q = chebT(b), terms = [];
  for (let deg = 0; deg < 6; deg++) for (let j = 0; j <= deg; j++) terms.push(p[deg - j] * q[j]);
  return terms;
}

// Gaussian elimination with partial pivoting (in place; solution ends up in Y).
function solveLinearSystem(A, Y, n, m) {
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[pivot][i])) pivot = r;
    [A[i], A[pivot]] = [A[pivot], A[i]];
    [Y[i], Y[pivot]] = [Y[pivot], Y[i]];
    for (let r = i + 1; r < n; r++) {
      const factor = A[r][i] / A[i][i];
      if (!factor) continue;
      for (let c = i; c < n; c++) A[r][c] -= factor * A[i][c];
      for (let c = 0; c < m; c++) Y[r][c] -= factor * Y[i][c];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let c = 0; c < m; c++) {
      let sum = Y[i][c];
      for (let k = i + 1; k < n; k++) sum -= A[i][k] * Y[k][c];
      Y[i][c] = sum / A[i][i];
    }
  }
  return Y;
}

// Solves the normal equations (A, Y) of the degree-5 basis for every degree 1..5 separately and hands each solution on
function solveDegrees(A, Y, ridge, store) {
  for (let d = 1; d <= FIT_DEGREES; d++) {
    const nd = (d + 1) * (d + 2) / 2;
    const Ad = Array.from({ length: nd }, (_, i) => Float64Array.from(A[i].subarray(0, nd)));
    const Yd = Array.from({ length: nd }, (_, i) => Float64Array.from(Y[i]));
    for (let i = 0; i < nd; i++) Ad[i][i] += ridge;
    solveLinearSystem(Ad, Yd, nd, POLY_OUTPUTS);
    store(d, Yd, nd);
  }
}

// ---- Polynomial + mask fit ---------------------------------------------------
// Per ghost and zone (light angle) we store:
//  * the pupil bounding box [u0,u1]x[v0,v1] and validity,
//  * a MASK_N x MASK_N grid of max(rho, |sensor|/ROI) -> exact ghost outline (<= 1 inside),
//  * for every channel and every degree 1..5 its own least-squares polynomial for
//    sensor xy, aperture xy and log(tau) (separate fits: truncating a degree-5 fit is
//    only optimal with complete sampling, which masked samples break),
//  * the brightness score used for culling.
// All polynomials and masks are parametrised by the *normalised* box coordinate in [-1,1]^2.
// Between two zones the shader evaluates both at the same normalised coordinate while the
// box itself is interpolated, so a polynomial is never used outside its own fit domain.
const CHEB_NODES = Array.from({ length: FIT_N }, (_, i) => Math.cos(Math.PI * (i + 0.5) / FIT_N));
for (let i = 0; i < FIT_N / 2; i++) CHEB_NODES[FIT_N - 1 - i] = -CHEB_NODES[i];   // exactly symmetric
// basis values at every node pair (index a * FIT_N + b)
const CHEB_ROWS = Array.from({ length: FIT_N * FIT_N }, (_, i) => Float64Array.from(chebBasis2D(CHEB_NODES[Math.floor(i / FIT_N)], CHEB_NODES[i % FIT_N])));

// Launch region on the plane z = 0 of the rays that can enter the front surface: its aperture disc, stretched along u by the
// sag of the surface times tan(theta) (a ray that hits the surface at height z started at u_hit - z tan(theta)).
function pupilRegion(M, dx, dz) {
  const R = M.PUPIL_RADIUS;
  const shift = M.PUPIL_SAG * (dx / dz);
  return [Math.min(-R, -R - shift), Math.max(R, R - shift), -R, R];
}

// The valid rays of one connected part of the traced cells of a scan grid (cells up to PART_GAP apart are connected, and
// so are mirror images in v, which the rotational symmetry pairs up): the part with the most of them inside the box `near`
// (else the closest to its centre), or without it the one with the most visible ones.
function choosePart(cells, nx, ny, near) {
  const done = new Uint8Array(cells.length);
  let best = [], bestRank = null;
  for (let start = 0; start < cells.length; start++) {
    if (!cells[start] || done[start]) continue;
    const part = [], stack = [start];
    done[start] = 1;
    while (stack.length) {
      const k = stack.pop(), a = Math.floor(k / ny), b = k % ny;
      if (cells[k].valid) part.push(cells[k]);
      for (const bc of [b, ny - 1 - b]) {
        for (let i = Math.max(0, a - PART_GAP); i <= Math.min(nx - 1, a + PART_GAP); i++) {
          for (let j = Math.max(0, bc - PART_GAP); j <= Math.min(ny - 1, bc + PART_GAP); j++) {
            const q = i * ny + j;
            if (cells[q] && !done[q]) { done[q] = 1; stack.push(q); }
          }
        }
      }
    }
    if (!part.length) continue;
    let rank;
    if (near) {
      const cu = (near[0] + near[1]) / 2, cv = (near[2] + near[3]) / 2;
      rank = [part.filter(h => h.u >= near[0] && h.u <= near[1] && h.v >= near[2] && h.v <= near[3]).length,
        -Math.min(...part.map(h => Math.hypot(h.u - cu, h.v - cv)))];
    } else {
      rank = [part.filter(h => h.seen).length, part.length];
    }
    if (!bestRank || rank[0] > bestRank[0] || (rank[0] === bestRank[0] && rank[1] > bestRank[1])) { best = part; bestRank = rank; }
  }
  return best;
}

// Bounding box (on the launch plane) of all rays that reach the sensor region of interest.
// win = [u0, u1, v0, v1] restricts the search to a window (seeded scan; null if nothing is found there).
// The rays can trace through in separate parts of the launch plane (e.g. a central disc and a ring, with total internal
// reflection in between). One polynomial per zone cannot span such a break and zones are blended with each other, so the
// box holds one part only: the one around `near` (the box of a neighbouring zone), else the one with the most rays on the
// visible part of the sensor (allParts: every part in the window). Gaps from vignetting alone do not count: the mapping is continuous across them.
function scanPupilBox(M, seq, dx, dz, isValid, win = null, maxCell = 0, near = null, allParts = false) {
  const [pu0, pu1, pv0, pv1] = pupilRegion(M, dx, dz);
  const R = M.PUPIL_RADIUS;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, n = 0;

  // cells of sx x sy (sized per axis: a ghost's region can be a crescent far narrower than it is tall), larger where the
  // window would need more than 96 of them: cellX, cellY are the sizes of the last scan
  let cellX = 0, cellY = 0;
  const scan = (xa, xb, ya, yb, sx, sy) => {
    const nx = Math.max(1, Math.min(96, Math.ceil((xb - xa) / sx - 1e-9)));
    const ny = Math.max(1, Math.min(96, Math.ceil((yb - ya) / sy - 1e-9)));
    const cx = (xb - xa) / nx, cy = (yb - ya) / ny;
    cellX = Math.max(sx, cx); cellY = Math.max(sy, cy);
    const hits = new Array(nx * ny).fill(null);
    for (let a = 0; a < nx; a++) {
      for (let b = 0; b < ny; b++) {
        const u = xa + (a + 0.5) * cx, v = ya + (b + 0.5) * cy;
        if (ya === -yb && b >= ny / 2) {
          const twin = hits[a * ny + ny - 1 - b];
          if (twin) hits[a * ny + b] = { u, v: -twin.v, valid: twin.valid, seen: twin.seen };
          continue;
        }
        const r = traceCPU(M, seq, M.GCH, u, v, dx, 0, dz);
        if (r) hits[a * ny + b] = { u, v, valid: isValid(r), seen: Math.hypot(r[0], r[1]) <= VIS_RADIUS_MM };
      }
    }
    for (const { u, v } of allParts ? hits.filter(h => h && h.valid) : choosePart(hits, nx, ny, near)) {
      n++;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u);
      v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
  };
  // scan a window and, while the part runs into one of its sides, widen that side (or the box would be cut off)
  const scanWhole = (xa, xb, ya, yb, sx, sy) => {
    scan(xa, xb, ya, yb, sx, sy);
    for (let it = 0; it < SCAN_GROW_ITERS && n; it++) {
      const left = u0 - xa < cellX && xa > pu0, right = xb - u1 < cellX && xb < pu1;
      const low = v0 - ya < cellY && ya > pv0, high = yb - v1 < cellY && yb < pv1;
      if (!(left || right || low || high)) break;
      const gu = u1 - u0 + 2 * cellX, gv = v1 - v0 + 2 * cellY;
      if (left) xa = Math.max(pu0, xa - gu);
      if (right) xb = Math.min(pu1, xb + gu);
      if (low) ya = Math.max(pv0, ya - gv);
      if (high) yb = Math.min(pv1, yb + gv);
      scan(xa, xb, ya, yb, sx, sy);
    }
  };

  let sx, sy;
  if (win) {
    const xa = Math.max(pu0, win[0]), xb = Math.min(pu1, win[1]), ya = Math.max(pv0, win[2]), yb = Math.min(pv1, win[3]);
    if (xb <= xa || yb <= ya) return null;
    sx = (xb - xa) / SEED_N; sy = (yb - ya) / SEED_N;
    if (maxCell > 0) { sx = Math.min(sx, maxCell); sy = Math.min(sy, maxCell); }
    scanWhole(xa, xb, ya, yb, sx, sy);
    if (n < 3) {   // a sliver can slip between the cells: once more with finer ones across it
      sx /= 3;
      scanWhole(xa, xb, ya, yb, sx, sy);
    }
  } else {
    sx = sy = 2 * R / SCAN_N;
    scan(pu0, pu1, pv0, pv1, sx, sy);
    if (n < 3) {
      sx = sy = 2 * R / SCAN_FINE_N;
      scan(pu0, pu1, pv0, pv1, sx, sy);
    }
  }
  if (n < 3) return null;

  // the refining scans stay on the part found above
  if (!near) near = [u0, u1, v0, v1];
  for (let it = 0; it < REFINE_ITERS; it++) {
    const xa = Math.max(pu0, u0 - 1.5 * cellX), xb = Math.min(pu1, u1 + 1.5 * cellX);
    const ya = Math.max(pv0, v0 - 1.5 * cellY), yb = Math.min(pv1, v1 + 1.5 * cellY);
    sx = (xb - xa) / REFINE_N; sy = (yb - ya) / REFINE_N;
    scanWhole(xa, xb, ya, yb, sx, sy);
  }

  // Pad (the red and blue boxes differ slightly from the green one) and clamp to the launch region
  const padU = 1.5 * cellX, padV = 1.5 * cellY;
  const hv = Math.min(pv1, Math.max(-v0, v1) + padV);
  return [Math.max(pu0, u0 - padU), Math.min(pu1, u1 + padU), -hv, hv];
}

// Search window for the box of a zone from the box `prev` of a neighbouring zone `gap` zones away (and, when known, the
// box `prev2` one zone beyond it, which gives the shift per zone). wide = unsure about the shift.
function seedWindow(prev, prev2, gap, R, wide) {
  const cu = (prev[0] + prev[1]) / 2, cv = (prev[2] + prev[3]) / 2;
  const hu = (prev[1] - prev[0]) / 2, hv = (prev[3] - prev[2]) / 2;
  let pu = cu, pv = cv, shift = 0;
  if (prev2) {
    const du = cu - (prev2[0] + prev2[1]) / 2, dv = cv - (prev2[2] + prev2[3]) / 2;
    shift = Math.hypot(du, dv) * Math.abs(gap);
    if (!wide) { pu += du * gap; pv += dv * gap; }
  }
  const m = wide || !prev2 ? 2 * shift + 0.15 * R : 0.7 * shift + 0.04 * R;
  return [pu - 1.4 * hu - m, pu + 1.4 * hu + m, pv - 1.4 * hv - m, pv + 1.4 * hv + m];
}

// flux-weighted upper-tail flux density from the traced mask grid (see SCORE_ENERGY_TAIL)
function brightnessScore(nodes, box) {
  const du = (box[1] - box[0]) / (MASK_N - 1), dv = (box[3] - box[2]) / (MASK_N - 1);
  const cells = [];
  let total = 0;
  for (let j = 0; j + 1 < MASK_N; j++) {
    for (let i = 0; i + 1 < MASK_N; i++) {
      const a = nodes[j * MASK_N + i], b = nodes[j * MASK_N + i + 1];
      const c = nodes[(j + 1) * MASK_N + i + 1], d = nodes[(j + 1) * MASK_N + i];
      if (!a || !b || !c || !d) continue;
      const flux = 0.25 * (a.tau + b.tau + c.tau + d.tau) * du * dv;
      const area = 0.5 * Math.abs((c.x - a.x) * (d.y - b.y) - (d.x - b.x) * (c.y - b.y));
      cells.push([flux / Math.max(area, VIS_MIN_AREA_MM2), flux]);
      total += flux;
    }
  }
  if (!cells.length || total <= 0) return [0, 0];
  cells.sort((p, q) => q[0] - p[0]);
  let acc = 0;
  for (const [density, flux] of cells) {
    acc += flux;
    if (acc >= SCORE_ENERGY_TAIL * total) return [density, total];
  }
  return [cells[cells.length - 1][0], total];
}

// Sun-disk blur ("defocus") Jacobian of a ghost: how its image moves when the light
// direction changes, at a fixed point of the iris. A ghost moves almost rigidly with the
// light, so a sun of angular radius r blurs it by the disk {J u r, |u| <= 1}. Returned in the
// zone frame (light in the xz plane) as [ds/dtheta (2), ds/d(tangential angle) (2)], mm/rad.
// The tangential column uses rotational symmetry: s(Rp, RL) = R s(p, L).
// (per zone: M.SUN_J_FLOATS = 4 per channel)
function sunJacobian(M, seq, c, px, py, theta) {
  const hp = 1e-3 * M.PUPIL_RADIUS, ht = 2e-4;
  const f = (x, y, th) => traceCPU(M, seq, c, x, y, Math.sin(th), 0, Math.cos(th));
  const r0 = f(px, py, theta);
  const rx1 = f(px + hp, py, theta), rx0 = f(px - hp, py, theta);
  const ry1 = f(px, py + hp, theta), ry0 = f(px, py - hp, theta);
  const rt1 = f(px, py, theta + ht), rt0 = f(px, py, theta - ht);
  if (!r0 || !rx1 || !rx0 || !ry1 || !ry0 || !rt1 || !rt0) return null;
  const d = (a, b, h, k) => (a[k] - b[k]) / (2 * h);
  // [sensor x, sensor y, aperture x, aperture y] derivatives w.r.t. pupil x, pupil y, theta
  const Dx = [0, 1, 2, 3].map(k => d(rx1, rx0, hp, k));
  const Dy = [0, 1, 2, 3].map(k => d(ry1, ry0, hp, k));
  const Dt = [0, 1, 2, 3].map(k => d(rt1, rt0, ht, k));
  // tangential (phi) derivative at a fixed pupil point: R90 out - D_p (R90 p)
  const Dphi = [-r0[1], r0[0], -r0[3], r0[2]].map((v, k) => v - (Dx[k] * -py + Dy[k] * px));
  // hold the aperture point fixed: ds|a = ds|p - S_p A_p^-1 da|p
  const det = Dx[2] * Dy[3] - Dy[2] * Dx[3];
  if (Math.abs(det) < 1e-12) return null;
  const atFixedA = D => {
    const ia = (Dy[3] * D[2] - Dy[2] * D[3]) / det, ib = (-Dx[3] * D[2] + Dx[2] * D[3]) / det;
    return [D[0] - Dx[0] * ia - Dy[0] * ib, D[1] - Dx[1] * ia - Dy[1] * ib];
  };
  const jt = atFixedA(Dt);
  const sinT = Math.sin(theta);
  const jp = sinT < 1e-3 ? [-jt[1], jt[0]] : atFixedA(Dphi).map(v => v / sinT);
  return [jt[0], jt[1], jp[0], jp[1]];
}

// The Jacobian above is exact at one pupil point, but it is the derivative of a fold-prone map:
// where the ghost's aperture-to-pupil mapping is nearly singular (a caustic of the pupil
// mapping) the value at a single point can be hundreds of times the typical one, and a ghost
// blurred by it smears across the sensor. The fitted blur applies one J to the whole ghost, so
// take the component-wise median over a spread of the valid pupil points instead.
// cands: the valid points of one half (v > 0) of the pupil. The mirrored half has the same diagonal terms and the opposite cross
// terms, whose median is therefore 0. The samples are spread evenly over the whole list; their number is odd so that they do
// not keep hitting the same row of the FIT_N / 2 points per column.
const SUN_J_SAMPLES = 33;
function robustSunJacobian(M, seq, c, cands, theta) {
  const n = Math.min(SUN_J_SAMPLES, cands.length);
  const Js = [];
  for (let i = 0; i < n; i++) {
    const [px, py] = cands[Math.floor((i + 0.5) * cands.length / n)];
    const J = sunJacobian(M, seq, c, px, py, theta);
    if (J) Js.push(J);
  }
  if (!Js.length) return null;
  const median = k => {
    const v = Js.map(J => J[k]).sort((a, b) => a - b);
    return v.length & 1 ? v[v.length >> 1] : 0.5 * (v[(v.length >> 1) - 1] + v[v.length >> 1]);
  };
  return [median(0), 0, 0, median(3)];
}

// rays: the traced rays of the nodes (same index).
// Least-squares weights of the FIT_N x FIT_N Chebyshev nodes of a pupil box (index a * FIT_N + b), normalised to a mean
// of 1: 1 / (floor^2 + |Jacobian of the sensor position of channel ch|^2) by central differences of the exact trace (one-sided
// next to a failed ray, a rim weight where both fail). The floor is a fraction of the median gradient so a nearly
// stationary (focused) region cannot take the whole fit.
function fitWeights(M, seq, ch, box, dx, dz, rays) {
  const [u0, u1, v0, v1] = box;
  const hu = 1e-3 * (u1 - u0), hv = 1e-3 * (v1 - v0);
  const g2 = new Float64Array(FIT_N * FIT_N).fill(-1);
  const f = (x, y) => traceCPU(M, seq, ch, x, y, dx, 0, dz);
  for (let a = 0; a < FIT_N; a++) {
    for (let b = 0; b < FIT_N; b++) {
      if (2 * b >= FIT_N) { g2[a * FIT_N + b] = g2[a * FIT_N + FIT_N - 1 - b]; continue; }
      const px = (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * CHEB_NODES[a];
      const py = (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * CHEB_NODES[b];
      const c = rays[a * FIT_N + b];
      if (!c) continue;
      const d = (p, q, h) => (p && q ? [(p[0] - q[0]) / h, (p[1] - q[1]) / h] : null);
      const xp = f(px + hu, py), xm = f(px - hu, py), yp = f(px, py + hv), ym = f(px, py - hv);
      const gx = d(xp || c, xm || c, (xp ? hu : 0) + (xm ? hu : 0)), gy = d(yp || c, ym || c, (yp ? hv : 0) + (ym ? hv : 0));
      if (!gx || !gy) continue;
      g2[a * FIT_N + b] = gx[0] * gx[0] + gx[1] * gx[1] + gy[0] * gy[0] + gy[1] * gy[1];
    }
  }
  const valid = Array.from(g2).filter(v => v >= 0).sort((p, q) => p - q);
  const floor2 = FIT_GRAD_FLOOR * FIT_GRAD_FLOOR * (valid.length ? valid[valid.length >> 1] : 1) + 1e-12;
  const w = new Float64Array(FIT_N * FIT_N);
  let sum = 0;
  for (let i = 0; i < w.length; i++) {
    w[i] = 1 / (floor2 + (g2[i] >= 0 ? g2[i] : (valid.length ? valid[valid.length - 1] : 1)));
    sum += w[i];
  }
  for (let i = 0; i < w.length; i++) w[i] *= w.length / sum;
  return w;
}

// Fit of ghost g for the light angle theta, inside the pupil box found by the zone search, into zone `zoneIdx` of the storage of M.
// Returns false if there are too few usable rays.
function fitZone(M, g, zoneIdx, theta, box) {
  const seq = M.GHOST_STEPS[g];
  const irisMax = M.LENS[M.IRIS_IDX][3];
  const irisR2 = irisMax * irisMax;
  const roi = M.roi, roi2 = roi * roi;
  const dx = Math.sin(theta), dz = Math.cos(theta);
  const fitRoi2 = roi2 * FIT_ROI_MARGIN ** 2;
  const fitIris2 = irisR2 * FIT_IRIS_MARGIN ** 2;
  const [u0, u1, v0, v1] = box;

  // 2. Mask grid (failed rays count as "far outside") and brightness score
  const maskOffset = M.maskBase + zoneIdx * MASK_N * MASK_N;
  const nodes = new Array(MASK_N * MASK_N).fill(null), rays = new Array(MASK_N * MASK_N);
  const visR2 = VIS_RADIUS_MM * VIS_RADIUS_MM;
  let rMin = 1e9;
  for (let j = 0; j < MASK_N; j++) {
    for (let i = 0; i < MASK_N; i++) {
      const r = rays[j * MASK_N + i] = 2 * j >= MASK_N ? mirrorRay(rays[(MASK_N - 1 - j) * MASK_N + i])
        : traceCPU(M, seq, M.GCH, u0 + (u1 - u0) * i / (MASK_N - 1), v0 + (v1 - v0) * j / (MASK_N - 1), dx, 0, dz);
      let value = MASK_RHO_CAP;
      if (r) {
        const s2 = r[0] * r[0] + r[1] * r[1];
        value = Math.min(Math.max(r[4], Math.sqrt(s2) / roi), MASK_RHO_CAP);
        if (r[4] <= 1 && r[2] * r[2] + r[3] * r[3] <= irisR2) {
          rMin = Math.min(rMin, Math.sqrt(s2));
          if (s2 <= visR2 && r[5] > 0) nodes[j * MASK_N + i] = { x: r[0], y: r[1], tau: r[5] };
        }
      }
      M.coefs[maskOffset + j * MASK_N + i] = value;
    }
  }
  const [score, flux] = brightnessScore(nodes, box);

  // 3. Least-squares fits. Failed rays are skipped; escaped-but-near rays
  //    (rho in (1, FIT_RHO_MAX]) are kept so the fit stays accurate at the edge.
  //    Every node is weighted by 1 / (FIT_GRAD_FLOOR^2 + |ds/dp|^2) (each channel's own sensor Jacobian with respect to the
  //    pupil point), i.e. the error counts as the pupil-space displacement that would explain it. A ghost map is steep
  //    near the rim of its pupil region (sensor positions tens of mm away) but nearly flat where the image concentrates;
  //    an unweighted fit spends its degrees of freedom on the rim and leaves the core, which holds most of the energy,
  //    off by whole image features (a hollow, squared-off ghost).
  //    Next to the angle where a ghost vanishes, some colours are gone (total internal reflection) while green still has rays.
  //    So the ridge pulls the other channels towards the green fit, not towards zero: one without samples keeps the green
  //    positions and blur, and its tauMax of 0 makes it dark. (A zero fit would put its image on the optical axis, and the
  //    blend with the zone before would drag it there.)
  let greenSamples = 0, greenJ = null;
  const greenBase = ((zoneIdx * M.NCH + M.GCH) * FIT_DEGREES + FIT_DEGREES - 1) * FIT_STRIDE;
  const channels = Array.from({ length: M.NCH }, (_, c) => c).sort((a, b) => (b === M.GCH) - (a === M.GCH));   // green first
  for (const c of channels) {
    const rays = new Array(FIT_N * FIT_N);
    for (let a = 0; a < FIT_N; a++) {
      for (let b = 0; b < FIT_N; b++) {
        rays[a * FIT_N + b] = 2 * b >= FIT_N ? mirrorRay(rays[a * FIT_N + FIT_N - 1 - b]) : traceCPU(M, seq, c,
          (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * CHEB_NODES[a], (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * CHEB_NODES[b], dx, 0, dz);
      }
    }
    const wts = fitWeights(M, seq, c, box, dx, dz, rays);
    const jCands = [];   // valid samples inside the iris (half v > 0), where the blur Jacobian is sampled
    const A = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_TERMS));
    const Y = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_OUTPUTS));
    let count = 0, tauMax = 0;

    for (let a = 0; a < FIT_N; a++) {
      for (let b = 0; b < FIT_N; b++) {
        const qu = CHEB_NODES[a], qv = CHEB_NODES[b];
        const px = (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * qu;
        const py = (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * qv;
        const r = rays[a * FIT_N + b];
        if (!r || r[4] > FIT_RHO_MAX || r[5] <= 0) continue;
        if (r[0] * r[0] + r[1] * r[1] > fitRoi2) continue;
        if (r[2] * r[2] + r[3] * r[3] > fitIris2) continue;

        const row = CHEB_ROWS[a * FIT_N + b];
        const vals = [r[0], r[1], r[2], r[3], Math.log(Math.max(r[5], 1e-12))];
        const w = wts[a * FIT_N + b];
        for (let i = 0; i < POLY_TERMS; i++) {
          for (let j = 0; j < POLY_TERMS; j++) A[i][j] += w * row[i] * row[j];
          for (let o = 0; o < POLY_OUTPUTS; o++) Y[i][o] += w * row[i] * vals[o];
        }
        count++;
        if (r[4] <= 1) {
          if (2 * b < FIT_N && Math.hypot(r[2], r[3]) <= irisMax) jCands.push([px, py]);
          tauMax = Math.max(tauMax, r[5]);
          rMin = Math.min(rMin, Math.hypot(r[0], r[1]));
        }
      }
    }
    if (c === M.GCH) greenSamples = count;
    const J = robustSunJacobian(M, seq, c, jCands, theta) || greenJ;
    if (c === M.GCH) greenJ = J;
    M.coefs.set(J || [0, 0, 0, 0], M.sunJBase + zoneIdx * M.SUN_J_FLOATS + c * 4);

    const ridge = 1e-6 * Math.max(count, 1);
    if (c !== M.GCH) {
      for (let i = 0; i < POLY_TERMS; i++) for (let o = 0; o < POLY_OUTPUTS; o++) Y[i][o] += ridge * M.coefs[greenBase + o * POLY_TERMS + i];
    }
    solveDegrees(A, Y, ridge, (d, Yd, nd) => {
      const base = ((zoneIdx * M.NCH + c) * FIT_DEGREES + (d - 1)) * FIT_STRIDE;
      for (let o = 0; o < POLY_OUTPUTS; o++) {
        for (let t = 0; t < nd; t++) M.coefs[base + o * POLY_TERMS + t] = Yd[t][o];
      }
      M.coefs[base + 105] = Math.log(Math.max(tauMax, 1e-12) * 1.25);   // upper clamp of log(tau)
    });
  }
  if (greenSamples < 8) return false;

  // [u0, u1, v0, v1] then [valid, minSensorRadius, brightness score, light angle]
  M.zones.set([u0, u1, v0, v1, 1, rMin === 1e9 ? 0 : rMin, score, theta], zoneIdx * 8);
  M.zoneFlux[zoneIdx] = flux;   // on-sensor flux
  return true;
}

// The box a of a zone holds another part of the traced region than the box b of the next zone: they differ a lot in size
// and a does not already cover b
function otherPart(a, b) {
  const area = box => (box[1] - box[0]) * (box[3] - box[2]);
  const u = (b[0] + b[1]) / 2, v = (b[2] + b[3]) / 2;
  if (u >= a[0] && u <= a[1] && v >= a[2] && v <= a[3]) return false;
  return area(a) > PART_AREA_RATIO * area(b) || area(b) > PART_AREA_RATIO * area(a);
}

// Pupil box search of one ghost over the regular zones, m * M.D_THETA. track[m] = { box } (a zone with valid rays) or null.
const zoneAngle = (M, m) => m * M.D_THETA;
function scanAngle(M, g, th, win, cell, near, allParts = false) {
  const irisMax = M.LENS[M.IRIS_IDX][3], irisR2 = irisMax * irisMax, roi2 = M.roi * M.roi;
  const strict = r => r && r[4] <= 1 && r[2] * r[2] + r[3] * r[3] <= irisR2 && r[0] * r[0] + r[1] * r[1] <= roi2;
  return scanPupilBox(M, M.GHOST_STEPS[g], Math.sin(th), Math.cos(th), strict, win, cell, near, allParts);
}

// Height z at which the ray launched at (u, 0) hits the front surface (the one of its rim if it misses)
function frontHeight(M, u, theta) {
  const R = M.LENS[0][0], dx = Math.sin(theta), dz = Math.cos(theta);
  const B = u * dx - R * dz, disc = B * B - u * u;
  if (disc < 0) return M.PUPIL_SAG;
  return (R > 0 ? -B - Math.sqrt(disc) : -B + Math.sqrt(disc)) * dz;
}

// Search ghost g at the light angle th around its box at the angle thPrev. box2 (optional): its box at a further angle th2,
// which gives the shift per angle; gap = (th - thPrev) / (thPrev - th2). allParts: see scanPupilBox.
function scanNear(M, g, th, box, thPrev, box2, th2, gap, allParts = false) {
  const cell = SEED_CELL_FRAC * Math.min(box[1] - box[0], box[3] - box[2]);
  // The rays through one point of the front surface, at height z, start z tan(theta) off to the side: by tens of mm per zone
  // near grazing incidence. So the boxes of the neighbours are first moved along with such a point: one at the rim, or if
  // nothing is found there, the one that the centre of the box hits.
  for (const height of [() => M.PUPIL_SAG, (b, t) => frontHeight(M, (b[0] + b[1]) / 2, t)]) {
    const slide = (b, t) => {
      const du = height(b, t) * (Math.tan(t) - Math.tan(th));
      return [b[0] + du, b[1] + du, b[2], b[3]];
    };
    const near = slide(box, thPrev), far = box2 ? slide(box2, th2) : null;
    for (const wide of [false, true]) {
      const found = scanAngle(M, g, th, seedWindow(near, far, gap, M.PUPIL_RADIUS, wide), cell, near, allParts);
      if (found) return found;
    }
  }
  return null;
}

// Search zone m of ghost g around the box of zone m - dir * gap
function scanSeeded(M, g, track, m, dir, gap) {
  const n = m - dir * gap, n2 = n - dir;
  if (!track[n]) return null;
  return scanNear(M, g, zoneAngle(M, m), track[n].box, zoneAngle(M, n), track[n2] && track[n2].box, zoneAngle(M, n2), gap);
}

// Ascending search of zones m0..m1-1, given the track of the zones below: around the boxes of the two zones before, or over
// the whole pupil when both are empty (a ghost not seen yet, or one that vanished and may come back at a larger angle; the
// two zones between leave room for its fade-out and its fade-in). Returns the entries of these zones.
function searchZones(M, g, below, m0, m1) {
  const track = below.slice();
  for (let m = m0; m < m1; m++) {
    const box = track[m - 1] || track[m - 2]
      ? scanSeeded(M, g, track, m, 1, 1) || scanSeeded(M, g, track, m, 1, 2)
      : scanAngle(M, g, zoneAngle(M, m), null, 0);
    track[m] = box ? { box } : null;
  }
  return track.slice(m0, m1);
}

// Descending search, which fills the holes the ascending one left
function fillZones(M, g, track) {
  for (let m = track.length - 2; m >= 0; m--) {
    const cur = track[m], next = track[m + 1];
    if (cur && !(next && otherPart(cur.box, next.box))) continue;
    const box = scanSeeded(M, g, track, m, -1, 1) || scanSeeded(M, g, track, m, -1, 2);
    // a zone that latched on to another part than the next one is searched again from that one
    if (box && !(cur && otherPart(box, next.box))) track[m] = { box };
  }
}

// The shader blends the source zone and the synthetic one at the same normalised pupil coordinate q, so the synthetic
// polynomial is the source one plus (ray(q, f) - ray(q, 0)) / f: exact (up to the source fit) a fraction f of the way, and
// moving on with the light up to where the ghost vanishes. ray(q, f) comes from the exact trace; only rays that are inside
// the ghost at the source zone count, as the outline mask closes from there.
function syntheticMotion(M, iS, iN, rayAt, f) {
  const N = 2 * FIT_N;
  const nodes = Array.from({ length: N }, (_, i) => Math.cos(Math.PI * (i + 0.5) / N));
  for (let c = 0; c < M.NCH; c++) {
    const A = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_TERMS));
    const Y = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_OUTPUTS));
    let count = 0;
    for (const qu of nodes) {
      const line = new Array(N);
      for (let b = 0; b < N; b++) {
        const qv = 2 * b >= N ? -nodes[N - 1 - b] : nodes[b];
        if (maskAtCPU(M, iS, qu, qv) > 1) continue;
        const pair = line[b] = 2 * b >= N && line[N - 1 - b] ? line[N - 1 - b].map(mirrorRay) : [rayAt(c, qu, qv, 0), rayAt(c, qu, qv, f)];
        const r0 = pair[0], r1 = pair[1];
        if (!r0 || !r1 || r0[5] <= 0 || r1[5] <= 0 || r1[4] > FIT_RHO_MAX) continue;
        const row = chebBasis2D(qu, qv);
        const vals = [0, 1, 2, 3].map(k => (r1[k] - r0[k]) / f);
        vals.push(Math.log(Math.max(r1[5], 1e-12) / Math.max(r0[5], 1e-12)) / f);
        for (let i = 0; i < POLY_TERMS; i++) {
          for (let j = 0; j < POLY_TERMS; j++) A[i][j] += row[i] * row[j];
          for (let o = 0; o < POLY_OUTPUTS; o++) Y[i][o] += row[i] * vals[o];
        }
        count++;
      }
    }
    if (!count) continue;
    solveDegrees(A, Y, 1e-4 * count, (d, Yd, nd) => {
      const base = ((iN * M.NCH + c) * FIT_DEGREES + (d - 1)) * FIT_STRIDE;
      for (let o = 0; o < POLY_OUTPUTS; o++) {
        for (let t = 0; t < nd; t++) M.coefs[base + o * POLY_TERMS + t] += Yd[t][o];
      }
    });
  }
}

// Zone iN (light angle thN) of ghost g, just outside its range of angles, synthesised from the last zone iS inside it (see
// END_BISECT_STEPS): the fit follows the rays of the source zone on towards the new light angle (see syntheticMotion) and the
// outline mask closes where they really leave the ghost. iP: the zone before iS, or -1.
function makeSyntheticZone(M, g, iN, thN, iS, iP) {
  const zS = M.zones.subarray(iS * 8, iS * 8 + 8), zP = M.zones.subarray(iP * 8, iP * 8 + 8);
  const havePrev = iP >= 0, thS = zS[7];

  // pupil box: linear extrapolation unless the neighbour differs too much to trust
  const box = [0, 1, 2, 3].map(k => zS[k]);
  let extrapolate = false;
  if (havePrev) {
    const wS = zS[1] - zS[0], hS = zS[3] - zS[2], wP = zP[1] - zP[0], hP = zP[3] - zP[2];
    extrapolate = wP > 0.5 * wS && wP < 2 * wS && hP > 0.5 * hS && hP < 2 * hS;
    const ahead = (thN - thS) / (thS - zP[7]);
    if (extrapolate) for (let k = 0; k < 4; k++) box[k] = zS[k] + ahead * (zS[k] - zP[k]);
    if (box[1] - box[0] < 0.5 * (zS[1] - zS[0]) || box[3] - box[2] < 0.5 * (zS[3] - zS[2])) {
      extrapolate = false;
      for (let k = 0; k < 4; k++) box[k] = zS[k];
    }
  }
  M.zones.set([...box, 1, zS[5], 0, thN], iN * 8);
  M.zoneFlux[iN] = 0;

  // polynomial fits and log(tau) clamps start as the source zone's; the motion of the rays is added below
  const per = M.NCH * FIT_DEGREES * FIT_STRIDE;
  M.coefs.copyWithin(iN * per, iS * per, (iS + 1) * per);
  // sun blur Jacobians copied
  const jS = M.sunJBase + iS * M.SUN_J_FLOATS, jN = M.sunJBase + iN * M.SUN_J_FLOATS;
  for (let k = 0; k < M.SUN_J_FLOATS; k++) M.coefs[jN + k] = M.coefs[jS + k];
  // Outline mask: every node that is inside the ghost at zone `src` is closed at the fraction of the step where its ray
  // really leaves the ghost (bisection on the exact trace, the pupil box following the extrapolation above); the mask of
  // the new zone is set so that the interpolated mask reaches 1 exactly there. Nodes outside stay outside.
  const mS = M.maskBase + iS * MASK_N * MASK_N, mN = M.maskBase + iN * MASK_N * MASK_N;
  const seq = M.GHOST_STEPS[g], roi = M.roi;
  // the ray at normalised pupil coordinate (qu, qv) a fraction f of the way to the new zone, the box moving along
  const rayAt = (ch, qu, qv, f) => {
    const th = thS + f * (thN - thS);
    const [u0, u1, v0, v1] = [0, 1, 2, 3].map(k => zS[k] + f * (box[k] - zS[k]));
    return traceCPU(M, seq, ch, (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * qu, (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * qv,
      Math.sin(th), 0, Math.cos(th));
  };
  let lastExit = 0;   // how far (fraction of the step) the longest-living ray stays in the ghost
  const rhoAt = (i, j, f) => {
    const r = rayAt(M.GCH, i * 2 / (MASK_N - 1) - 1, j * 2 / (MASK_N - 1) - 1, f);
    return r ? Math.max(r[4], Math.hypot(r[0], r[1]) / roi) : MASK_RHO_CAP;
  };
  for (let j = 0; j < MASK_N; j++) {
    for (let i = 0; i < MASK_N; i++) {
      if (2 * j >= MASK_N) { M.coefs[mN + j * MASK_N + i] = M.coefs[mN + (MASK_N - 1 - j) * MASK_N + i]; continue; }
      const rho0 = M.coefs[mS + j * MASK_N + i];
      let value;
      if (rho0 >= 1) {
        value = rho0 + 1;
      } else {
        let lo = 0, hi = 1;
        if (rhoAt(i, j, 1) <= 1) lo = 1;
        else for (let it = 0; it < END_BISECT_STEPS; it++) {
          const mid = (lo + hi) / 2;
          if (rhoAt(i, j, mid) <= 1) lo = mid; else hi = mid;
        }
        lastExit = Math.max(lastExit, lo);
        const fq = Math.max(lo, END_MIN_FRACTION);
        value = Math.min(rho0 + SYN_MASK_MAX_RAISE, rho0 + (1 - rho0) / fq + 1e-3);
      }
      M.coefs[mN + j * MASK_N + i] = value;
    }
  }
  syntheticMotion(M, iS, iN, rayAt, Math.max(SYN_MIN_FRACTION, SYN_FIT_FRACTION * lastExit));
}

// ---- Fit jobs --------------------------------------------------------------------
// The ghosts are independent of each other, so the fit is cut into jobs of one ghost that can run anywhere (fitPool.js runs
// them in workers). A job sees the lens-related part of the model (fitJobModel) and plain data, and returns plain data.
const FIT_JOB_FIELDS = ['LENS', 'IRIS_IDX', 'PUPIL_RADIUS', 'PUPIL_SAG', 'Z_POS', 'Z_SENSOR', 'IOR', 'coatLambda0', 'GHOST_STEPS',
  'NCH', 'CH', 'GCH', 'SUN_J_FLOATS', 'coatMode', 'coatLUT', 'roi', 'D_THETA'];
const fitJobModel = M => Object.fromEntries(FIT_JOB_FIELDS.map(k => [k, M[k]]));

// job: { kind: 'search', g, track, m0, m1 } -> the track entries of zones m0..m1-1
//      { kind: 'fit', g, track } -> { count, score, zones, zoneFlux, coefs }: the fit data of the ghost in `count` zones
function runFitJob(M, job) {
  return job.kind === 'search' ? searchZones(M, job.g, job.track, job.m0, job.m1) : fitGhost(M, job.g, job.track);
}

// Sizes the fit storage of a model with NUM_GHOSTS ghosts and NUM_ZONES zones
function allocateFit(M) {
  const nGZ = M.NUM_GHOSTS * M.NUM_ZONES;
  M.zones = new Float32Array(nGZ * 8);
  M.zoneFlux = new Float32Array(nGZ);
  M.maskBase = nGZ * M.NCH * FIT_DEGREES * FIT_STRIDE;
  M.sunJBase = M.maskBase + nGZ * MASK_N * MASK_N;
  M.coefs = new Float32Array(M.sunJBase + nGZ * M.SUN_J_FLOATS);
}

// Copies the fit data of zone a of the model A to zone b of B
function copyZone(A, a, B, b) {
  B.zones.set(A.zones.subarray(a * 8, a * 8 + 8), b * 8);
  B.zoneFlux[b] = A.zoneFlux[a];
  const nFit = A.NCH * FIT_DEGREES * FIT_STRIDE, nMask = MASK_N * MASK_N, nJ = A.SUN_J_FLOATS;
  B.coefs.set(A.coefs.subarray(a * nFit, (a + 1) * nFit), b * nFit);
  B.coefs.set(A.coefs.subarray(A.maskBase + a * nMask, A.maskBase + (a + 1) * nMask), B.maskBase + b * nMask);
  B.coefs.set(A.coefs.subarray(A.sunJBase + a * nJ, A.sunJBase + (a + 1) * nJ), B.sunJBase + b * nJ);
}

// Coarse description of the image of a ghost (green, on the visible part of the sensor) from samples over its pupil box:
// at(qu, qv) -> [sensor x, y, aperture x, y, rho, tau] or null. Returns { flux, cx, sx, sy }: centre and spread in mm.
function imageMoments(M, box, at) {
  const irisR2 = M.LENS[M.IRIS_IDX][3] ** 2, visR2 = VIS_RADIUS_MM * VIS_RADIUS_MM, N = REFINE_TEST_N;
  let w = 0, x = 0, xx = 0, yy = 0;
  for (let j = 0; j < N / 2; j++) {   // the other half is its mirror image
    for (let i = 0; i < N; i++) {
      const r = at((2 * i + 1) / N - 1, (2 * j + 1) / N - 1);
      if (!r || r[4] > 1 || r[2] * r[2] + r[3] * r[3] > irisR2 || r[0] * r[0] + r[1] * r[1] > visR2) continue;
      w += r[5]; x += r[5] * r[0]; xx += r[5] * r[0] * r[0]; yy += r[5] * r[1] * r[1];
    }
  }
  if (!(w > 0)) return { flux: 0, cx: 0, sx: 0, sy: 0 };
  const cx = x / w;
  return { flux: w * 2 * (box[1] - box[0]) * (box[3] - box[2]) / (N * N), cx, sx: Math.sqrt(Math.max(0, xx / w - cx * cx)), sy: Math.sqrt(yy / w) };
}

// The image the shader draws between the zones a and b, a fraction f of the way (f = 0: zone a itself)
function blendMoments(M, a, b, f) {
  const box = [0, 1, 2, 3].map(k => M.zones[a * 8 + k] * (1 - f) + M.zones[b * 8 + k] * f);
  const part = [[a, 1 - f], [b, f]].filter(p => p[1] > 0);
  return imageMoments(M, box, (qu, qv) => {
    const out = [0, 0, 0, 0, 0, 0];
    for (const [z, w] of part) out[4] += w * maskAtCPU(M, z, qu, qv);
    if (out[4] > 1) return null;
    const basis = chebBasis2D(qu, qv);
    for (const [z, w] of part) {
      const base = ((z * M.NCH + M.GCH) * FIT_DEGREES + FIT_DEGREES - 1) * FIT_STRIDE, c = M.coefs;
      for (let o = 0; o < POLY_OUTPUTS; o++) {
        let sum = 0;
        for (let t = 0; t < POLY_TERMS; t++) sum += c[base + o * POLY_TERMS + t] * basis[t];
        if (o < 4) out[o] += w * sum; else out[5] += w * Math.exp(Math.min(sum, c[base + 105]));
      }
    }
    return out;
  });
}

// How different two images of a ghost look: the flux that is missing, too much or in the wrong place
function momentError(p, q) {
  const size = q.sx + q.sy + REFINE_BLUR_MM;
  return Math.abs(p.flux - q.flux) + Math.min(p.flux, q.flux) * Math.min(1, (Math.abs(p.cx - q.cx) + Math.abs(p.sx - q.sx) + Math.abs(p.sy - q.sy)) / size);
}

// Fits ghost g. The regular zones are too far apart where a ghost changes quickly, mostly close to the angle where it vanishes:
// within a degree its pupil region can slide by many mm, or join another one and grow several times over. So every ghost has
// zones at angles of its own: the regular ones that it is visible in, one right at each end of its range of angles, and further
// ones wherever the blend of two neighbours differs too much from the exact trace.
function fitGhost(M, g, found) {
  const track = found.slice(), D = M.D_THETA;
  fillZones(M, g, track);
  const one = Object.assign({}, M, { NUM_GHOSTS: 1, NUM_ZONES: track.length + REFINE_MAX_ZONES + 2 * JOIN_MAX_ZONES + 8 });
  allocateFit(one);
  let used = 0;
  const free = [];
  // a zone inside the ghost's range, or null if it has too few usable rays
  const fitted = (th, box) => {
    const slot = free.length ? free.pop() : used++;
    if (fitZone(one, g, slot, th, box)) return { th, box, slot };
    free.push(slot);
    return null;
  };
  // zones in ascending order; one without a box is empty
  let nodes = track.map((t, m) => (t && fitted(m * D, t.box)) || { th: m * D, box: null });
  let score = 0;   // over the regular zones only: the short flashes between them should not decide which ghosts are kept
  nodes.forEach(n => { if (n.box) score = Math.max(score, one.zones[n.slot * 8 + 6]); });

  // the ends of the range: the last angle with rays and an empty zone right behind it
  const ends = [];
  nodes.forEach((a, i) => {
    if (!a.box) return;
    for (const dir of [1, -1]) {
      const b = nodes[i + dir], before = nodes[i - dir];
      if (!b || b.box) continue;
      let lo = a, hi = b.th, prev = before && before.box ? before : null;
      const hits = [];
      while (Math.abs(hi - lo.th) > REFINE_END_STEP) {
        const th = (lo.th + hi) / 2;
        const box = scanNear(M, g, th, lo.box, lo.th, prev && prev.box, prev && prev.th, prev ? (th - lo.th) / (lo.th - prev.th) : 1);
        if (box) { prev = lo; lo = { th, box }; hits.push(lo); } else hi = th;
      }
      for (let last = null; hits.length && !last;) {
        const h = hits.pop();
        last = fitted(h.th, h.box);
        if (last) ends.push(last); else hi = h.th;
      }
      ends.push({ th: hi, box: null });
    }
  });
  nodes = nodes.concat(ends).sort((p, q) => p.th - q.th);

  // split the interval with the largest error until all are good
  let peak = 0;
  nodes.forEach(n => { if (n.box) peak = Math.max(peak, one.zoneFlux[n.slot]); });
  const exactMoments = (th, box) => imageMoments(M, box, (qu, qv) => traceCPU(M, M.GHOST_STEPS[g], M.GCH,
    (box[0] + box[1] + (box[1] - box[0]) * qu) / 2, (box[2] + box[3] + (box[3] - box[2]) * qv) / 2, Math.sin(th), 0, Math.cos(th)));
  const zoneMoments = n => blendMoments(one, n.slot, n.slot, 0);
  const test = (a, b) => {
    if (!a.box || !b.box || b.th - a.th < 2 * REFINE_MIN_STEP) return null;
    if (Math.max(one.zoneFlux[a.slot], one.zoneFlux[b.slot]) <= REFINE_TOL * peak) return null;
    const th = (a.th + b.th) / 2, joint = !!(a.joint || b.joint);
    const box = scanNear(M, g, th, a.box, a.th, b.box, b.th, -0.5, joint) || scanNear(M, g, th, b.box, b.th, a.box, a.th, -0.5, joint);
    if (!box) return null;
    const exact = exactMoments(th, box);
    const error = momentError(blendMoments(one, a.slot, b.slot, 0.5), exact);
    return error > REFINE_TOL * peak ? { a, b, th, box, exact, error, joint } : null;
  };
  let added = 0;
  const refine = pairs => {
    const queue = [];
    const consider = (a, b) => { const t = test(a, b); if (t) queue.push(t); };
    pairs.forEach(([a, b]) => consider(a, b));
    while (queue.length && added < REFINE_MAX_ZONES) {
      queue.sort((p, q) => p.error - q.error);
      const t = queue.pop(), node = fitted(t.th, t.box);
      if (!node) continue;
      if (momentError(zoneMoments(node), t.exact) > REFINE_GAIN * t.error) {   // a zone here does not help
        free.push(node.slot);
        continue;
      }
      node.joint = t.joint;
      added++;
      peak = Math.max(peak, one.zoneFlux[node.slot]);
      nodes.splice(nodes.indexOf(t.b), 0, node);
      consider(t.a, node);
      consider(node, t.b);
    }
  };
  refine(nodes.slice(1).map((b, i) => [nodes[i], b]));

  // Where two parts of the pupil region join, the box jumps from one part to both. The second part appears earlier, though,
  // as a separate piece that a box around one part leaves out. So the zones before the jump get a box around both parts, as
  // far out as that comes closer to the exact image. There, one more zone with the box of the single part at the same angle
  // makes the shader switch from one kind of box to the other instead of blending them.
  const width = n => n.box[1] - n.box[0];
  for (const dir of [-1, 1]) {
    for (const big of nodes.slice()) {
      let i = nodes.indexOf(big) + dir, small = nodes[i];
      if (!big.box || !small || !small.box || width(big) < JOIN_WIDTH_RATIO * width(small) || Math.abs(big.th - small.th) > JOIN_MAX_GAP) continue;
      if (one.zoneFlux[big.slot] <= REFINE_TOL * peak) continue;
      let from = big;
      const both = (th, plain) => {   // the zone around both parts at th if it is better than `plain`
        const box = scanNear(M, g, th, from.box, from.th, null, 0, 1, true);
        if (!box) return null;
        const exact = exactMoments(th, box), before = momentError(zoneMoments(plain), exact);
        if (before <= REFINE_TOL * peak) return null;
        const node = fitted(th, box);
        if (!node) return null;
        if (momentError(zoneMoments(node), exact) > REFINE_GAIN * before) { free.push(node.slot); return null; }
        node.joint = true;
        return node;
      };
      const chain = [big];
      let plain = small;
      for (; small && small.box; small = nodes[i += dir]) {
        const node = both(small.th, small);
        if (!node) break;
        nodes[i] = node;
        if (plain !== small) free.push(plain.slot);
        plain = small;       // keeps its slot: the switch needs it if this is the last one
        chain.push(from = node);
      }
      if (chain.length === 1) continue;
      // locate where the second part appears, between the last zone with both and the next one
      let stop = small && small.box ? small : null;
      while (stop && Math.abs(from.th - stop.th) > REFINE_END_STEP && chain.length < JOIN_MAX_ZONES) {
        const th = (from.th + stop.th) / 2;
        const box = scanNear(M, g, th, stop.box, stop.th, null, 0, 1);
        const single = box && fitted(th, box);
        if (!single) break;
        const node = both(th, single);
        if (!node) { free.push(single.slot); stop = { th, box }; continue; }
        free.push(plain.slot);
        plain = single;
        nodes.splice(nodes.indexOf(from) + (dir > 0 ? 1 : 0), 0, node);
        chain.push(from = node);
      }
      nodes.splice(nodes.indexOf(from) + (dir > 0 ? 1 : 0), 0, plain);
      const pairs = chain.slice(1).map((n, k) => (dir > 0 ? [chain[k], n] : [n, chain[k]]));
      const outer = nodes[nodes.indexOf(plain) + dir];
      if (outer) pairs.push(dir > 0 ? [plain, outer] : [outer, plain]);
      refine(pairs);
    }
  }

  // the empty zones next to the range fade the ghost out; the others are only kept between two ranges
  const real = nodes.filter(n => n.box);
  if (!real.length) return { count: 0, score: 0, zones: null, zoneFlux: null, coefs: null };
  const at = i => nodes[i] && nodes[i].box ? nodes[i] : null;
  const fades = [];
  nodes.forEach((n, i) => {
    if (n.box) return;
    const src = at(i - 1) || at(i + 1);
    if (!src) return;
    const before = src === at(i - 1) ? at(i - 2) : at(i + 2);
    n.slot = free.length ? free.pop() : used++;
    makeSyntheticZone(one, g, n.slot, n.th, src.slot, before ? before.slot : -1);
    fades.push(n);
  });
  nodes = nodes.filter((n, i) => n.box || fades.includes(n) || (n.th > real[0].th && n.th < real[real.length - 1].th));
  const out = Object.assign({}, one, { NUM_ZONES: nodes.length });
  allocateFit(out);
  nodes.forEach((n, i) => { if (n.slot >= 0) copyZone(one, n.slot, out, i); else out.zones[i * 8 + 7] = n.th; });
  return { count: nodes.length, score, zones: out.zones, zoneFlux: out.zoneFlux, coefs: out.coefs };
}

// Puts the fits of all ghosts into the model. Every ghost gets the same number of zones; the spare ones at the end are
// invalid and repeat the last angle.
function storeGhostFits(M, fits) {
  M.NUM_ZONES = Math.max(2, ...fits.map(f => f.count));
  allocateFit(M);
  fits.forEach((f, g) => {
    if (!f.count) return;
    const src = { ...f, NCH: M.NCH, SUN_J_FLOATS: M.SUN_J_FLOATS, maskBase: f.count * M.NCH * FIT_DEGREES * FIT_STRIDE };
    src.sunJBase = src.maskBase + f.count * MASK_N * MASK_N;
    for (let m = 0; m < f.count; m++) copyZone(src, m, M, g * M.NUM_ZONES + m);
    for (let m = f.count; m < M.NUM_ZONES; m++) M.zones[(g * M.NUM_ZONES + m) * 8 + 7] = f.zones[f.count * 8 - 1];
  });
  M.ranking = fits.map((f, g) => ({ g, score: f.score })).filter(r => r.score > 0).sort((a, b) => b.score - a.score);
}

// Lets the page draw and react. (A message, not a timer: browsers slow the timers of a hidden tab down to one per second.)
const yieldToPage = () => new Promise(resolve => {
  const { port1, port2 } = new MessageChannel();
  port1.onmessage = () => { port1.close(); resolve(); };
  port2.postMessage(0);
});

// Runs jobs on this thread: runner(model, jobs, onDone) calls onDone(result, index) for each one, in any order
async function runFitJobsHere(jobModel, jobs, onDone) {
  let last = -Infinity;
  for (let i = 0; i < jobs.length; i++) {
    if (performance.now() - last > 40) {
      await yieldToPage();
      last = performance.now();
    }
    onDone(runFitJob(jobModel, jobs[i]), i);
  }
}

// opts.roi: sensor radius (mm) that must be covered, normally the half diagonal of the displayed image
// opts.zones: { auto, maxDeg, count } (automatic zone range, or a maximum angle and a number of zones)
// opts.runJobs: where the jobs run (default: runFitJobsHere)
// onProgress(done, total, what): what = 'zone' while the zones are searched, then 'ghost'
async function fitGhostPolynomials(M, onProgress, opts = {}) {
  const t0 = performance.now();
  const runJobs = opts.runJobs || runFitJobsHere;
  M.roi = Math.max(MIN_ROI_MM, (opts.roi || 0) * ROI_PER_IMAGE_RADIUS);
  const zs = opts.zones || {};
  const auto = zs.auto !== false;
  let nZcap;
  if (auto) {
    M.D_THETA = AUTO_ZONE_STEP;
    nZcap = Math.round(AUTO_ZONE_CAP / AUTO_ZONE_STEP) + 1;
  } else {
    nZcap = Math.max(2, Math.min(MAX_ZONES, Math.round(zs.count || DEFAULT_NUM_ZONES)));
    const maxDeg = Math.max(1, Math.min(MAX_ZONE_DEG, +zs.maxDeg || DEFAULT_MAX_ZONE_DEG));
    M.D_THETA = maxDeg * Math.PI / 180 / (nZcap - 1);
  }
  M.zoneAuto = auto;

  const jobModel = fitJobModel(M), NG = M.NUM_GHOSTS;
  const tracks = Array.from({ length: NG }, () => []);

  // Zone search, a block of zones at a time. Automatic zones end after two zones without any ghost reaching the sensor
  // (these only hold fade-outs), which takes all ghosts to tell.
  let nZ = 0;
  for (let ended = false; !ended && nZ < nZcap;) {
    const m0 = nZ, m1 = Math.min(nZcap, m0 + SEARCH_BLOCK);
    let done = 0;
    await runJobs(jobModel, tracks.map((track, g) => ({ kind: 'search', g, track, m0, m1 })), (entries, g) => {
      tracks[g] = tracks[g].concat(entries);
      onProgress(m0 + Math.ceil((m1 - m0) * ++done / NG), nZcap, 'zone');
    });
    const empty = m => tracks.every(track => !track[m]);
    for (nZ = m0; nZ < m1 && !ended;) {
      nZ++;
      ended = auto && nZ > 2 && empty(nZ - 1) && empty(nZ - 2);
    }
  }
  M.BASE_ZONES = nZ;   // the regular ones
  M.MAX_ZONE_ANGLE = M.D_THETA * (nZ - 1);

  const fits = [];
  let done = 0;
  await runJobs(jobModel, tracks.map((track, g) => ({ kind: 'fit', g, track: track.slice(0, nZ) })), (fit, g) => {
    fits[g] = fit;
    onProgress(++done, NG, 'ghost');
  });
  storeGhostFits(M, fits);
  M.fitMs = performance.now() - t0;
}

// ---- Ghost culling by brightness ------------------------------------------------
// M.ranking = [{ g, score }], brightest first. Score of a ghost = the highest brightness score over the regular light angles
// (fully open iris). Ghosts that never reach the sensor ROI get no score and are dropped.

// Render model holding only the brightest `keepFraction` of the ghosts, brightest first.
// The returned object shares everything lens-related with the full model M, but has its own
// (re-indexed) ghost tables, so only those ghosts are uploaded to the GPU.
function subsetGhosts(M, keepFraction) {
  const ranking = M.ranking;
  const count = ranking.length ? Math.min(ranking.length, Math.max(1, Math.ceil(keepFraction * ranking.length - 1e-9))) : 0;
  const kept = ranking.slice(0, count);

  const NZ = M.NUM_ZONES;
  const fitPerGhost = NZ * M.NCH * FIT_DEGREES * FIT_STRIDE;
  const maskPerGhost = NZ * MASK_N * MASK_N;
  const jPerGhost = NZ * M.SUN_J_FLOATS;
  const zones = new Float32Array(count * NZ * 8), zoneFlux = new Float32Array(count * NZ);
  const coefs = new Float32Array(count * (fitPerGhost + maskPerGhost + jPerGhost));
  const maskBase = count * fitPerGhost;
  const sunJBase = maskBase + count * maskPerGhost;
  kept.forEach(({ g }, k) => {
    zones.set(M.zones.subarray(g * NZ * 8, (g + 1) * NZ * 8), k * NZ * 8);
    zoneFlux.set(M.zoneFlux.subarray(g * NZ, (g + 1) * NZ), k * NZ);
    coefs.set(M.coefs.subarray(g * fitPerGhost, (g + 1) * fitPerGhost), k * fitPerGhost);
    coefs.set(M.coefs.subarray(M.maskBase + g * maskPerGhost, M.maskBase + (g + 1) * maskPerGhost), maskBase + k * maskPerGhost);
    coefs.set(M.coefs.subarray(M.sunJBase + g * jPerGhost, M.sunJBase + (g + 1) * jPerGhost), sunJBase + k * jPerGhost);
  });
  return Object.assign({}, M, {
    ghosts: kept.map(({ g }) => M.ghosts[g]),
    GHOST_STEPS: kept.map(({ g }) => M.GHOST_STEPS[g]),
    ghostScore: kept.map(k => k.score),
    NUM_GHOSTS: count, zones, zoneFlux, coefs, maskBase, sunJBase,
    TOTAL_GHOSTS: M.NUM_GHOSTS, FIT_GHOSTS: ranking.length,
  });
}

// ---- Footprint of a ghost on the sensor (sample budget of the splatter) ------------
const FOOT_GRID = 13;

// Linear size (mm) of the image of one zone's ghost (green channel, polynomial degree deg: sqrt of the area
// swept by the pupil map, folds counted with their multiplicity) and of the sun's image per radian of sun
// radius. Evaluated lazily per zone and cached on the model. Returns [sizeMm, sunMmPerRad].
function zoneFootprint(M, zone, deg) {
  let cache = M._foot;
  if (!cache || cache.deg !== deg) cache = M._foot = { deg, size: new Float32Array(M.zones.length / 8).fill(-1), sun: new Float32Array(M.zones.length / 8) };
  if (cache.size[zone] >= 0) return [cache.size[zone], cache.sun[zone]];

  const N = FOOT_GRID, dq = 2 / (N - 1), c = M.coefs;
  const base = ((zone * M.NCH + M.GCH) * FIT_DEGREES + (deg - 1)) * FIT_STRIDE;
  let sum = 0;
  if (M.zones[zone * 8 + 4]) {
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const qx = -1 + i * dq, qy = -1 + j * dq;
        if (maskAtCPU(M, zone, qx, qy) > 1) continue;
        // Chebyshev T_i(q) and T_i'(q)
        const T = [1, qx], U = [0, 1], V = [1, qy], W = [0, 1];
        for (let k = 2; k <= deg; k++) {
          T.push(2 * qx * T[k - 1] - T[k - 2]); U.push(2 * T[k - 1] + 2 * qx * U[k - 1] - U[k - 2]);
          V.push(2 * qy * V[k - 1] - V[k - 2]); W.push(2 * V[k - 1] + 2 * qy * W[k - 1] - W[k - 2]);
        }
        let xx = 0, xy = 0, yx = 0, yy = 0, n = 0;
        for (let D = 0; D <= deg; D++) {
          for (let b = 0; b <= D; b++, n++) {
            const a = D - b, c0 = c[base + n], c1 = c[base + POLY_TERMS + n];
            xx += c0 * U[a] * V[b]; xy += c0 * T[a] * W[b]; yx += c1 * U[a] * V[b]; yy += c1 * T[a] * W[b];
          }
        }
        sum += Math.abs(xx * yy - xy * yx);
      }
    }
  }
  const j = M.sunJBase + zone * M.SUN_J_FLOATS + 4 * M.GCH;   // green blur Jacobian, mm per unit sun offset
  cache.size[zone] = Math.sqrt(sum * dq * dq);
  cache.sun[zone] = Math.sqrt(Math.abs(c[j] * c[j + 3] - c[j + 1] * c[j + 2]));
  return [cache.size[zone], cache.sun[zone]];
}

// Bilinear outline mask of a zone at q (same lookup as evalMask in shaders.js)
function maskAtCPU(M, zone, qx, qy) {
  const u = Math.min(Math.max(qx * 0.5 + 0.5, 0), 1) * (MASK_N - 1), v = Math.min(Math.max(qy * 0.5 + 0.5, 0), 1) * (MASK_N - 1);
  const i0 = Math.min(Math.floor(u), MASK_N - 2), j0 = Math.min(Math.floor(v), MASK_N - 2);
  const fx = u - i0, fy = v - j0;
  const b = M.maskBase + zone * MASK_N * MASK_N + j0 * MASK_N + i0, c = M.coefs;
  return (c[b] * (1 - fx) + c[b + 1] * fx) * (1 - fy) + (c[b + MASK_N] * (1 - fx) + c[b + MASK_N + 1] * fx) * fy;
}

// The zones around the light angle theta of ghost g (same lookup as lookupZones in shaders.js): [index of the lower one within the
// ghost, blend], or null outside its range
function zoneInterval(M, g, theta) {
  const NZ = M.NUM_ZONES, at = m => M.zones[(g * NZ + m) * 8 + 7];
  if (theta < at(0) || theta >= at(NZ - 1)) return null;
  let lo = 0, hi = NZ - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (at(mid) <= theta) lo = mid; else hi = mid;
  }
  return [lo, (theta - at(lo)) / (at(hi) - at(lo))];
}

// Expected number of pixels (pitch pxPerMm) a ghost covers for the light direction L, and its flux (the sum of
// its image, fully open iris): the image of its pupil plus the blur of the sun disk (radius sunRad rad) around
// it, interpolated between the two zones of L. Returns [pixels, flux].
function ghostFootprint(M, g, L, sunRad, deg, pxPerMm) {
  const NZ = M.NUM_ZONES;
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const found = zoneInterval(M, g, theta);
  if (!found) return [0, 0];
  const f = found[1], z0 = g * NZ + found[0];
  const [s0, b0] = zoneFootprint(M, z0, deg), [s1, b1] = zoneFootprint(M, z0 + 1, deg);
  const size = s0 + (s1 - s0) * f, blur = b0 + (b1 - b0) * f;
  const len = (size + 2 * blur * sunRad) * pxPerMm;
  return [len * len, M.zoneFlux[z0] + (M.zoneFlux[z0 + 1] - M.zoneFlux[z0]) * f];
}

// ---- Ghost culling for the current light direction -----------------------------
// Ghosts that cannot reach the image for the current light direction (no valid pupil
// region, footprint entirely outside the sensor, or - with minScore > 0 - too dim to be
// visible) are dropped. The test spans all zone pairs the jittered light can touch.
function activeGhosts(M, L, jitterRad, sensorRadiusMm, iso, minScore = 0) {
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const out = [];
  const NZ = M.NUM_ZONES;
  const first = iso >= 0 ? iso : 0, last = iso >= 0 ? iso : M.NUM_GHOSTS - 1;

  for (let g = first; g <= last && g < M.NUM_GHOSTS; g++) {
    for (let m = 0; m + 1 < NZ; m++) {
      const z0 = (g * NZ + m) * 8, z1 = z0 + 8;
      if (M.zones[z0 + 7] > theta + jitterRad || M.zones[z1 + 7] <= theta - jitterRad) continue;
      if (!M.zones[z0 + 4] || !M.zones[z1 + 4]) continue;
      const rMin = 0.9 * Math.min(M.zones[z0 + 5], M.zones[z1 + 5]) - 1;
      if (rMin > sensorRadiusMm) continue;
      if (iso < 0 && Math.max(M.zones[z0 + 6], M.zones[z1 + 6]) < minScore) continue;
      out.push(g);
      break;
    }
  }
  return new Uint32Array(out);
}