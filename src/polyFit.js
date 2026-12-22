// ---- CPU ray tracer (fitting only; mirrors trace() in the compute shader) ---
// Returns [sensorX, sensorY, apertureX, apertureY, rho, tau] or null on failure.
function traceCPU(M, seq, ch, px, py, dx, dy, dz) {
  const { LENS, IOR, IRIS_IDX, Z_POS, Z_SENSOR, coatMode } = M;
  let ox = px, oy = py, oz = 0;
  let tau = 1, rho = 0, ax = 0, ay = 0;

  for (const packed of seq) {
    const k = packed & 255;
    const mode = packed >> 8;

    if (k === IRIS_IDX) {
      const t = (Z_POS[k] - oz) / dz;
      ox += t * dx; oy += t * dy; oz += t * dz;
      ax = ox; ay = oy;
      continue;
    }

    const R = LENS[k][0];
    const cz = Z_POS[k] + R;
    const ocz = oz - cz;
    const B = ox * dx + oy * dy + ocz * dz;
    const C = ox * ox + oy * oy + ocz * ocz - R * R;
    const disc = B * B - C;
    if (disc < 0) return null;

    const t = -B - Math.sign(R) * Math.sign(dz) * Math.sqrt(disc);
    ox += t * dx; oy += t * dy; oz += t * dz;

    let nx = ox, ny = oy, nz = oz - cz;
    const nLen = Math.hypot(nx, ny, nz);
    nx /= nLen; ny /= nLen; nz /= nLen;
    if (nx * dx + ny * dy + nz * dz > 0) { nx = -nx; ny = -ny; nz = -nz; }

    rho = Math.max(rho, (ox * ox + oy * oy) / (LENS[k][3] ** 2));

    const nBefore = k ? IOR[ch][k - 1] : 1;
    const nAfter = IOR[ch][k];
    const n1 = (mode & 1) ? nAfter : nBefore;
    const n2 = (mode & 1) ? nBefore : nAfter;

    const eta = n1 / n2;
    const cosI = -(nx * dx + ny * dy + nz * dz);
    const sin2T = eta * eta * (1 - cosI * cosI);
    let Rf = 1, cosT = 0;
    if (sin2T < 1) {
      cosT = Math.sqrt(1 - sin2T);
      const rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
      const rp = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
      Rf = 0.5 * (rs * rs + rp * rp) * COAT_FLAT;
    }

    if (mode & 2) {
      if (coatMode === 1) {
        const nBeforeG = k ? IOR[M.GCH][k - 1] : 1;
        const nCoat = Math.max(Math.sqrt(nBeforeG * IOR[M.GCH][k]), COAT_MIN_INDEX);
        const d1 = M.coatLambda0[k] / (4 * nCoat);
        Rf = coatedReflectance(cosI, M.CH.wl[ch], d1, n1, nCoat, n2);
      } else if (coatMode === COAT_MULTI) {
        Rf = coatLUTReflectance(M.coatLUT, coatLutFloats(M.NCH), k, mode & 1, cosI, ch);
      }
      tau *= Rf;
      dx += 2 * cosI * nx; dy += 2 * cosI * ny; dz += 2 * cosI * nz;
    } else {
      if (sin2T >= 1) return null;
      if (coatMode === 0) tau *= 1 - Rf;
      const factor = eta * cosI - cosT;
      dx = eta * dx + factor * nx; dy = eta * dy + factor * ny; dz = eta * dz + factor * nz;
    }
  }

  const tSensor = (Z_SENSOR - oz) / dz;
  return [ox + tSensor * dx, oy + tSensor * dy, ax, ay, rho, tau];
}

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
// visible part of the sensor. Gaps from vignetting alone do not count: the mapping is continuous across them.
function scanPupilBox(M, seq, dx, dz, isValid, win = null, maxCell = 0, near = null) {
  const [pu0, pu1, pv0, pv1] = pupilRegion(M, dx, dz);
  const R = M.PUPIL_RADIUS;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, n = 0;

  // cells of sx x sy (sized per axis: a ghost's region can be a crescent far narrower than it is tall)
  const scan = (xa, xb, ya, yb, sx, sy) => {
    const nx = Math.max(1, Math.min(96, Math.ceil((xb - xa) / sx - 1e-9)));
    const ny = Math.max(1, Math.min(96, Math.ceil((yb - ya) / sy - 1e-9)));
    const cx = (xb - xa) / nx, cy = (yb - ya) / ny;
    const hits = new Array(nx * ny).fill(null);
    for (let a = 0; a < nx; a++) {
      for (let b = 0; b < ny; b++) {
        const u = xa + (a + 0.5) * cx, v = ya + (b + 0.5) * cy;
        const r = traceCPU(M, seq, M.GCH, u, v, dx, 0, dz);
        if (r) hits[a * ny + b] = { u, v, valid: isValid(r), seen: Math.hypot(r[0], r[1]) <= VIS_RADIUS_MM };
      }
    }
    for (const { u, v } of choosePart(hits, nx, ny, near)) {
      n++;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u);
      v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
  };
  // scan a window and, while the part runs into one of its sides, widen that side (or the box would be cut off)
  const scanWhole = (xa, xb, ya, yb, sx, sy) => {
    scan(xa, xb, ya, yb, sx, sy);
    for (let it = 0; it < SCAN_GROW_ITERS && n; it++) {
      const left = u0 - xa < sx && xa > pu0, right = xb - u1 < sx && xb < pu1;
      const low = v0 - ya < sy && ya > pv0, high = yb - v1 < sy && yb < pv1;
      if (!(left || right || low || high)) break;
      const gu = u1 - u0 + 2 * sx, gv = v1 - v0 + 2 * sy;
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
    const xa = Math.max(pu0, u0 - 1.5 * sx), xb = Math.min(pu1, u1 + 1.5 * sx);
    const ya = Math.max(pv0, v0 - 1.5 * sy), yb = Math.min(pv1, v1 + 1.5 * sy);
    sx = (xb - xa) / REFINE_N; sy = (yb - ya) / REFINE_N;
    scanWhole(xa, xb, ya, yb, sx, sy);
  }

  // Pad (the red and blue boxes differ slightly from the green one) and clamp to the launch region
  const padU = 1.5 * sx, padV = 1.5 * sy;
  return [Math.max(pu0, u0 - padU), Math.min(pu1, u1 + padU), Math.max(pv0, v0 - padV), Math.min(pv1, v1 + padV)];
}

// Search window for the box of a zone from the box `prev` of a neighbouring zone `gap` zones away (and, when known, the
// box `prev2` one zone beyond it, which gives the shift per zone). wide = unsure about the shift.
function seedWindow(prev, prev2, gap, R, wide) {
  const cu = (prev[0] + prev[1]) / 2, cv = (prev[2] + prev[3]) / 2;
  const hu = (prev[1] - prev[0]) / 2, hv = (prev[3] - prev[2]) / 2;
  let pu = cu, pv = cv, shift = 0;
  if (prev2) {
    const du = cu - (prev2[0] + prev2[1]) / 2, dv = cv - (prev2[2] + prev2[3]) / 2;
    shift = Math.hypot(du, dv) * gap;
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
const SUN_J_SAMPLES = 16;
function robustSunJacobian(M, seq, c, cands, theta) {
  if (!cands.length) return null;
  const pick = [];
  const step = Math.max(1, Math.floor(cands.length / SUN_J_SAMPLES));
  for (let i = Math.floor(step / 2); i < cands.length && pick.length < SUN_J_SAMPLES; i += step) pick.push(cands[i]);
  const Js = pick.map(([px, py]) => sunJacobian(M, seq, c, px, py, theta)).filter(Boolean);
  if (!Js.length) return null;
  return [0, 1, 2, 3].map(k => {
    const v = Js.map(J => J[k]).sort((a, b) => a - b);
    return v.length & 1 ? v[v.length >> 1] : 0.5 * (v[(v.length >> 1) - 1] + v[v.length >> 1]);
  });
}

// Least-squares weights of the FIT_N x FIT_N Chebyshev nodes of a pupil box (index a * FIT_N + b), normalised to a mean
// of 1: 1 / (floor^2 + |Jacobian of the sensor position of channel ch|^2) by central differences of the exact trace (one-sided
// next to a failed ray, a rim weight where both fail). The floor is a fraction of the median gradient so a nearly
// stationary (focused) region cannot take the whole fit.
function fitWeights(M, seq, ch, box, dx, dz) {
  const [u0, u1, v0, v1] = box;
  const hu = 1e-3 * (u1 - u0), hv = 1e-3 * (v1 - v0);
  const g2 = new Float64Array(FIT_N * FIT_N).fill(-1);
  const f = (x, y) => traceCPU(M, seq, ch, x, y, dx, 0, dz);
  for (let a = 0; a < FIT_N; a++) {
    for (let b = 0; b < FIT_N; b++) {
      const px = (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * CHEB_NODES[a];
      const py = (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * CHEB_NODES[b];
      const c = f(px, py);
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

// Fit of one ghost in one zone, inside the pupil box tr.box found by findZoneBoxes.
function fitZone(M, g, m, tr) {
  const seq = M.GHOST_STEPS[g];
  const irisMax = M.LENS[M.IRIS_IDX][3];
  const irisR2 = irisMax * irisMax;
  const roi = M.roi, roi2 = roi * roi;
  const theta = m * M.D_THETA, dx = Math.sin(theta), dz = Math.cos(theta);
  const zoneIdx = g * M.NUM_ZONES + m;
  const fitRoi2 = roi2 * FIT_ROI_MARGIN ** 2;
  const fitIris2 = irisR2 * FIT_IRIS_MARGIN ** 2;
  const [u0, u1, v0, v1] = tr.box;

  // 2. Mask grid (failed rays count as "far outside") and brightness score
  const maskOffset = M.maskBase + zoneIdx * MASK_N * MASK_N;
  const nodes = new Array(MASK_N * MASK_N).fill(null);
  const visR2 = VIS_RADIUS_MM * VIS_RADIUS_MM;
  let rMin = 1e9;
  for (let j = 0; j < MASK_N; j++) {
    for (let i = 0; i < MASK_N; i++) {
      const r = traceCPU(M, seq, M.GCH, u0 + (u1 - u0) * i / (MASK_N - 1), v0 + (v1 - v0) * j / (MASK_N - 1), dx, 0, dz);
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
  const [score, flux] = brightnessScore(nodes, tr.box);

  // 3. Least-squares fits. Failed rays are skipped; escaped-but-near rays
  //    (rho in (1, FIT_RHO_MAX]) are kept so the fit stays accurate at the edge.
  //    Every node is weighted by 1 / (FIT_GRAD_FLOOR^2 + |ds/dp|^2) (each channel's own sensor Jacobian with respect to the
  //    pupil point), i.e. the error counts as the pupil-space displacement that would explain it. A ghost map is steep
  //    near the rim of its pupil region (sensor positions tens of mm away) but nearly flat where the image concentrates;
  //    an unweighted fit spends its degrees of freedom on the rim and leaves the core, which holds most of the energy,
  //    off by whole image features (a hollow, squared-off ghost).
  let greenSamples = 0;
  for (let c = 0; c < M.NCH; c++) {
    const wts = fitWeights(M, seq, c, tr.box, dx, dz);
    const jCands = [];   // valid samples inside the iris, where the blur Jacobian is sampled
    const A = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_TERMS));
    const Y = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_OUTPUTS));
    let count = 0, tauMax = 0;

    for (let a = 0; a < FIT_N; a++) {
      for (let b = 0; b < FIT_N; b++) {
        const qu = CHEB_NODES[a], qv = CHEB_NODES[b];
        const px = (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * qu;
        const py = (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * qv;
        const r = traceCPU(M, seq, c, px, py, dx, 0, dz);
        if (!r || r[4] > FIT_RHO_MAX || r[5] <= 0) continue;
        if (r[0] * r[0] + r[1] * r[1] > fitRoi2) continue;
        if (r[2] * r[2] + r[3] * r[3] > fitIris2) continue;

        const row = chebBasis2D(qu, qv);
        const vals = [r[0], r[1], r[2], r[3], Math.log(Math.max(r[5], 1e-12))];
        const w = wts[a * FIT_N + b];
        for (let i = 0; i < POLY_TERMS; i++) {
          for (let j = 0; j < POLY_TERMS; j++) A[i][j] += w * row[i] * row[j];
          for (let o = 0; o < POLY_OUTPUTS; o++) Y[i][o] += w * row[i] * vals[o];
        }
        count++;
        if (r[4] <= 1) {
          if (Math.hypot(r[2], r[3]) <= irisMax) jCands.push([px, py]);
          tauMax = Math.max(tauMax, r[5]);
          rMin = Math.min(rMin, Math.hypot(r[0], r[1]));
        }
      }
    }
    if (c === M.GCH) greenSamples = count;
    const J = robustSunJacobian(M, seq, c, jCands, theta);
    M.coefs.set(J || [0, 0, 0, 0], M.sunJBase + zoneIdx * M.SUN_J_FLOATS + c * 4);

    const ridge = 1e-6 * Math.max(count, 1);
    solveDegrees(A, Y, ridge, (d, Yd, nd) => {
      const base = ((zoneIdx * M.NCH + c) * FIT_DEGREES + (d - 1)) * FIT_STRIDE;
      for (let o = 0; o < POLY_OUTPUTS; o++) {
        for (let t = 0; t < nd; t++) M.coefs[base + o * POLY_TERMS + t] = Yd[t][o];
      }
      M.coefs[base + 105] = Math.log(Math.max(tauMax, 1e-12) * 1.25);   // upper clamp of log(tau)
    });
  }
  if (greenSamples < 8) return false;

  // [u0, u1, v0, v1] then [valid, minSensorRadius, brightness score, on-sensor flux]
  M.zones.set([u0, u1, v0, v1, 1, rMin === 1e9 ? 0 : rMin, score, flux], zoneIdx * 8);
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

// Pupil boxes of every ghost and zone. Returns tracks[g][m] = { box } (a zone with valid rays), { syn, src, dir } (a zone
// to be synthesised from zone src, see makeSyntheticZone) or null, and the number of zones. Zones are searched in
// ascending order (blind for a ghost not seen yet, otherwise around the neighbour's box), then descending to fill holes.
async function findZoneBoxes(M, nZcap, auto, dTheta, onProgress) {
  const NG = M.NUM_GHOSTS, R = M.PUPIL_RADIUS;
  const irisMax = M.LENS[M.IRIS_IDX][3], irisR2 = irisMax * irisMax;
  const roi2 = M.roi * M.roi;
  const strict = r => r && r[4] <= 1 && r[2] * r[2] + r[3] * r[3] <= irisR2 && r[0] * r[0] + r[1] * r[1] <= roi2;
  const tracks = Array.from({ length: NG }, () => new Array(nZcap).fill(null));

  let lastYield = performance.now();
  const yieldIfDue = async () => {
    if (performance.now() - lastYield > 40) {
      await new Promise(r => setTimeout(r));
      lastYield = performance.now();
    }
  };
  const scanAt = (g, m, win, cell, near) => {
    const th = m * dTheta;
    return scanPupilBox(M, M.GHOST_STEPS[g], Math.sin(th), Math.cos(th), strict, win, cell, near);
  };
  // Search zone m of ghost g around the box of zone m - dir * gap
  const seeded = (g, m, dir, gap) => {
    const n = m - dir * gap, n2 = n - dir;
    const prev = tracks[g][n];
    if (!prev || prev.syn) return null;
    const p2t = n2 >= 0 && n2 < nZcap ? tracks[g][n2] : null;
    // The launch region slides along u with the sag times tan(theta), by tens of mm per zone near grazing incidence, so the
    // boxes of the neighbours are first moved to the region of this zone
    const slide = (box, k) => {
      const du = M.PUPIL_SAG * (Math.tan(k * dTheta) - Math.tan(m * dTheta));
      return [box[0] + du, box[1] + du, box[2], box[3]];
    };
    const near = slide(prev.box, n);
    const p2 = p2t && !p2t.syn ? slide(p2t.box, n2) : null;
    const cell = SEED_CELL_FRAC * Math.min(prev.box[1] - prev.box[0], prev.box[3] - prev.box[2]);
    for (const wide of [false, true]) {
      const box = scanAt(g, m, seedWindow(near, p2, gap, R, wide), cell, near);
      if (box) return box;
    }
    return null;
  };

  let nZ = nZcap;
  const seen = new Uint8Array(NG);
  let anyPrev = true;
  for (let m = 0; m < nZcap; m++) {
    let any = false;
    for (let g = 0; g < NG; g++) {
      let box = null;
      if (m > 0) box = seeded(g, m, 1, 1) || (m > 1 ? seeded(g, m, 1, 2) : null);
      if (!box && !seen[g]) box = scanAt(g, m, null, 0);
      if (box) {
        tracks[g][m] = { box };
        seen[g] = 1;
        any = true;
      }
      await yieldIfDue();
    }
    onProgress(m + 1, nZcap, 'zone');
    // Automatic zones end after two zones without any ghost reaching the sensor (these only hold fade-outs)
    if (auto && !any && !anyPrev && m >= 2) {
      nZ = m + 1;
      break;
    }
    anyPrev = any;
  }
  for (let m = nZ - 2; m >= 0; m--) {
    for (let g = 0; g < NG; g++) {
      const cur = tracks[g][m], next = tracks[g][m + 1];
      if (cur && !(next && otherPart(cur.box, next.box))) continue;
      const box = seeded(g, m, -1, 1) || (m < nZ - 2 ? seeded(g, m, -1, 2) : null);
      // a zone that latched on to another part than the next one is searched again from that one
      if (box && !(cur && otherPart(box, next.box))) tracks[g][m] = { box };
      await yieldIfDue();
    }
  }
  // Every end and start of a ghost's range of zones gets a synthetic zone beyond it
  for (let g = 0; g < NG; g++) {
    for (let m = 0; m < nZ; m++) {
      const cur = tracks[g][m];
      if (!cur || cur.syn) continue;
      for (const dir of [1, -1]) {
        const n = m + dir;
        if (n >= 0 && n < nZ && !tracks[g][n]) tracks[g][n] = { syn: true, src: m, dir };
      }
    }
  }
  return { tracks, nZ };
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
      for (const qv of nodes) {
        if (maskAtCPU(M, iS, qu, qv) > 1) continue;
        const r0 = rayAt(c, qu, qv, 0), r1 = rayAt(c, qu, qv, f);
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

// Zone n of ghost g synthesised from its neighbour tr.src (see END_BISECT_STEPS): the fit follows the rays of the source
// zone on towards the new light angle (see syntheticMotion) and the outline mask closes where they really leave the ghost. Returns false if the source
// zone has no fit.
function makeSyntheticZone(M, g, n, tr, tracks) {
  const NZ = M.NUM_ZONES, src = tr.src, prv = src - tr.dir;
  const iS = g * NZ + src, iN = g * NZ + n, iP = g * NZ + prv;
  if (!M.zones[iS * 8 + 4]) return false;
  const havePrev = prv >= 0 && prv < NZ && M.zones[iP * 8 + 4] > 0 && !tracks[prv].syn;
  const zS = M.zones.subarray(iS * 8, iS * 8 + 8), zP = M.zones.subarray(iP * 8, iP * 8 + 8);

  // pupil box: linear extrapolation unless the neighbour differs too much to trust
  const box = [0, 1, 2, 3].map(k => zS[k]);
  let extrapolate = false;
  if (havePrev) {
    const wS = zS[1] - zS[0], hS = zS[3] - zS[2], wP = zP[1] - zP[0], hP = zP[3] - zP[2];
    extrapolate = wP > 0.5 * wS && wP < 2 * wS && hP > 0.5 * hS && hP < 2 * hS;
    if (extrapolate) for (let k = 0; k < 4; k++) box[k] = 2 * zS[k] - zP[k];
    if (box[1] - box[0] < 0.5 * (zS[1] - zS[0]) || box[3] - box[2] < 0.5 * (zS[3] - zS[2])) {
      extrapolate = false;
      for (let k = 0; k < 4; k++) box[k] = zS[k];
    }
  }
  M.zones.set([...box, 1, zS[5], 0, 0], iN * 8);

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
  const th0 = src * M.D_THETA;
  // the ray at normalised pupil coordinate (qu, qv) a fraction f of the way to the new zone, the box moving along
  const rayAt = (ch, qu, qv, f) => {
    const th = th0 + tr.dir * f * M.D_THETA;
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
  return true;
}

// opts.roi: sensor radius (mm) that must be covered, normally the half diagonal of the displayed image
// opts.zones: { auto, maxDeg, count } (automatic zone range, or a maximum angle and a number of zones)
async function fitGhostPolynomials(M, onProgress, opts = {}) {
  const t0 = performance.now();
  M.roi = Math.max(MIN_ROI_MM, (opts.roi || 0) * ROI_PER_IMAGE_RADIUS);
  const zs = opts.zones || {};
  const auto = zs.auto !== false;
  let dTheta, nZcap;
  if (auto) {
    dTheta = AUTO_ZONE_STEP;
    nZcap = Math.round(AUTO_ZONE_CAP / dTheta) + 1;
  } else {
    nZcap = Math.max(2, Math.min(MAX_ZONES, Math.round(zs.count || DEFAULT_NUM_ZONES)));
    const maxDeg = Math.max(1, Math.min(MAX_ZONE_DEG, +zs.maxDeg || DEFAULT_MAX_ZONE_DEG));
    dTheta = maxDeg * Math.PI / 180 / (nZcap - 1);
  }
  M.zoneAuto = auto;
  M.D_THETA = dTheta;
  M.NUM_ZONES = nZcap;    // provisional: the search below needs no zone-indexed storage

  const { tracks, nZ } = await findZoneBoxes(M, nZcap, auto, dTheta, onProgress);
  M.NUM_ZONES = nZ;
  M.MAX_ZONE_ANGLE = dTheta * (nZ - 1);

  const nGZ = M.NUM_GHOSTS * nZ;
  const fitFloats = nGZ * M.NCH * FIT_DEGREES * FIT_STRIDE;
  M.zones = new Float32Array(nGZ * 8);
  M.maskBase = fitFloats;
  M.sunJBase = fitFloats + nGZ * MASK_N * MASK_N;
  M.coefs = new Float32Array(M.sunJBase + nGZ * M.SUN_J_FLOATS);

  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    onProgress(g + 1, M.NUM_GHOSTS, 'ghost');
    await new Promise(r => setTimeout(r));       // keep the UI responsive
    for (let m = 0; m < nZ; m++) {
      const tr = tracks[g][m];
      if (tr && !tr.syn) fitZone(M, g, m, tr);
    }
    for (let m = 0; m < nZ; m++) {
      const tr = tracks[g][m];
      if (tr && tr.syn) makeSyntheticZone(M, g, m, tr, tracks[g]);
    }
  }
  M.ranking = rankGhosts(M);
  if (opts.keepTracks) M.zoneTracks = tracks;   // diagnostics
  M.fitMs = performance.now() - t0;
}

// ---- Ghost brightness ranking and culling -------------------------------------
// Score of a ghost = the highest brightness score over all light angles (fully open iris).
// Ghosts that never reach the sensor ROI get no score and are dropped.
function rankGhosts(M) {
  const ranking = [];
  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    let best = 0;
    for (let m = 0; m < M.NUM_ZONES; m++) {
      const z = (g * M.NUM_ZONES + m) * 8;
      if (M.zones[z + 4]) best = Math.max(best, M.zones[z + 6]);
    }
    if (best > 0) ranking.push({ g, score: best });
  }
  ranking.sort((a, b) => b.score - a.score);
  return ranking;
}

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
  const zones = new Float32Array(count * NZ * 8);
  const coefs = new Float32Array(count * (fitPerGhost + maskPerGhost + jPerGhost));
  const maskBase = count * fitPerGhost;
  const sunJBase = maskBase + count * maskPerGhost;
  kept.forEach(({ g }, k) => {
    zones.set(M.zones.subarray(g * NZ * 8, (g + 1) * NZ * 8), k * NZ * 8);
    coefs.set(M.coefs.subarray(g * fitPerGhost, (g + 1) * fitPerGhost), k * fitPerGhost);
    coefs.set(M.coefs.subarray(M.maskBase + g * maskPerGhost, M.maskBase + (g + 1) * maskPerGhost), maskBase + k * maskPerGhost);
    coefs.set(M.coefs.subarray(M.sunJBase + g * jPerGhost, M.sunJBase + (g + 1) * jPerGhost), sunJBase + k * jPerGhost);
  });
  return Object.assign({}, M, {
    ghosts: kept.map(({ g }) => M.ghosts[g]),
    GHOST_STEPS: kept.map(({ g }) => M.GHOST_STEPS[g]),
    ghostScore: kept.map(k => k.score),
    NUM_GHOSTS: count, zones, coefs, maskBase, sunJBase,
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

// Expected number of pixels (pitch pxPerMm) a ghost covers for the light direction L, and its flux (the sum of
// its image, fully open iris): the image of its pupil plus the blur of the sun disk (radius sunRad rad) around
// it, interpolated between the two zones of L. Returns [pixels, flux].
function ghostFootprint(M, g, L, sunRad, deg, pxPerMm) {
  const NZ = M.NUM_ZONES;
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const zone = Math.min(NZ - 2, Math.max(0, Math.floor(theta / M.D_THETA)));
  const f = Math.min(1, Math.max(0, theta / M.D_THETA - zone));
  const z0 = g * NZ + zone;
  const [s0, b0] = zoneFootprint(M, z0, deg), [s1, b1] = zoneFootprint(M, z0 + 1, deg);
  const size = s0 + (s1 - s0) * f, blur = b0 + (b1 - b0) * f;
  const len = (size + 2 * blur * sunRad) * pxPerMm;
  return [len * len, M.zones[z0 * 8 + 7] + (M.zones[(z0 + 1) * 8 + 7] - M.zones[z0 * 8 + 7]) * f];
}

// ---- Ghost culling for the current light direction -----------------------------
// Ghosts that cannot reach the image for the current light direction (no valid pupil
// region, footprint entirely outside the sensor, or - with minScore > 0 - too dim to be
// visible) are dropped. The test spans all zone pairs the jittered light can touch.
function activeGhosts(M, L, jitterRad, sensorRadiusMm, iso, minScore = 0) {
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const out = [];
  const NZ = M.NUM_ZONES, D_THETA = M.D_THETA;
  if (theta - jitterRad >= (NZ - 1) * D_THETA) return new Uint32Array(0);

  const lo = Math.min(NZ - 2, Math.max(0, Math.floor((theta - jitterRad) / D_THETA)));
  const hi = Math.min(NZ - 2, Math.floor((theta + jitterRad) / D_THETA));
  const first = iso >= 0 ? iso : 0, last = iso >= 0 ? iso : M.NUM_GHOSTS - 1;

  for (let g = first; g <= last && g < M.NUM_GHOSTS; g++) {
    for (let m = lo; m <= hi; m++) {
      const z0 = (g * NZ + m) * 8, z1 = z0 + 8;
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