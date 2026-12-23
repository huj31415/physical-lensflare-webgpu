// ===========================================================================
// optics.js — set up the optical model configuration constants.
// Lens parsing and setup in lens.js, lens coatings in coating.js,
// ghost tracing and polynomial fitting in polyFit.js
// ===========================================================================

// ---- Configuration shared by the CPU fit and the WGSL code ----------------
const WAVELENGTHS_NM = [620, 530, 470];        // R, G, B
// Spectral channels of a model. 3: R, G, B. 5: one more between R and G and one between G and B. The index of
// refraction is linear in 1 / lambda^2 (dispersedIndex), so a ghost's colour images are displaced by amounts
// linear in 1 / lambda^2: 530 nm is already the middle one of 620 and 470 nm, and 570 and 497 nm are the quarter
// points, so the five images are evenly spaced when dispersed. rgb[c] = what channel c adds to (R, G, B) per unit
// energy: the piecewise linear R, G, B hat functions over that displacement axis, integrated over the five
// samples and normalised so that each colour component sums to 1 (an undispersed ghost keeps its colour).
// The channel energies are all traced separately, so the colour weights are applied where they are accumulated.
const CHANNEL_SETS = {
  3: { wl: [620, 530, 470], rgb: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], mid: 1 },
  5: { wl: [620, 570, 530, 497, 470], rgb: [[2 / 3, 0, 0], [1 / 3, 1 / 4, 0], [0, 1 / 2, 0], [0, 1 / 4, 1 / 3], [0, 0, 2 / 3]], mid: 2 },
};
const MAX_CHANNELS = 5;
const SENSOR_WIDTH = 36;                       // mm
// The image is as high as a full frame (24 mm), whatever its width: like the game, which fixes the vertical field of view
const SENSOR_HEIGHT = 24;                      // mm
// The widest image (width:height) that the fit and the exported buffers cover: a 21:9 ultrawide screen
const EXPORT_ASPECT = 2.4;
// Off-axis angle slices ("zones") of the light direction. Every model carries its own zone layout
// (M.BASE_ZONES regular ones, M.D_THETA apart, up to M.MAX_ZONE_ANGLE; every ghost adds some of its own, see REFINE_* below;
// M.NUM_ZONES is the storage per ghost): with automatic zones the fit runs on
// a fixed angular step until no ghost can reach the sensor any more, otherwise the user gives both numbers.
const DEFAULT_NUM_ZONES = 17;
const DEFAULT_MAX_ZONE_DEG = 50;
const AUTO_ZONE_STEP = DEFAULT_MAX_ZONE_DEG * Math.PI / 180 / (DEFAULT_NUM_ZONES - 1);   // automatic zones: 3.125 deg
const AUTO_ZONE_CAP = 28 * AUTO_ZONE_STEP;     // automatic zones stop here at the latest (87.5 deg; light at 90 deg grazes the lens)
const MAX_ZONES = 48;                          // manual zone count limit (GPU buffer size)
const MAX_ZONE_DEG = 90;

const STEP_STRIDE = 64;     // u32 per ghost in the step buffer (= workgroup size)
const MAX_SURFACES = 32;    // lens table lives in 64 vec4 of workgroup memory
// A ghost needs N + 2 (j - i) steps (up to 3 N - 2) for N surfaces: bigger lenses use a second compute kernel variant
// with bigger tables. It is a little slower (more workgroup memory), so lenses that fit the limits above keep the first.
const STEP_STRIDE_EXT = 128;
const MAX_SURFACES_EXT = 48;
const STEP_SHARED_EXT = 64;  // steps per ghost that the extended kernels copy to workgroup memory; a longer ghost reads the buffer

// Polynomial fit layout (per zone, channel and degree):
//   5 outputs (sensor x/y, aperture x/y, tau) x 21 terms, then tauMax.
const FIT_DEGREES = 5;
const POLY_TERMS = 21;      // total degree <= 5
const POLY_OUTPUTS = 5;
const FIT_STRIDE = 112;     // 105 coefficients + tauMax + padding

// Pupil bounding-box search (per ghost and zone). A coarse scan finds the valid region;
// if it finds (almost) nothing the pupil is rescanned finely (large pupils such as the
// Itoh zoom otherwise lose ghosts), then the box is refined around what was found.
const SCAN_N = 33;
const SCAN_FINE_N = 65;
const REFINE_N = 25;
const REFINE_ITERS = 2;

// A ghost's pupil region moves smoothly with the light angle, so a zone is first searched around the box of its
// neighbour (shifted by the previous step), which finds regions much smaller than the 1-mm cells of the blind scan.
const SEED_N = 25;               // cells per axis of a seeded scan
const SEED_CELL_FRAC = 0.35;     // ...but at most this fraction of the neighbour box (thin slivers)
const SCAN_GROW_ITERS = 4;        // times a scan window is widened around a part that runs into its side
// Where a ghost's region ends (or starts) between two zones, the zone beyond it has no valid rays at all. Instead of
// letting the ghost vanish at the last real zone, that zone is synthesised from the last real ones: the fit extrapolated
// linearly in angle and an outline mask in which every node closes at the angle where its ray really leaves the ghost
// (found by bisection on the exact trace), so the ghost shrinks away as it does in the real lens.
const END_BISECT_STEPS = 6;
const END_MIN_FRACTION = 1 / 32;
const SYN_MASK_MAX_RAISE = 100;
const SYN_FIT_FRACTION = 0.6;    // the synthetic zone's fit is exact this far (of the longest-living ray) into the step...
const SYN_MIN_FRACTION = 0.1;    // ...but at least this fraction of it
const PART_GAP = 2;              // pupil box search: scan cells this far apart still belong to one part of the traced region
// Zones of its own that every ghost gets on top of the regular ones (fitGhost in polyFit.js)
const REFINE_END_STEP = 0.1 * Math.PI / 180;   // the ends of its range of angles are located this precisely
const REFINE_MIN_STEP = 0.1 * Math.PI / 180;   // zones are not put closer together
const REFINE_TOL = 0.04;         // error of the blend of two zones (share of the ghost's peak flux) that calls for one in between
const REFINE_GAIN = 0.7;         // ...if that brings the error down to this fraction of it
const REFINE_MAX_ZONES = 12;     // at most this many per ghost
const JOIN_WIDTH_RATIO = 1.25;   // two neighbouring zones whose boxes differ this much in width, and...
const JOIN_MAX_GAP = 0.5 * Math.PI / 180;   // ...are this close: another part of the pupil region has joined in
const JOIN_MAX_ZONES = 10;       // zones around both parts per such place
const REFINE_TEST_N = 24;        // samples per axis of that test
const REFINE_BLUR_MM = 0.3;      // a shift of this much counts little even for a tiny ghost
const SEARCH_BLOCK = 8;          // zones per job of the box search
const PART_AREA_RATIO = 8;       // neighbouring zone boxes this different in area are different parts

const FIT_N = 16;           // Chebyshev nodes per axis for the least-squares fit
const FIT_GRAD_FLOOR = 0.1; // fit weight 1 / (floor^2 + gradient^2): floor as a fraction of the median sensor gradient
const MASK_N = 24;          // per-zone lookup grid of rho (ghost outline)
const MASK_RHO_CAP = 2.5;   // value stored where the trace fails or escapes
const FIT_RHO_MAX = 1.3;    // fit only rays that are valid or near-valid

// Region of interest on the sensor. Rays that land far outside the image are irrelevant
// but have huge excursions (up to 100+ mm for grazing rays) that dominate a least-squares
// fit and wreck the accuracy where it matters. Such rays are treated as invalid: they
// shrink the bounding box, are masked, and are excluded from the fit. The ROI must cover
// the displayed image (half diagonal), so it is passed in by the application.
const MIN_ROI_MM = 24;
const ROI_PER_IMAGE_RADIUS = 1.25;
const FIT_ROI_MARGIN = 1.15;    // fit slightly beyond the ROI so the polynomial is accurate at its edge
const FIT_IRIS_MARGIN = 1.25;   // likewise for the (fully open) iris radius

// Ghost brightness score (used for culling). Evaluated per ghost and zone from a
// MASK_N x MASK_N grid of traces: flux per sensor area of every grid cell, then the
// flux-weighted upper tail of that distribution = how bright the ghost's brighter parts get.
const VIS_RADIUS_MM = 25;       // only the part within this distance of the optical axis counts
const VIS_MIN_AREA_MM2 = 1e-3;  // ~1 pixel; bounds the density of near-singular caustic cells
const SCORE_ENERGY_TAIL = 0.02; // score = flux density exceeded by the brightest 2% of the flux

// Coatings
const COAT_FLAT = 0.15;         // legacy: flat multiplier on Fresnel reflectance
const COAT_MIN_INDEX = 1.38;    // MgF2, supplement: n1 = max(sqrt(n0*n2), 1.38)
const COAT_LAMBDA0_NM = 550;    // quarter-wave design wavelength
const COAT_SPREAD_NM = 40;      // per-surface variation so ghosts get different tints

// Multilayer coatings (transfer matrix method). Coating modes of a model (M.coatMode):
//   0 flat factor on the Fresnel reflectance, 1 single quarter-wave layer (analytic), 2 multilayer stack.
// A stack is a list of layers [refractive index at 550 nm, optical thickness in quarter waves of the
// surface's design wavelength], listed from the air side towards the glass. It goes on every surface
// that has air on one side; cemented (glass-glass) surfaces stay uncoated. The reflectance of every
// surface is baked into a lookup table over cos(incidence) that both the CPU and the GPU tracer read.
const COAT_MULTI = 2;
const COAT_LUT_N = 128;         // samples over cos(incidence) = 0..1
const coatLutFloats = nch => Math.ceil(nch / 4) * 4;   // per sample: one value per channel, padded to whole vec4
// Abbe numbers: V = (nd - 1) / (nF - nC) with the d, F and C lines
const ABBE_D_NM = 587.56, ABBE_F_NM = 486.13, ABBE_C_NM = 656.27;
const COAT_BAND_NM = 50;        // a colour channel averages the reflectance over +-50 nm around its wavelength
const COAT_BAND_SAMPLES = 5;
const COAT_MAX_LAYERS = 12;
// Designs: `layers` are the starting thicknesses; with `tune` the thicknesses are re-optimised for the glass
// of each surface (as real coatings are designed per element), starting from `layers` and every `alt` set.
// Materials: MgF2 1.38, Al2O3 1.65, SiO2 1.46, ZrO2 2.05, TiO2 2.35 (index at 550 nm).
const COAT_DESIGNS = {
  mgf2:  { name: 'Single layer MgF2 (exact)', layers: [[1.38, 1]], tune: false },
  two:   { name: '2 layers (MgF2 / ZrO2)', layers: [[1.38, 1], [2.05, 1.92]], tune: true },
  three: { name: '3 layers (MgF2 / ZrO2 / Al2O3)', layers: [[1.38, 1], [2.05, 1.92], [1.65, 1.94]], tune: true,
    alt: [[[1.38, 1], [2.05, 2], [1.65, 1]]] },
  five:  { name: '5 layers (MgF2 / ZrO2 / SiO2 / TiO2 / Al2O3)', layers: [[1.38, 1], [2.05, 2.08], [1.46, 0.34], [2.35, 0.13], [1.65, 2.2]], tune: true,
    alt: [[[1.38, 1], [2.05, 2], [1.46, 0.3], [2.35, 0.13], [1.65, 1]]] },
};
const COAT_TUNE_WL = [430, 480, 530, 580, 630, 680];
const COAT_TUNE_COS = [1, Math.cos(30 * Math.PI / 180)];

// Prevent ripples on rasterized ghosts
const SPLAT_RIM = 1.5;     // splat soft-rim width, in point spacings (along the blur's minor axis)

