// Synthetic analogues of the seven DCID-7 lithologies, drawn from a measured appearance vector (BS-1 of the SDD).
//
// Each crop is rendered from one appearance vector: the mean colour, the luma contrast, the correlation length of the
// texture, the banding strength (structure-tensor coherence) and direction, the sharpness, the planar shading and the
// share of dark marks. With calibration, each vector is a measurement of one real training crop of the class
// (data-pipeline/pipeline/ladder/bs1_calibrate.py); without it, the vector is drawn from wide hand-set ranges. The
// texture family of each class (bedded, laminated, massive, granular, vesicular, veined) adds the structure a vector
// cannot carry: crystals, vesicles, veins. Deterministic given (vector, seed); the same code runs in Node and the page.

import { hashNoise, mulberry32, valueNoise } from './rng.ts';

export type Family = 'bedded' | 'laminated' | 'massive' | 'granular' | 'vesicular' | 'veined';

/** DCID-7 class folders and the texture family of each (the article's Table 1 descriptions). */
export const DCID7_FAMILY: Record<string, Family> = {
  '1.Red sandstone': 'bedded',
  '2.Light sandstone': 'bedded',
  '3.Gray siltstone': 'laminated',
  '4.Mudstone': 'massive',
  '5.Granite': 'granular',
  '6.Basalt': 'vesicular',
  '7.Marble': 'veined',
};

/** The appearance vector, in the order bs1_calibrate.FIELDS writes it. */
export interface Appearance {
  mean: [number, number, number]; // 0..255
  contrast: number; // luma standard deviation, 0..255
  scale: number; // correlation length, px
  coherence: number; // 0 isotropic .. 1 fully banded
  angle: number; // gradient direction of the banding, radians
  sharpness: number; // var(Laplacian of luma) / var(luma)
  shading: number; // edge-to-edge brightness change, fraction of the mean
  marks: number; // share of the crop covered by dark marks
}

export function appearanceFromVector(v: number[]): Appearance {
  return { mean: [v[0], v[1], v[2]], contrast: v[3], scale: v[4], coherence: v[5], angle: v[6], sharpness: v[7],
    shading: v[8], marks: v[9] };
}

const clamp255 = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : v);

/** Zero-mean, unit-variance normalisation of a field in place (a constant field stays zero). */
function standardise(f: Float32Array): Float32Array {
  let m = 0;
  for (let i = 0; i < f.length; i++) m += f[i];
  m /= f.length;
  let v = 0;
  for (let i = 0; i < f.length; i++) v += (f[i] - m) ** 2;
  const s = Math.sqrt(v / f.length) || 1;
  for (let i = 0; i < f.length; i++) f[i] = (f[i] - m) / s;
  return f;
}

/** The texture field of one family at one appearance: isotropic grain and banding mixed by the coherence, plus the
 * family's own structure. Zero mean, unit variance. */
export function textureField(family: Family, a: Appearance, size: number, seed: number): Float32Array {
  const n = size * size;
  // the octave sum of value noise at lattice step s has a correlation length of about s / 1.6 (measured on 42 crops)
  const s = Math.max(1, 1.6 * a.scale);
  const grain = new Float32Array(n);
  const band = new Float32Array(n);
  const extra = new Float32Array(n);
  const c = Math.cos(a.angle);
  const sn = Math.sin(a.angle);
  const period = 4 * s * (family === 'laminated' ? 0.6 : 1);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      grain[i] = valueNoise(x / s, y / s, seed) + 0.5 * valueNoise((2 * x) / s, (2 * y) / s, seed + 1)
        + 0.25 * valueNoise((4 * x) / s, (4 * y) / s, seed + 2);
      const u = x * c + y * sn; // along the gradient: the bands vary along u
      const w = -x * sn + y * c;
      band[i] = Math.sin((2 * Math.PI * u) / period + 2 * valueNoise(w / (8 * s), u / (8 * s), seed + 3));
      switch (family) {
        case 'granular': { // crystals: dark mafic and light felsic patches at the grain scale
          const k = valueNoise(x / (0.7 * s), y / (0.7 * s), seed + 4);
          extra[i] = k > 0.45 ? -1.5 : k < -0.5 ? 1.0 : 0;
          break;
        }
        case 'vesicular': { // sparse light round vesicles in a fine matrix
          const k = valueNoise(x / (0.5 * s), y / (0.5 * s), seed + 5);
          extra[i] = k > 0.7 ? 2.0 : 0;
          break;
        }
        case 'veined': { // thin dark veins across a mottled ground
          const k = Math.abs(Math.sin((2 * Math.PI * u) / (6 * s) + 3 * valueNoise(w / (6 * s), u / (6 * s), seed + 6)));
          extra[i] = k > 0.985 ? -2.5 : 0;
          break;
        }
        case 'massive':
        case 'bedded':
        case 'laminated':
          extra[i] = 0;
      }
    }
  }
  standardise(grain);
  standardise(band);
  const k = Math.min(1, Math.max(0, a.coherence));
  const wb = Math.sqrt(k);
  const wg = Math.sqrt(1 - k);
  const f = new Float32Array(n);
  for (let i = 0; i < n; i++) f[i] = wb * band[i] + wg * grain[i] + extra[i];
  return standardise(f);
}

/** Separable Gaussian blur of an RGB float image in place. */
function blur(img: Float32Array, size: number, sigma: number): void {
  if (sigma <= 0) return;
  const r = Math.max(1, Math.ceil(3 * sigma));
  const k: number[] = [];
  let ks = 0;
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    k.push(v);
    ks += v;
  }
  for (let i = 0; i < k.length; i++) k[i] /= ks;
  const tmp = new Float32Array(img.length);
  for (let pass = 0; pass < 2; pass++) {
    const src = pass === 0 ? img : tmp;
    const dst = pass === 0 ? tmp : img;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        for (let ch = 0; ch < 3; ch++) {
          let acc = 0;
          for (let t = -r; t <= r; t++) {
            const xx = pass === 0 ? Math.min(size - 1, Math.max(0, x + t)) : x;
            const yy = pass === 1 ? Math.min(size - 1, Math.max(0, y + t)) : y;
            acc += k[t + r] * src[(yy * size + xx) * 3 + ch];
          }
          dst[(y * size + x) * 3 + ch] = acc;
        }
      }
    }
  }
}

/** var(Laplacian of luma) / var(luma) of an RGB float image, as bs1_calibrate.appearance measures it. */
export function sharpnessOf(img: Float32Array, size: number): number {
  const l = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) l[i] = 0.299 * img[3 * i] + 0.587 * img[3 * i + 1] + 0.114 * img[3 * i + 2];
  let m = 0;
  for (let i = 0; i < l.length; i++) m += l[i];
  m /= l.length;
  let v = 0;
  for (let i = 0; i < l.length; i++) v += (l[i] - m) ** 2;
  v /= l.length;
  let lm = 0;
  let lv = 0;
  let cnt = 0;
  const lap: number[] = [];
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const i = y * size + x;
      const q = -4 * l[i] + l[i - 1] + l[i + 1] + l[i - size] + l[i + size];
      lap.push(q);
      lm += q;
      cnt++;
    }
  }
  lm /= cnt;
  for (const q of lap) lv += (q - lm) ** 2;
  return lv / cnt / Math.max(v, 1e-9);
}

const SIGMAS = [0, 0.5, 0.75, 1, 1.5, 2, 3];
/** Below this share a crop gets no mark: one fracture already covers about 1 percent of a 224 px crop. */
const MIN_MARKS = 0.005;

/** Render one crop: RGB, row-major, 0..255, size x size. */
export function analogueCrop(family: Family, a: Appearance, size: number, seed: number): Uint8ClampedArray {
  const rnd = mulberry32(seed ^ 0x9e3779b9);
  const f = textureField(family, a, size, seed);
  const lm = 0.299 * a.mean[0] + 0.587 * a.mean[1] + 0.114 * a.mean[2];
  const dir = a.mean.map((m) => m / Math.max(lm, 1)) as [number, number, number];
  const phi = rnd() * 2 * Math.PI;
  const base = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      const sh = 1 + a.shading * (Math.cos(phi) * (x / (size - 1) - 0.5) + Math.sin(phi) * (y / (size - 1) - 0.5));
      for (let ch = 0; ch < 3; ch++) base[3 * i + ch] = (a.mean[ch] + a.contrast * f[i] * dir[ch]) * sh;
    }
  }
  // dark marks: straight fractures of random width until their share reaches the target
  const covered = new Uint8Array(size * size);
  if (a.marks >= MIN_MARKS) {
    const dark = [0.35 * a.mean[0], 0.35 * a.mean[1], 0.35 * a.mean[2]];
    let share = 0;
    for (let tries = 0; tries < 40 && share < a.marks; tries++) {
      const th = rnd() * Math.PI;
      const off = (rnd() - 0.5) * size;
      const half = 1 + rnd() * 5;
      const cx = Math.cos(th);
      const cy = Math.sin(th);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const d = (x - size / 2) * cy - (y - size / 2) * cx - off;
          const wob = 2 * hashNoise(x >> 2, y >> 2, seed + 7);
          if (Math.abs(d + wob) < half && !covered[y * size + x]) {
            covered[y * size + x] = 1;
            share += 1 / (size * size);
            for (let ch = 0; ch < 3; ch++) base[3 * (y * size + x) + ch] = dark[ch];
          }
        }
      }
    }
  }
  // the blur whose sharpness is closest to the target on a log scale; sharpness falls as the blur grows, so a
  // bisection over SIGMAS finds the bracket, and the closer end of it is kept
  const target = Math.log(Math.max(a.sharpness, 1e-6));
  const cache = new Map<number, { img: Float32Array; err: number; s: number }>();
  const at = (j: number) => {
    let r = cache.get(j);
    if (!r) {
      const img = base.slice();
      blur(img, size, SIGMAS[j]);
      const s = Math.log(Math.max(sharpnessOf(img, size), 1e-6));
      r = { img, err: Math.abs(s - target), s };
      cache.set(j, r);
    }
    return r;
  };
  let lo = 0;
  let hi = SIGMAS.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (at(mid).s > target) lo = mid;
    else hi = mid;
  }
  const best = at(lo).err <= at(hi).err ? at(lo).img : at(hi).img;
  // the blur lowers the contrast: rescale the unmarked pixels about their mean back to the target luma contrast
  let n = 0;
  let lm2 = 0;
  const mu = [0, 0, 0];
  for (let i = 0; i < size * size; i++) {
    if (covered[i]) continue;
    n++;
    for (let ch = 0; ch < 3; ch++) mu[ch] += best[3 * i + ch];
  }
  for (let ch = 0; ch < 3; ch++) mu[ch] /= Math.max(n, 1);
  const muL = 0.299 * mu[0] + 0.587 * mu[1] + 0.114 * mu[2];
  for (let i = 0; i < size * size; i++) {
    if (covered[i]) continue;
    const l = 0.299 * best[3 * i] + 0.587 * best[3 * i + 1] + 0.114 * best[3 * i + 2];
    lm2 += (l - muL) ** 2;
  }
  const sd = Math.sqrt(lm2 / Math.max(n, 1));
  if (sd > 1e-6) {
    const g = a.contrast / sd;
    for (let i = 0; i < size * size; i++) {
      if (covered[i]) continue;
      for (let ch = 0; ch < 3; ch++) best[3 * i + ch] = mu[ch] + (best[3 * i + ch] - mu[ch]) * g;
    }
  }
  // the marks and the clipping move the mean: shift the unmarked pixels so the whole crop's mean is the target
  const out = new Uint8ClampedArray(size * size * 3);
  for (let pass = 0; pass < 3; pass++) {
    const sum = [0, 0, 0];
    for (let i = 0; i < size * size; i++) for (let ch = 0; ch < 3; ch++) sum[ch] += clamp255(best[3 * i + ch]);
    const free = size * size - covered.reduce((acc, v) => acc + v, 0);
    for (let ch = 0; ch < 3; ch++) {
      const d = (a.mean[ch] * size * size - sum[ch]) / Math.max(free, 1);
      for (let i = 0; i < size * size; i++) if (!covered[i]) best[3 * i + ch] += d;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = clamp255(Math.round(best[i]));
  return out;
}
