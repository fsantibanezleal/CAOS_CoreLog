// The DCID-7 analogue generator (src/cv/analogues.ts, BS-1): deterministic, and its crops carry the mean colour and
// the luma contrast of the appearance vector they are drawn from. Run with: node --import tsx --test test/analogues.test.ts

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { analogueCrop, appearanceFromVector, DCID7_FAMILY, type Family } from '../src/cv/analogues.ts';

// measured vectors of real DCID-7 training crops (bs1_calibrate.appearance): mean RGB, contrast, scale, coherence,
// angle, sharpness, shading, marks
const VECTORS: Array<[Family, number[]]> = [
  ['bedded', [97.2, 76.2, 69.7, 14.8, 2, 0.024, 1.287, 4.11, 0.145, 0]],
  ['granular', [148.1, 125.3, 117.6, 34.8, 8, 0.004, 0.002, 0.53, 0.484, 0]],
  ['veined', [170.7, 171.6, 167.6, 36.8, 15, 0.029, 0.062, 0.33, 0.496, 0.011]],
];

function stats(c: Uint8ClampedArray): { mean: number[]; contrast: number } {
  const n = c.length / 3;
  const m = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) m[k] += c[3 * i + k] / n;
  const lm = 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2];
  let v = 0;
  for (let i = 0; i < n; i++) v += (0.299 * c[3 * i] + 0.587 * c[3 * i + 1] + 0.114 * c[3 * i + 2] - lm) ** 2 / n;
  return { mean: m, contrast: Math.sqrt(v) };
}

test('every DCID-7 class has a texture family', () => {
  assert.equal(Object.keys(DCID7_FAMILY).length, 7);
});

test('the same vector and seed give the same crop; another seed another crop', () => {
  const [fam, v] = VECTORS[0];
  const a = analogueCrop(fam, appearanceFromVector(v), 64, 5);
  const b = analogueCrop(fam, appearanceFromVector(v), 64, 5);
  const c = analogueCrop(fam, appearanceFromVector(v), 64, 6);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, c);
});

test('a crop carries the mean colour and the contrast it was drawn with', () => {
  for (const [fam, v] of VECTORS) {
    const s = stats(analogueCrop(fam, appearanceFromVector(v), 224, 11));
    for (let k = 0; k < 3; k++) assert.ok(Math.abs(s.mean[k] - v[k]) < 4, `${fam} channel ${k}: ${s.mean[k]} vs ${v[k]}`);
    assert.ok(Math.abs(s.contrast - v[3]) / v[3] < 0.2, `${fam} contrast ${s.contrast} vs ${v[3]}`);
  }
});
