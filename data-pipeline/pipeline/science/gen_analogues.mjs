// Render synthetic DCID-7 analogue crops (BS-1) with the SAME TypeScript generator the page runs
// (frontend/src/cv/analogues.ts). Input: a JSON plan written by pipeline/ladder/bs1.py, {size, items: [{family, v, seed}]}
// where v is an appearance vector in bs1_calibrate.FIELDS order. Output: a raw uint8 file [N, size, size, 3], already
// created at its full length by the caller; this process fills items [start, end). Run:
//   node --import tsx data-pipeline/pipeline/science/gen_analogues.mjs <plan.json> <out.u8> <start> <end>
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs';
import { analogueCrop, appearanceFromVector } from '../../../frontend/src/cv/analogues.ts';

const [planPath, outPath, startArg, endArg] = process.argv.slice(2);
const plan = JSON.parse(readFileSync(planPath, 'utf8'));
const size = plan.size;
const start = Number(startArg);
const end = Math.min(Number(endArg), plan.items.length);
const fd = openSync(outPath, 'r+');
const bytes = size * size * 3;
for (let k = start; k < end; k++) {
  const it = plan.items[k];
  const crop = analogueCrop(it.family, appearanceFromVector(it.v), size, it.seed);
  writeSync(fd, Buffer.from(crop.buffer, crop.byteOffset, crop.byteLength), 0, bytes, k * bytes);
}
closeSync(fd);
console.log(`rendered ${end - start} crops [${start}, ${end})`);
