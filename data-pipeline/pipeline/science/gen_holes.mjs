// Render the S-SEQ holes (SDD Cases; DL-010, DL-012) with the SAME TypeScript tray generator the page runs
// (frontend/src/cv/tray.ts). Input: a JSON plan written by pipeline/ladder/sseq.py,
// {width, height, holes: [{id, suite, quality, seed, trays, channels}]}. A hole is a run of trays drilled through one
// suite; tray t of a hole is makeTray with seed `seed * 100 + t`, and its channels follow each other down the hole.
// Output: a raw uint8 file [n_channels_total, height, width, 3] (channel strips without the tray frame), already created
// at its full length by the caller; this process fills holes [start, end) and writes their ground truth, the segments
// of every channel, to `<out>.truth-<start>.json`. Run:
//   node --import tsx data-pipeline/pipeline/science/gen_holes.mjs <plan.json> <out.u8> <start> <end>
import { closeSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { channelTop, makeTray } from '../../../frontend/src/cv/tray.ts';

const [planPath, outPath, startArg, endArg] = process.argv.slice(2);
const plan = JSON.parse(readFileSync(planPath, 'utf8'));
const { width, height } = plan;
const start = Number(startArg);
const end = Math.min(Number(endArg), plan.holes.length);
const strip = width * height * 3;
const fd = openSync(outPath, 'r+');
const truth = {};
let offset = 0;
for (let k = 0; k < start; k++) offset += plan.holes[k].trays * plan.holes[k].channels;
for (let k = start; k < end; k++) {
  const h = plan.holes[k];
  truth[h.id] = [];
  for (let t = 0; t < h.trays; t++) {
    const spec = { id: `${h.id}-t${t}`, nChannels: h.channels, chWidthPx: width, chHeightPx: height,
      depthFromM: 0, depthToM: 1, mmPerPx: 1, seed: h.seed * 100 + t, suite: h.suite, quality: h.quality };
    const tray = makeTray(spec);
    for (let ch = 0; ch < h.channels; ch++) {
      const buf = Buffer.alloc(strip);
      const y0 = channelTop(spec, ch);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = ((y0 + y) * tray.width + x) * 4;
          const o = (y * width + x) * 3;
          buf[o] = tray.rgba[i];
          buf[o + 1] = tray.rgba[i + 1];
          buf[o + 2] = tray.rgba[i + 2];
        }
      }
      writeSync(fd, buf, 0, strip, offset * strip);
      offset += 1;
      truth[h.id].push(tray.truth.filter((s) => s.channel === ch).map((s) => ({ x0: s.x0, x1: s.x1, litho: s.litho })));
    }
  }
}
closeSync(fd);
writeFileSync(`${outPath}.truth-${start}.json`, JSON.stringify(truth));
console.log(`rendered holes [${start}, ${end})`);
