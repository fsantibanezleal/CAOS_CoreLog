"""The decoded crop cache: every readable image of a variant, resized once to 224 px, as one uint8 array.

Each image of the archive is decoded, converted to RGB and resized from 512 to 224 px with Pillow's bicubic filter
(antialiased), and written in the order of ``dcid_study.list_images`` (split, class, index) to
``<training root>/corelog/crops224-<variant>.u8`` (shape ``[N, 224, 224, 3]``) with its member list in
``crops224-<variant>.json``. A damaged archive entry is left out and named (DL-003), as in the data study. The cache is
derived and regenerable; it lives in the training root while the ladder runs, never in the repository.

Usage (precompute venv):
    python -m pipeline.ladder.cache --zip <data root>/dcid/DCID.zip --out <training root>/corelog
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline.science.dcid_study import VARIANTS, list_images, readable

SIZE = 224
_ZF: zipfile.ZipFile | None = None


def _open(zip_path: str) -> None:
    global _ZF
    _ZF = zipfile.ZipFile(zip_path)


def _decode(member: str) -> np.ndarray:
    from PIL import Image
    im = Image.open(io.BytesIO(_ZF.read(member))).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def cache_paths(out: Path, variant: str) -> tuple[Path, Path]:
    return out / f"crops{SIZE}-{variant}.u8", out / f"crops{SIZE}-{variant}.json"


def load(out: Path, variant: str) -> tuple[np.ndarray, list[str]]:
    """The cached crops of one variant (a read-only memory map) and their archive members, in the same order."""
    arr_p, idx_p = cache_paths(out, variant)
    meta = json.loads(idx_p.read_text(encoding="utf-8"))
    arr = np.memmap(arr_p, dtype=np.uint8, mode="r", shape=(len(meta["member"]), SIZE, SIZE, 3))
    return arr, meta["member"]


def build(zip_path: Path, out: Path, variants: list[str], workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for variant in variants:
            arr_p, idx_p = cache_paths(out, variant)
            if idx_p.exists():
                print(f"{variant}: cached, skipped", flush=True)
                continue
            ids, damaged = readable(zf, list_images(zf, variant))
            members = [i.member for i in ids]
            t0 = time.time()
            tmp = arr_p.with_suffix(".tmp")
            arr = np.memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(members), SIZE, SIZE, 3))
            with Pool(workers, initializer=_open, initargs=(str(zip_path),)) as pool:
                for k, crop in enumerate(pool.imap(_decode, members, chunksize=64)):
                    arr[k] = crop
                    if k % 5000 == 0:
                        print(f"{variant}: {k}/{len(members)} ({time.time() - t0:.0f} s)", flush=True)
            arr.flush()
            del arr
            os.replace(tmp, arr_p)
            idx_p.write_text(json.dumps({"variant": variant, "size": SIZE, "resize": "PIL bicubic from 512 px",
                                         "member": members, "damaged": [i.member for i in damaged],
                                         "seconds": round(time.time() - t0, 1)}), encoding="utf-8")
            print(f"{variant}: {len(members)} crops in {time.time() - t0:.0f} s, {len(damaged)} damaged left out",
                  flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=os.environ.get("CORELOG_DCID_ZIP"))
    ap.add_argument("--out", type=Path, default=os.environ.get("CORELOG_TRAINING"))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args(argv)
    if a.zip is None or not Path(a.zip).exists() or a.out is None:
        ap.error("--zip (the downloaded DCID.zip) and --out (the training root) are required")
    build(Path(a.zip), Path(a.out), a.variants, a.workers)


if __name__ == "__main__":
    main()
