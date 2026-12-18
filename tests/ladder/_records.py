"""Shared readers for the ladder gates: the committed manifests, the record, and the ladder the SDD defines."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
LADDER = ROOT / "data" / "derived" / "ladder"
SCHEMAS = ROOT / "docs" / "contracts" / "schemas"
VARIANTS = ("DCID-512-7", "DCID-512-35")
SPLITS = tuple(f"block-{f}" for f in range(5)) + ("published",)

# The SDD's Method ladder, L-1 to L-6, as methods of the record; the seeded ones run seeds 0, 1 and 2, the deterministic
# ones seed 0 (their fit has no random state).
EXPECTED = {
    "svm_rbf": ("L-1", (0,)), "random_forest": ("L-1", (0, 1, 2)), "nearest_centroid": ("L-2", (0,)),
    "resnet50": ("L-3", (0, 1, 2)), "convnext_tiny": ("L-4", (0, 1, 2)), "dinov2_vits14_linear": ("L-5", (0,)),
    "dinov2_vits14_lora": ("L-5", (0, 1, 2)), "mobilenetv3_large": ("L-6", (0, 1, 2)),
    "efficientnet_b0": ("L-6", (0, 1, 2)),
}


def manifests(include_selection=False, include_ood=False):
    out = []
    files = sorted((LADDER / "runs").glob("*.json"))
    if include_ood:
        files += sorted((LADDER / "ood-runs").glob("*.json"))
    for p in files:
        m = json.loads(p.read_text(encoding="utf-8"))
        if include_selection or not m.get("selection_run"):
            out.append(m)
    return out


def record():
    p = LADDER / "results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def schema(name):
    return json.loads((SCHEMAS / name).read_text(encoding="utf-8"))


def registry():
    """Every schema of the folder as a resource under its own `$id`, so a relative `$ref` between them resolves."""
    from referencing import Registry, Resource
    return Registry().with_resources([(s["$id"], Resource.from_contents(s))
                                      for s in (schema(n.name) for n in sorted(SCHEMAS.glob("*.json")))])


def interval_ok(t, min_resamples=1000):
    """A bootstrap interval is well formed: ordered, with its resample count recorded. It need not contain the point
    estimate: a percentile interval of a skewed statistic (a contact distance with its length penalty) may lie to one side
    of it (re-review 2026-12-18, N9)."""
    return t["lo"] <= t["hi"] and t.get("resamples", 0) >= min_resamples
