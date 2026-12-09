"""synthworld.py - PAI-SG Synthetic World, Level 1 (geometric primitives, 2D top-down).

One parameterized world -> RGB, instance mask, exact boxes/poses, relations,
VQA pairs and reach instructions/expert trajectories. Pure numpy + PIL,
deterministic per seed. Coordinates: normalized [0,1], x right, y down.
"""
from __future__ import annotations
import json, math, hashlib, argparse
import numpy as np
from PIL import Image, ImageDraw

SHAPES = ["square", "circle", "triangle", "lshape", "tshape"]      # cube/cylinder/cone/L/T top views
COLORS = {"red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220),
          "yellow": (230, 200, 30), "purple": (150, 60, 190), "gray": (128, 128, 128)}
BG = (235, 235, 235)


def _poly(shape, cx, cy, s, ang):
    """Polygon (list of (x,y) in pixels) for a primitive; circle handled separately."""
    if shape == "square":
        pts = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    elif shape == "triangle":
        pts = [(0, -1.15), (1, 0.85), (-1, 0.85)]
    elif shape == "lshape":
        pts = [(-1, -1), (-0.2, -1), (-0.2, 0.3), (1, 0.3), (1, 1), (-1, 1)]
    elif shape == "tshape":
        pts = [(-1, -1), (1, -1), (1, -0.3), (0.35, -0.3), (0.35, 1), (-0.35, 1), (-0.35, -0.3), (-1, -0.3)]
    else:
        raise ValueError(shape)
    c, sn = math.cos(ang), math.sin(ang)
    return [(cx + s * (x * c - y * sn), cy + s * (x * sn + y * c)) for x, y in pts]


class World:
    def __init__(self, seed: int, n_objects: int = 6, size: int = 128, min_gap: float = 0.06):
        self.seed, self.size = seed, size
        # attempt 0 uses the plain seed (identical to v1 for every seed that places on the first try);
        # rare seeds whose random layout cannot fit retry with the derived seed [seed, attempt].
        for attempt in range(50):
            rng = np.random.default_rng(seed if attempt == 0 else [seed, attempt])
            if self._place(rng, n_objects, min_gap):
                break
        else:
            raise RuntimeError(f"placement failed seed={seed}")
        self.attempt = attempt
        self._render()

    def _place(self, rng, n_objects, min_gap):
        self.objects = []
        combos = [(s, c) for s in SHAPES for c in COLORS]
        picks = rng.choice(len(combos), size=n_objects, replace=False)   # unique (shape,color) -> unambiguous refs
        for oid, k in enumerate(picks, start=1):
            shape, color = combos[k]
            for _ in range(1000):
                r = rng.uniform(0.06, 0.10)                      # half-size, normalized
                cx, cy = rng.uniform(0.1 + r, 0.9 - r, size=2)
                ok = all(math.hypot(cx - o["cx"], cy - o["cy"]) > r + o["r"] + min_gap for o in self.objects)
                if ok:
                    break
            else:
                return False
            ang = 0.0 if shape == "circle" else float(rng.uniform(0, 2 * math.pi))
            self.objects.append(dict(id=oid, shape=shape, color=color, cx=float(cx), cy=float(cy),
                                     r=float(r), angle=ang))
        return True

    # ---------- rendering + exact GT from masks ----------
    def _render(self):
        S = self.size
        img = Image.new("RGB", (S, S), BG)
        mask = Image.new("L", (S, S), 0)
        d, dm = ImageDraw.Draw(img), ImageDraw.Draw(mask)
        for o in self.objects:
            cx, cy, s = o["cx"] * S, o["cy"] * S, o["r"] * S
            if o["shape"] == "circle":
                bb = [cx - s, cy - s, cx + s, cy + s]
                d.ellipse(bb, fill=COLORS[o["color"]]); dm.ellipse(bb, fill=o["id"])
            else:
                p = _poly(o["shape"], cx, cy, s, o["angle"])
                d.polygon(p, fill=COLORS[o["color"]]); dm.polygon(p, fill=o["id"])
        self.rgb = np.asarray(img, dtype=np.uint8)
        self.mask = np.asarray(mask, dtype=np.uint8)
        for o in self.objects:
            ys, xs = np.nonzero(self.mask == o["id"])
            if len(xs) == 0:
                raise RuntimeError("empty mask")
            o["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]  # x0,y0,x1,y1 px
            o["area_px"] = int(len(xs))

    # ---------- relations / language ----------
    def name(self, o):
        return f"{o['color']} {o['shape'].replace('lshape', 'L-shape').replace('tshape', 'T-shape')}"

    def relations(self):
        rel = []
        for a in self.objects:
            for b in self.objects:
                if a is b:
                    continue
                if a["cx"] < b["cx"]:
                    rel.append((a["id"], "left_of", b["id"]))
                if a["cy"] < b["cy"]:
                    rel.append((a["id"], "above", b["id"]))
        return rel

    def _dist(self, a, b):
        return math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])

    def vqa(self, rng=None):
        """Question families with exact answers (short text)."""
        rng = rng or np.random.default_rng(self.seed + 10_000)
        O = self.objects
        a = O[int(rng.integers(len(O)))]
        b = [o for o in O if o is not a][int(rng.integers(len(O) - 1))]
        shape = SHAPES[int(rng.integers(len(SHAPES)))]
        color = list(COLORS)[int(rng.integers(len(COLORS)))]
        others = [o for o in O if o is not a]
        near = min(others, key=lambda o: self._dist(a, o))
        far = max(others, key=lambda o: self._dist(a, o))
        nm = lambda o: o["shape"].replace("lshape", "L-shape").replace("tshape", "T-shape")
        return [
            dict(family="count", q=f"How many {shape.replace('lshape','L-shape').replace('tshape','T-shape')}s are there?",
                 a=str(sum(o["shape"] == shape for o in O)), relational=False),
            dict(family="exist", q=f"Is there a {color} object?",
                 a="yes" if any(o["color"] == color for o in O) else "no", relational=False),
            self._attr_q("color", a, O, nm, rng),
            self._attr_q("shape", a, O, nm, rng),
            dict(family="leftright", q=f"Is the {self.name(a)} left or right of the {self.name(b)}?",
                 a="left" if a["cx"] < b["cx"] else "right", relational=True),
            dict(family="nearest", q=f"What color is the object nearest to the {self.name(a)}?",
                 a=near["color"], relational=True),
            dict(family="farthest", q=f"What shape is the object farthest from the {self.name(a)}?",
                 a=nm(far), relational=True),
        ]

    CORNERS = {"top left": (0, 0), "top right": (1, 0), "bottom left": (0, 1), "bottom right": (1, 1)}

    def _attr_q(self, kind, a, O, nm, rng):
        """Ask an attribute with an unambiguous reference: unique other attribute, else nearest-corner."""
        if kind == "color" and sum(o["shape"] == a["shape"] for o in O) == 1:
            return dict(family="color", q=f"What color is the {nm(a)}?", a=a["color"], relational=False)
        if kind == "shape" and sum(o["color"] == a["color"] for o in O) == 1:
            return dict(family="shape", q=f"What shape is the {a['color']} object?", a=nm(a), relational=False)
        cname = list(self.CORNERS)[int(rng.integers(4))]
        cx, cy = self.CORNERS[cname]
        t = min(O, key=lambda o: math.hypot(o["cx"] - cx, o["cy"] - cy))
        ans = t["color"] if kind == "color" else nm(t)
        return dict(family=kind, q=f"What {kind} is the object closest to the {cname} corner?", a=ans, relational=False)

    def gt(self):
        return dict(seed=self.seed, size=self.size, objects=self.objects, relations=self.relations())

    def md5(self):
        return hashlib.md5(self.rgb.tobytes() + self.mask.tobytes()).hexdigest()


def self_test(n=200):
    """Generator integrity: determinism, mask/box consistency, answer validity."""
    fails = []
    for seed in range(n):
        w1, w2 = World(seed), World(seed)
        if w1.md5() != w2.md5():
            fails.append((seed, "nondeterministic"))
        ids = set(np.unique(w1.mask)) - {0}
        if ids != {o["id"] for o in w1.objects}:
            fails.append((seed, "occluded or missing object"))
        for o in w1.objects:
            x0, y0, x1, y1 = o["bbox"]
            cx, cy = (x0 + x1) / 2 / w1.size, (y0 + y1) / 2 / w1.size
            if abs(cx - o["cx"]) > o["r"] or abs(cy - o["cy"]) > o["r"]:
                fails.append((seed, f"bbox far from center id={o['id']}"))
            # rgb inside mask must be the object color
            col = np.array(COLORS[o["color"]])
            pix = w1.rgb[w1.mask == o["id"]]
            if not np.all(pix == col):
                fails.append((seed, f"rgb/mask mismatch id={o['id']}"))
        for qa in w1.vqa():
            if qa["a"] == "" or qa["q"] == "":
                fails.append((seed, "empty qa"))
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--demo", type=str, default="")
    a = ap.parse_args()
    if a.selftest:
        f = self_test(a.selftest)
        print(f"SYNTH SELFTEST {'PASS' if not f else 'FAIL'} worlds={a.selftest} fails={len(f)}", f[:5])
    if a.demo:
        w = World(777)
        Image.fromarray(w.rgb).resize((384, 384), Image.NEAREST).save(a.demo)
        print(json.dumps(w.vqa(), indent=1))
