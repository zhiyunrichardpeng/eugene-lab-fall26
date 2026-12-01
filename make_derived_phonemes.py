"""
Make new phoneme target files (dataV22_phoneme_<NAME>.py) from the lab's existing targets.

Each new pose = the lab's neutral face + a share of an existing lab pose:
  lips : neutral + LIPS x (reference - neutral), faded to zero at the outer edge of the lip muscle
  jaw  : rigid rotation about the jaw pivot (JAW x reference angle + EXTRA degrees; + closes, - opens)
  eyes, forehead : unchanged (neutral)
Frame-14 entries are the neutral face, as in every lab target file.

Run once to check (nothing is written), then again with --write.
"""
import ast, math, os, sys

HUB = "C:/Users/zpa18/Desktop/daiwik/eugene-lab-fall26-main/eugene-lab-fall26-main/backup/b31 dataV22 backup hub/"
NEUTRAL = "dataV22_AU0_neutral"
POSES = {
    # new file                  reference pose            lips  jaw share  extra jaw deg
    "dataV22_phoneme_AX": dict(ref="dataV22_phoneme_EH", lips=0.50, jaw=0.50, extra=0.0),   # schwa = half of EH
    "dataV22_phoneme_S":  dict(ref="dataV22_phoneme_IY", lips=0.60, jaw=0.00, extra=+1.0),  # s = 60% of IY lips, teeth closed 1 deg
}
JAW_PIVOT = (0.0, -56.81242528514842, 126.520387100099)   # from automation/jaw_joint_pivots.json
LIP_LINE_Y = -90.63
EDGE_FADE = (0.75, 0.95)       # lip movement fades to zero between these radii (1 = outer edge)
MESHES = ["Jaw", "OrbicularisOris", "OrbicularisOculi_l", "OrbicularisOculi_r", "Frontalis"]

def read_pose(name):
    """All x_middleres_<mesh>0/1 point lists and the OrbicularisOris faces of one target file."""
    out = {}
    with open(HUB + name + ".py") as f:
        for line in f:
            for m in MESHES:
                for i in ("0", "1"):
                    key = "x_middleres_%s%s = " % (m, i)
                    if line.startswith(key):
                        out[m + i] = ast.literal_eval(line[len(key):])
            if line.startswith("x_middleres_OrbicularisOris_face_1 = "):
                out["faces"] = ast.literal_eval(line.split(" = ", 1)[1])
    return out

def rot_x(points, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    _, py, pz = JAW_PIVOT
    return [[x, py + (y - py) * c - (z - pz) * s, pz + (y - py) * s + (z - pz) * c] for x, y, z in points]

def jaw_angle(rest, ref):
    """Rotation about world X (degrees) that turns rest into ref, from the points farthest from the pivot."""
    _, py, pz = JAW_PIVOT
    far = sorted(range(len(rest)), key=lambda i: -((rest[i][1] - py) ** 2 + (rest[i][2] - pz) ** 2))[:200]
    angs = []
    for i in far:
        a0 = math.atan2(rest[i][2] - pz, rest[i][1] - py)
        a1 = math.atan2(ref[i][2] - pz, ref[i][1] - py)
        angs.append(math.degrees(math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))))
    return sum(angs) / len(angs)

def dist(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))

def smooth(t):
    t = min(1.0, max(0.0, t)); return t * t * (3 - 2 * t)

neutral = read_pose(NEUTRAL)
rest_lips, rest_jaw = neutral["OrbicularisOris1"], neutral["Jaw1"]
xs = [p[0] for p in rest_lips]; ys = [p[1] for p in rest_lips]
cx, hx, hy = (min(xs) + max(xs)) / 2, (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2
rad = [math.sqrt(((p[0] - cx) / hx) ** 2 + ((p[1] - LIP_LINE_Y) / hy) ** 2) for p in rest_lips]
fade = [smooth((EDGE_FADE[1] - r) / (EDGE_FADE[1] - EDGE_FADE[0])) for r in rad]
edges = set()
for f in neutral["faces"]:
    a, b, c = f
    edges |= {(min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(a, c), max(a, c))}
edges = [e for e in edges if dist(rest_lips[e[0]], rest_lips[e[1]]) >= 0.3]   # ignore tiny edges

write = "--write" in sys.argv
for new_name, cfg in POSES.items():
    ref = read_pose(cfg["ref"])
    ref_deg = jaw_angle(rest_jaw, ref["Jaw1"])
    rot_check = max(dist(p, q) for p, q in zip(rot_x(rest_jaw, ref_deg), ref["Jaw1"]))
    jaw_deg = cfg["jaw"] * ref_deg + cfg["extra"]
    new_jaw = rot_x(rest_jaw, jaw_deg)
    new_lips = [[r[k] + cfg["lips"] * (q[k] - r[k]) * fade[i] for k in range(3)]
                for i, (r, q) in enumerate(zip(rest_lips, ref["OrbicularisOris1"]))]
    moves = [dist(p, q) for p, q in zip(new_lips, rest_lips)]
    ring = max(m for m, r in zip(moves, rad) if r > 0.95)
    ratios = [dist(new_lips[a], new_lips[b]) / dist(rest_lips[a], rest_lips[b]) for a, b in edges]
    stretch = max(ratios) - 1
    print("=== %s (from %s) ===" % (new_name, cfg["ref"]))
    print("reference jaw %+.2f deg (pivot check %.4f, must be ~0) -> new jaw %+.2f deg | chin largest move %.2f"
          % (ref_deg, rot_check, jaw_deg, max(dist(p, q) for p, q in zip(new_jaw, rest_jaw))))
    print("lips: largest move %.2f, average %.2f | outer edge %.2f | worst stretch %+.1f%% (over 10%%: %d) | worst compression %+.1f%%"
          % (max(moves), sum(moves) / len(moves), ring, 100 * stretch, sum(1 for r in ratios if r > 1.10), 100 * (min(ratios) - 1)))
    ok = rot_check < 0.01 and ring < 0.05 and stretch <= 0.35
    print("VERDICT:", "OK" if ok else "CHECK - send Claude these lines")
    if not write:
        continue
    target = HUB + new_name + ".py"
    if os.path.exists(target):
        print("STOP: %s already exists - not overwritten" % target); continue
    new1 = {"Jaw": new_jaw, "OrbicularisOris": new_lips}
    with open(HUB + NEUTRAL + ".py") as src, open(target, "w") as dst:
        for line in src:
            for m in MESHES:
                if line.startswith("x_middleres_%s0 = " % m):       # frame 14 = neutral (frame 50 of the neutral file)
                    line = "x_middleres_%s0 = %s\n" % (m, str(neutral[m + "1"])); break
                if line.startswith("x_middleres_%s1 = " % m):       # frame 50 = new pose
                    line = "x_middleres_%s1 = %s\n" % (m, str(new1.get(m, neutral[m + "1"]))); break
            dst.write(line)
    print("written:", target, "(%.1f MB)" % (os.path.getsize(target) / 1e6))
if not write:
    print("\nCHECK ONLY - nothing written. If both verdicts say OK, run again with --write")