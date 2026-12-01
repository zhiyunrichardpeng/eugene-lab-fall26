import ast
HUB = "C:/Users/zpa18/Desktop/daiwik/eugene-lab-fall26-main/eugene-lab-fall26-main/backup/b31 dataV22 backup hub/"
MESHES = ["OrbicularisOris", "Jaw", "OrbicularisOculi_l", "OrbicularisOculi_r", "Frontalis"]

def load(name):
    out = {}
    with open(HUB + name + ".py") as f:
        for line in f:
            for m in MESHES:
                key = "x_middleres_%s1 = " % m
                if line.startswith(key):
                    out[m] = ast.literal_eval(line[len(key):])
    return out

def moves(a, b):
    return [sum((p - q) ** 2 for p, q in zip(u, v)) ** 0.5 for u, v in zip(a, b)]

rest = load("dataV22_AU0_neutral")
# xw = load("dataV22_phoneme_XW")
xw = load("dataV22_phoneme_M")
uw = load("dataV22_phoneme_UW")
for m in MESHES:
    mv = moves(rest[m], xw[m])
    print("%-20s vertices %5d | largest move %6.2f | average %5.2f" % (m, len(mv), max(mv), sum(mv) / len(mv)))
mv = moves(rest["OrbicularisOris"], uw["OrbicularisOris"])
print("for comparison, UW lips:        largest move %6.2f | average %5.2f" % (max(mv), sum(mv) / len(mv)))