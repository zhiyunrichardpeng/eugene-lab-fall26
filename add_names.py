"""Add short names for the new phonemes to the piano interface's state_map (keeps a backup)."""
import datetime, json, shutil
DB = "C:/Users/zpa18/Desktop/daiwik/eugene-lab-fall26-main/eugene-lab-fall26-main/a3-stochastic-V1/automation/deformation_path_db.json"
NAMES = {
    "xw": "dataV22_phoneme_XW", "phoneme_xw": "dataV22_phoneme_XW",
    "m": "dataV22_phoneme_M",   "phoneme_m": "dataV22_phoneme_M",
    "ax": "dataV22_phoneme_AX", "phoneme_ax": "dataV22_phoneme_AX", "schwa": "dataV22_phoneme_AX",
    "s": "dataV22_phoneme_S",   "phoneme_s": "dataV22_phoneme_S",
}
with open(DB, encoding="utf-8") as f:
    db = json.load(f)
added = {k: v for k, v in NAMES.items() if db["state_map"].get(k) != v}
if not added:
    print("All names already present - nothing to do.")
else:
    backup = DB.replace(".json", "_backup_%s.json" % datetime.datetime.now().strftime("%y%m%d-%H%M%S"))
    shutil.copy(DB, backup)
    db["state_map"].update(added)
    with open(DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)
    print("Added:", ", ".join(sorted(added)), "| backup:", backup)
paths = db["deformation_paths"]
for p in ["XW", "M", "AX", "S"]:
    key = "dataV22_AU0_neutral to dataV22_phoneme_" + p
    print("%-45s %s" % (key, "solved: " + paths[key] if key in paths else "NOT in database yet"))