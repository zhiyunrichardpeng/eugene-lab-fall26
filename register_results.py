import datetime, glob, json, os, shutil, sys

ROOT = "C:/Users/zpa18/Desktop/daiwik"
DB = ROOT + "/eugene-lab-fall26-main/eugene-lab-fall26-main/a3-stochastic-V1/automation/deformation_path_db.json"
TASKS = ["dataV22_AU0_neutral to dataV22_phoneme_XW",   # ran first (19:21)
         "dataV22_AU0_neutral to dataV22_phoneme_M"]    # ran second (19:23)
SINCE = "job_261123-1920"                               # this solver run started at 19:21 today
NEW_NAMES = {"xw": "dataV22_phoneme_XW", "phoneme_xw": "dataV22_phoneme_XW",
             "m": "dataV22_phoneme_M", "phoneme_m": "dataV22_phoneme_M"}

jobs = sorted({os.path.normpath(p) for p in glob.glob(ROOT + "/**/job_261123-*", recursive=True)
               if os.path.isdir(p) and os.path.basename(p) >= SINCE}, key=os.path.basename)
print("job folders from today's solver run:")
for j in jobs:
    print("   ", j)
if len(jobs) != 2:
    sys.exit("STOP: expected 2 job folders, found %d - send Claude this output" % len(jobs))

entries = {}
for task, job in zip(TASKS, jobs):
    subs = sorted(glob.glob(os.path.join(job, "*", "")))
    entries[task] = os.path.normpath(subs[-1] if subs else job).replace("\\", "/")
    print("%s\n    -> %s" % (task, entries[task]))
print("\nFor future runs, run_pipeline_update.py should have:")
print('    RESULTS_BASE_PATH = r"%s"' % os.path.dirname(jobs[0]).replace("\\", "/"))

if "--write" not in sys.argv:
    print("\nDRY RUN - nothing written. If the folders above look right, run again with --write")
    sys.exit(0)

with open(DB, encoding="utf-8") as f:
    db = json.load(f)
if "deformation_paths" not in db or "state_map" not in db:
    sys.exit("STOP: database layout not as expected - send Claude this output")
backup = DB.replace(".json", "_backup_%s.json" % datetime.datetime.now().strftime("%y%m%d-%H%M%S"))
shutil.copy(DB, backup)
db["deformation_paths"].update(entries)
db["state_map"].update(NEW_NAMES)
with open(DB, "w", encoding="utf-8") as f:
    json.dump(db, f, indent=2)
print("\nWritten: 2 result paths + xw/m names. Backup of the old database:", backup)