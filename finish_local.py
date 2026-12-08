"""[v1 run only: 40 chunks. The v2 workflow uses 80 chunks.]
Finish the full study on your own computer when GitHub Actions minutes run out.

1. Download the finished pieces from GitHub into ./artifacts:
       gh run download 47390604343 -R Saverio3/new-paper-ideas-v2 -D artifacts
   (or download each artifact zip from the run page and unzip into ./artifacts)
2. python finish_local.py
   - finds which main-study chunks (of 40) and Meridian tasks (of 40) are missing
   - runs only those (same seeds as GitHub, so results are the same up to tiny platform rounding)
   - combines everything and runs the pre-registered analysis -> results/
3. Commit and push results/ (commands are printed at the end).
Options: --workers N (parallel main-study processes, default 2), --dry-run (only list what is missing).
"""
import argparse, glob, os, shutil, subprocess, sys
from pathlib import Path

NCH, REPS, MTASKS = 40, 200, 40
HERE = Path(__file__).resolve().parent


def gather(art, ch, mch, rd):
    for d in (ch, mch, rd): d.mkdir(exist_ok=True)
    n = 0
    for f in glob.glob(str(art / "**" / "*.csv"), recursive=True):
        name = Path(f).name
        dest = ch if name.startswith("raw_chunk") else mch if name.startswith("meridian_task") else rd if name.startswith("real_data") else None
        if dest is not None and not (dest / name).exists():
            shutil.copy(f, dest / name); n += 1
    return n


def main():
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=2); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-full", action="store_true", help="allow rerunning many missing pieces (days of compute)")
    p.add_argument("--artifacts", type=Path, default=HERE / "artifacts")
    a = p.parse_args(); os.chdir(HERE)
    ch, mch, rd = HERE / "chunks", HERE / "mchunks", HERE / "rd"
    print("copied", gather(a.artifacts, ch, mch, rd), "files from", a.artifacts)
    miss_main = [i for i in range(NCH) if not (ch / f"raw_chunk{i:03d}.csv").exists()]
    miss_mer = [t for t in range(MTASKS) if not (mch / f"meridian_task{t:03d}.csv").exists()]
    has_rd = (rd / "real_data_meridian.csv").exists()
    print("missing main-study chunks:", miss_main)
    print("missing Meridian tasks:", miss_mer)
    print("real-data output present:", has_rd)
    if a.dry_run: return
    if (len(miss_main) > 4 or len(miss_mer) > 8) and not a.allow_full:
        sys.exit("STOPPED: far more pieces are missing than expected (GitHub left 2 main chunks and 4 Meridian tasks).\n"
                 "The downloaded artifacts are probably not in the 'artifacts' folder. Download them first.\n"
                 "(Use --allow-full only if you really want to rerun everything locally: this takes days.)")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    py = sys.executable
    todo = list(miss_main)
    while todo:                                              # main study, a.workers at a time
        batch, todo = todo[:a.workers], todo[a.workers:]
        procs = [subprocess.Popen([py, "study.py", "--reps", str(REPS), "--chunk", str(i), "--nchunks", str(NCH), "--out", "chunks"], env=env) for i in batch]
        for pr in procs:
            if pr.wait() != 0: sys.exit("a main-study chunk failed; nothing was combined")
    for t in miss_mer:                                       # Meridian, one dataset at a time (uses all cores)
        if subprocess.call([py, "meridian_study.py", "--chunk", str(t), "--nchunks", "1000", "--tasks", str(MTASKS), "--out", "mchunks"]) != 0:
            sys.exit(f"Meridian task {t} failed; nothing was combined")
    if not has_rd:
        if subprocess.call([py, "real_data.py", "--meridian", "--out", "rd"]) != 0: sys.exit("real-data run failed")
    # final checks, then combine and analyse exactly as the GitHub workflow does
    assert all((ch / f"raw_chunk{i:03d}.csv").exists() for i in range(NCH)), "main chunks still missing"
    assert all((mch / f"meridian_task{t:03d}.csv").exists() for t in range(MTASKS)), "Meridian tasks still missing"
    subprocess.check_call([py, "study.py", "--reps", str(REPS), "--out", "chunks", "--combine", "results/main"])
    import pandas as pd
    Path("results/meridian").mkdir(parents=True, exist_ok=True); Path("results/real_data").mkdir(parents=True, exist_ok=True)
    pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in sorted(glob.glob("mchunks/*.csv"))]).to_csv("results/meridian/meridian.csv", index=False)
    for f in glob.glob("rd/*.csv"): shutil.copy(f, "results/real_data/")
    with open("results/verdict.txt", "w", encoding="utf-8") as fh:
        out = subprocess.run([py, "analyse.py", "results/main/raw.csv", "results/meridian/meridian.csv"], capture_output=True, text=True)
        fh.write(out.stdout); print(out.stdout[-3000:]); print(out.stderr[-2000:])
    print("\nDONE. Now run:\n  git add results\n  git commit -m \"Full-study results (GitHub run 47390604343 + local completion)\"\n  git push")


if __name__ == "__main__":
    main()
