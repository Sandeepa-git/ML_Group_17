"""Copy only the Python data out of an extracted Project_CodeNet folder (originals are not changed).
Usage: python src/01_filter_codenet.py "<Project_CodeNet folder>" data"""
import shutil, sys
from pathlib import Path
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = src / "metadata"
if not meta.is_dir():
    sys.exit(f"No 'metadata' folder inside {src}")
(out / "descriptions").mkdir(parents=True, exist_ok=True)
keep = ["submission_id", "problem_id", "user_id", "date", "status", "cpu_time", "memory", "code_size"]

rows = []
files = sorted(meta.glob("p[0-9]*.csv"))
for n, f in enumerate(files, 1):
    df = pd.read_csv(f)
    df = df[df["language"] == "Python"]
    if len(df):
        rows.append(df[keep])
    if n % 500 == 0:
        print(f"read {n}/{len(files)} metadata files")

df = pd.concat(rows, ignore_index=True).drop_duplicates("submission_id")
df = df.dropna(subset=["user_id", "problem_id", "date", "status"])
bad = ["Judge Not Available", "Judge System Error", "Waiting for Judging", "Waiting for Re-judging"]
df = df[~df["status"].isin(bad)]
df.to_csv(out / "python_submissions.csv.gz", index=False)

shutil.copy(meta / "problem_list.csv", out / "problem_list.csv")
for pid in df.problem_id.unique():
    page = src / "problem_descriptions" / f"{pid}.html"
    if page.exists():
        shutil.copy(page, out / "descriptions" / page.name)

print(f"rows={len(df):,} users={df.user_id.nunique():,} problems={df.problem_id.nunique():,}")
print(df.status.value_counts())