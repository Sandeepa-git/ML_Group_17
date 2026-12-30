"""Tiny FAKE CodeNet-like folder, only to test that the code runs. Never report its results."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
root = Path("fake_codenet")
for d in ["metadata", "problem_descriptions", "data"]:
    (root / d).mkdir(parents=True, exist_ok=True)
themes = ["string characters word", "graph nodes edges path", "array sort numbers",
          "integer prime divisor", "grid cells rows"]
skill = rng.random(150)
for p in range(40):
    pid = f"p{p:05d}"
    (root / "problem_descriptions" / f"{pid}.html").write_text(f"<p>{themes[p % 5]}</p>")
    folder = root / "data" / pid / "Python"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(300):
        u, sid = int(rng.integers(150)), f"s{p:03d}{i:06d}"
        status = "Accepted" if rng.random() < skill[u] else str(
            rng.choice(["Wrong Answer", "Runtime Error", "Time Limit Exceeded"]))
        (folder / f"{sid}.py").write_text("for i in range(3):\n    print(i)\n")
        rows.append([sid, pid, f"u{u:09d}", int(rng.integers(1_500_000_000, 1_600_000_000)),
                     "Python", status, 20, 3000, 40])
    pd.DataFrame(rows, columns=["submission_id", "problem_id", "user_id", "date", "language",
                 "status", "cpu_time", "memory", "code_size"]).to_csv(root / "metadata" / f"{pid}.csv", index=False)
