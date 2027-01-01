import os
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/python_submissions.csv.gz")
os.makedirs("outputs", exist_ok=True)

print("SHAPE\n", d.shape)
print("\nTYPES\n", d.dtypes)
print("\nMISSING %\n", (d.isna().mean() * 100).round(2))
print("\nDUPLICATE ROWS:", d.duplicated().sum())
print("DUPLICATE SUBMISSION IDS:", d.submission_id.duplicated().sum())
print("USERS:", d.user_id.nunique(), " PROBLEMS:", d.problem_id.nunique())
print("\nSTATUS %\n", (d.status.value_counts(normalize=True) * 100).round(2))
print("\nDATE SAMPLE\n", d.date.head(), "\nMIN:", d.date.min(), " MAX:", d.date.max())
print("\nNUMERIC SUMMARY\n", d.describe().T)

first = d.sort_values(["date", "submission_id"]).drop_duplicates(["user_id", "problem_id"])
print("\nFIRST-TRY ACCEPTANCE:", round((first.status == "Accepted").mean(), 4))

per_user = d.groupby("user_id").size()
per_pair = d.groupby(["user_id", "problem_id"]).size()
print("\nSUBMISSIONS PER USER\n", per_user.describe())
print("\nATTEMPTS PER USER/PROBLEM\n", per_pair.describe())

def save(series, name, **kw):
    plt.figure(figsize=(8, 4))
    series.plot(**kw)
    plt.title(name)
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png")
    plt.close()

save(d.status.value_counts().head(8), "status_counts", kind="barh")
save(per_user.clip(upper=500), "submissions_per_user", kind="hist", bins=50)
save(per_pair.clip(upper=20), "attempts_per_problem", kind="hist", bins=20)