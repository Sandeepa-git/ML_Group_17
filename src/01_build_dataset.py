"""SHARED step: all 3 members must train on the file this script creates."""
import ast, html, re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from config import ROOT, OUT, MAX_USERS, N_TOPICS, TEST_FRACTION, SEED

IGNORE = {"Judge System Error", "Judge Not Available", "Waiting for Judging", "Waiting for Re-judging"}


def load_python_submissions():
    parts = []
    for f in sorted((ROOT / "metadata").glob("p[0-9]*.csv")):
        d = pd.read_csv(f, usecols=["submission_id", "problem_id", "user_id", "date",
                                    "language", "status", "cpu_time", "memory", "code_size"])
        d = d[(d.language == "Python") & ~d.status.isin(IGNORE)]
        if len(d):
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    # sample USERS (not rows) so that each learner's history stays complete
    counts = df.user_id.value_counts()
    users = counts[counts >= 5].index.to_series()
    users = users.sample(min(MAX_USERS, len(users)), random_state=SEED)
    return df[df.user_id.isin(users)].sort_values(["user_id", "date", "submission_id"])


def topic_map(problem_ids):
    """Cluster problem descriptions into N_TOPICS topics."""
    texts = []
    for p in problem_ids:
        f = ROOT / "problem_descriptions" / f"{p}.html"
        raw = f.read_text(errors="ignore") if f.exists() else ""
        texts.append(html.unescape(re.sub(r"<[^>]+>", " ", raw)))
    vec = TfidfVectorizer(stop_words="english", max_features=5000, min_df=2, token_pattern=r"[A-Za-z]{3,}")
    X = vec.fit_transform(texts)
    km = KMeans(N_TOPICS, n_init=10, random_state=SEED).fit(X)
    words = vec.get_feature_names_out()
    for i, c in enumerate(km.cluster_centers_):   # read these and name each topic
        print(f"topic {i}:", ", ".join(words[j] for j in c.argsort()[::-1][:12]))
    return dict(zip(problem_ids, km.labels_))


def constructs(problem_id, submission_id):
    """(loops, recursion, dicts, parsed_ok) from the source file."""
    f = ROOT / "data" / problem_id / "Python" / f"{submission_id}.py"
    try:
        tree = ast.parse(f.read_text(errors="ignore"))
    except (OSError, SyntaxError, ValueError, RecursionError):
        return 0, 0, 0, 0   # missing file or Python 2 code
    nodes = list(ast.walk(tree))
    loops = any(isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in nodes)
    dicts = any(isinstance(n, (ast.Dict, ast.DictComp)) or
                (isinstance(n, ast.Name) and n.id in {"dict", "defaultdict", "Counter"}) for n in nodes)
    rec = any(isinstance(c, ast.Call) and getattr(c.func, "id", None) == fn.name
              for fn in nodes if isinstance(fn, ast.FunctionDef) for c in ast.walk(fn))
    return int(loops), int(rec), int(dicts), 1


def error_type(status):
    if status.startswith("WA") or status == "Wrong Answer":
        return "wa"
    return {"Time Limit Exceeded": "tle", "Runtime Error": "re", "Compile Error": "ce",
            "Accepted": "ac"}.get(status, "other")


def build_rows(df, topics):
    rows = []
    for user, g in df.groupby("user_id", sort=False):
        c, seen, last = Counter(), set(), None
        for s in g.itertuples():
            t = topics[s.problem_id]
            if s.problem_id not in seen:     # first try -> one training row
                n = c["n"]                   # everything in c is from EARLIER submissions
                avg = lambda k: c[k] / n if n else np.nan
                row = dict(row_id=s.submission_id, user_id=user, problem_id=s.problem_id,
                           date=s.date, topic=t, attempt_no=n + 1,
                           problems_tried=len(seen),
                           past_success=avg("ac"),
                           topic_tried=c[f"tried{t}"],
                           topic_success=c[f"first{t}"] / c[f"tried{t}"] if c[f"tried{t}"] else np.nan,
                           secs_since_last=s.date - last if last is not None else np.nan,
                           avg_cpu=avg("cpu"), avg_mem=avg("mem"), avg_size=avg("size"),
                           loop_rate=avg("loop"), rec_rate=avg("rec"), dict_rate=avg("dict"),
                           parse_rate=avg("parsed"),
                           solved_first_try=int(s.status == "Accepted"))
                for e in ["wa", "tle", "re", "ce"]:
                    row[f"{e}_rate"] = avg(e)
                rows.append(row)
                seen.add(s.problem_id)
                c[f"tried{t}"] += 1
                c[f"first{t}"] += int(s.status == "Accepted")
            # update history AFTER the row is made (no leakage)
            loop, rec, dct, ok = constructs(s.problem_id, s.submission_id)
            c.update({"n": 1, error_type(s.status): 1, "loop": loop, "rec": rec, "dict": dct,
                      "parsed": ok})
            c["cpu"] += np.nan_to_num(s.cpu_time)
            c["mem"] += np.nan_to_num(s.memory)
            c["size"] += np.nan_to_num(s.code_size)
            last = s.date
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_python_submissions()
    topics = topic_map(sorted(df.problem_id.unique()))
    data = build_rows(df, topics)
    users = np.random.RandomState(SEED).permutation(sorted(data.user_id.unique()))
    test = set(users[:int(len(users) * TEST_FRACTION)])
    data["split"] = np.where(data.user_id.isin(test), "test", "train")
    data.to_csv(OUT / "dataset.csv", index=False)
    print(data.shape, data.groupby("split").solved_first_try.agg(["size", "mean"]))
