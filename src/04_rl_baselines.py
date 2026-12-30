"""MEMBER 3: baselines + the RL evaluation used for every policy."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import OUT
from simulator import N_ACTIONS, N_LEVELS, N_TOPICS, ToySimulator

# A policy is: f(state, step_number, rng) -> action
def random_policy(state, t, rng):
    return int(rng.integers(N_ACTIONS))

def weakest_first(state, t, rng):
    topic = int(np.argmin(state))
    return topic * N_LEVELS + state[topic]          # difficulty = current mastery

def fixed_order(state, t, rng):
    topic = t % N_TOPICS
    level = (t // N_TOPICS) % N_LEVELS              # easy round, medium, hard
    return topic * N_LEVELS + level

POLICIES = {"random": random_policy, "weakest_first": weakest_first, "fixed_order": fixed_order}
# When ready:  POLICIES["q_learning"] = ...   POLICIES["dqn"] = ...

def run(policy, env, n_questions, seed, learners=500):
    gains = []
    for i in range(learners):
        # learner i starts the same for every policy (fair comparison)
        rng = np.random.default_rng([seed, i])
        state, total = env.reset(rng), 0
        for t in range(n_questions):
            state, r, _ = env.step(policy(state, t, rng), rng)
            total += r
        gains.append(total)
    return np.mean(gains)

if __name__ == "__main__":
    env, rows = ToySimulator(), []
    for name, pol in POLICIES.items():
        for n in [5, 10, 20, 30, 40]:
            for seed in range(5):
                rows.append(dict(policy=name, questions=n, seed=seed, gain=run(pol, env, n, seed)))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "rl_results.csv", index=False)
    s = res.groupby(["policy", "questions"]).gain.agg(["mean", "std"])
    print(s.round(3))
    for name in POLICIES:
        d = s.loc[name]
        plt.errorbar(d.index, d["mean"], yerr=d["std"], label=name, capsize=3)
    plt.xlabel("Questions"); plt.ylabel("Mean mastery gain"); plt.legend()
    plt.savefig(OUT / "rl_baselines.png", dpi=150)
