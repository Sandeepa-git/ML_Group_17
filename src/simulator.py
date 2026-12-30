"""PLACEHOLDER learner. Member 2 replaces the probabilities with the best supervised model.
Keep the same reset()/step() so the baselines, Q-learning and DQN all still work."""
N_TOPICS, N_LEVELS = 5, 3
N_ACTIONS = N_TOPICS * N_LEVELS          # action = topic * 3 + difficulty


class ToySimulator:
    def reset(self, rng):
        self.m = [int(rng.integers(0, 2)) for _ in range(N_TOPICS)]   # mastery 0..2
        return tuple(self.m)

    def step(self, action, rng):
        topic, diff = divmod(action, N_LEVELS)
        gap = diff - self.m[topic]
        correct = rng.random() < min(0.95, max(0.05, 0.65 - 0.3 * gap))
        reward = 0
        learn_p = {0: 0.35, 1: 0.2}.get(gap, 0.05)       # learn most near own level
        if correct and self.m[topic] < 2 and rng.random() < learn_p:
            self.m[topic] += 1
            reward = 1                                    # never rewards a wrong answer
        return tuple(self.m), reward, correct
