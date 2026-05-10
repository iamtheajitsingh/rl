import numpy as np

returns = {0: [], 1: [], 2: []}
V = np.zeros(3)
gamma = 0.9

episodes = [
    [(0, 1), (1, 2), (2, 3)],
    [(0, 2), (1, 1), (2, 4)]
]

for episode in episodes:
    G = 0
    for t in reversed(range(len(episode))):
        state, reward = episode[t]
        G = gamma * G + reward
        returns[state].append(G)
        V[state] = np.mean(returns[state])

print("State Values:", V)
