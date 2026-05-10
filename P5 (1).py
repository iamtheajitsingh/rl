import numpy as np
import random

n_states = 3
n_actions = 2
Q = np.zeros((n_states, n_actions))
C = np.zeros((n_states, n_actions))
gamma = 0.9

def behavior_policy():
    return random.randint(0, 1)

target_policy = lambda s: np.argmax(Q[s])

episodes = [
    [(0,0,1), (1,1,2)],
    [(0,1,0), (2,0,3)]
]

for episode in episodes:
    G = 0
    W = 1
    for t in reversed(range(len(episode))):
        s, a, r = episode[t]
        G = gamma * G + r
        C[s][a] += W
        Q[s][a] += (W / C[s][a]) * (G - Q[s][a])

        if a != target_policy(s):
            break

        W = W * 2

print("Q Table:\n", Q)
