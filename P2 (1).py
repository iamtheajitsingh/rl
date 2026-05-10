import numpy as np

n_states = 4
n_actions = 2
gamma = 0.9

P = {
    0: {0: (1, 1, 5), 1: (1, 2, 2)},
    1: {0: (1, 2, 10), 1: (1, 3, 1)},
    2: {0: (1, 3, 0), 1: (1, 0, 3)},
    3: {0: (1, 3, 0), 1: (1, 3, 0)}
}

policy = np.zeros(n_states, dtype=int)
V = np.zeros(n_states)

stable = False

while not stable:
    while True:
        delta = 0
        for s in range(n_states):
            v = V[s]
            a = policy[s]
            prob, ns, r = P[s][a]
            V[s] = r + gamma * V[ns]
            delta = max(delta, abs(v - V[s]))
        if delta < 0.001:
            break
    stable = True
    for s in range(n_states):
        old_action = policy[s]
        values = []
        for a in range(n_actions):
            prob, ns, r = P[s][a]
            values.append(r + gamma * V[ns])
        policy[s] = np.argmax(values)
        if old_action != policy[s]:
            stable = False

print("Optimal Policy:", policy)
print("Optimal Values:", V)
