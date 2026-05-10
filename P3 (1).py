import numpy as np

n_states = 4
n_actions = 2
gamma = 0.9
theta = 0.001

P = {
    0: {0: (1, 1, 5), 1: (1, 2, 2)},
    1: {0: (1, 2, 10), 1: (1, 3, 1)},
    2: {0: (1, 3, 0), 1: (1, 0, 3)},
    3: {0: (1, 3, 0), 1: (1, 3, 0)}
}

V = np.zeros(n_states)

while True:
    delta = 0
    for s in range(n_states):
        v = V[s]
        action_values = []
        for a in range(n_actions):
            prob, ns, r = P[s][a]
            action_values.append(r + gamma * V[ns])
        V[s] = max(action_values)
        delta = max(delta, abs(v - V[s]))
    if delta < theta:
        break

policy = np.zeros(n_states, dtype=int)
for s in range(n_states):
    action_values = []
    for a in range(n_actions):
        prob, ns, r = P[s][a]
        action_values.append(r + gamma * V[ns])
    policy[s] = np.argmax(action_values)

print("Optimal Policy:", policy)
print("Optimal Values:", V)
