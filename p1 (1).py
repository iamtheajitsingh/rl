import numpy as np

P = {
    0: [(1.0, 1, 5)],
    1: [(1.0, 2, 10)],
    2: [(1.0, 3, 0)],
    3: [(1.0, 3, 0)]  
}

gamma = 0.9
theta = 0.001
n_states = 4

V = np.zeros(n_states)

while True:
    delta = 0
    for s in range(n_states):
        v = V[s]
        new_v = 0
        for prob, next_state, reward in P[s]:
            new_v += prob * (reward + gamma * V[next_state])
        V[s] = new_v
        delta = max(delta, abs(v - V[s]))
    if delta < theta:
        break

print("Value Function:", V)
