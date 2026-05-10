import numpy as np
import random

n_states = 5
n_actions = 2
Q = np.zeros((n_states, n_actions))

alpha = 0.1
gamma = 0.9
epsilon = 0.1

def choose_action(state):
    if random.random() < epsilon:
        return random.randint(0, 1)
    return np.argmax(Q[state])

for episode in range(100):
    state = 0
    action = choose_action(state)

    while state != 4:
        next_state = min(state + 1, 4)
        reward = 1
        next_action = choose_action(next_state)

        Q[state][action] += alpha * (
            reward + gamma * Q[next_state][next_action] - Q[state][action]
        )

        state = next_state
        action = next_action

print("Q Table:\n", Q)
