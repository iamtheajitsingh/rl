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

    while state != 4:
        action = choose_action(state)

        next_state = min(state + 1, 4)
        reward = 1

        Q[state][action] += alpha * (
            reward + gamma * np.max(Q[next_state]) - Q[state][action]
        )

        state = next_state

print("Q Table:")
print(Q)
