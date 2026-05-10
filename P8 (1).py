import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

n_states = 4
n_actions = 2
gamma = 0.99

model = tf.keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(n_states,)),
    layers.Dense(n_actions, activation='softmax')
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

def discount_rewards(rewards):
    discounted = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        discounted.insert(0, G)
    return np.array(discounted)

for episode in range(100):
    states = []
    actions = []
    rewards = []

    state = np.array([1, 0, 0, 0])

    for step in range(10):
        probs = model(np.array([state])).numpy()[0]
        action = np.random.choice(n_actions, p=probs)

        next_state = np.roll(state, 1)
        reward = 1 if action == 1 else 0

        states.append(state)
        actions.append(action)
        rewards.append(reward)

        state = next_state

    discounted = discount_rewards(rewards)

    with tf.GradientTape() as tape:
        loss = 0
        for s, a, G in zip(states, actions, discounted):
            probs = model(np.array([s]))
            loss += -tf.math.log(probs[0][a]) * G

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

print("REINFORCE Training Complete")
