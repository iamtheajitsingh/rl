import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
n_states = 4
n_actions = 2
gamma = 0.99
actor = tf.keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(n_states,)),
    layers.Dense(n_actions, activation='softmax')
])
critic = tf.keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(n_states,)),
    layers.Dense(1)
])
actor_optimizer = tf.keras.optimizers.Adam(0.01)
critic_optimizer = tf.keras.optimizers.Adam(0.01)

for episode in range(100):
    state = np.array([1, 0, 0, 0])

    for step in range(10):
        probs = actor(np.array([state])).numpy()[0]
        action = np.random.choice(n_actions, p=probs)

        next_state = np.roll(state, 1)
        reward = 1 if action == 1 else 0

        state_value = critic(np.array([state]))
        next_value = critic(np.array([next_state]))

        td_error = reward + gamma * next_value - state_value

        with tf.GradientTape() as tape1:
            probs = actor(np.array([state]))
            actor_loss = -tf.math.log(probs[0][action]) * td_error

        actor_grads = tape1.gradient(actor_loss, actor.trainable_variables)
        actor_optimizer.apply_gradients(zip(actor_grads, actor.trainable_variables))

        with tf.GradientTape() as tape2:
            critic_loss = tf.square(td_error)

        critic_grads = tape2.gradient(critic_loss, critic.trainable_variables)
        critic_optimizer.apply_gradients(zip(critic_grads, critic.trainable_variables))
        state = next_state
print("Actor-Critic Training Complete")
