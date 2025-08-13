import gymnasium as gym
import numpy as np
import pickle as pkl

# Initialize environment (NO RENDERING)
cliffEnv = gym.make("CliffWalking-v0")  # No render_mode="human"
q_table = np.zeros(shape=(48, 4))  # 48 states, 4 actions

# Hyperparameters
Epsilon = 0.1  # Exploration rate
Alpha = 0.1  # Learning rate
Gamma = 0.9  # Discount factor
Num_Episodes = 500  # Number of episodes


# Policy function: epsilon-greedy
def policy(state, explore=Epsilon):
    if np.random.random() <= explore:
        return np.random.randint(0, 4)  # Random action (exploration)
    return int(np.argmax(q_table[state]))  # Best action (exploitation)


# Training loop
for episode in range(Num_Episodes):
    state, _ = cliffEnv.reset()
    done = False
    total_reward = 0
    while not done:
        action = policy(state)  # Select action
        next_state, reward, terminated, truncated, _ = cliffEnv.step(action)
        done = terminated or truncated  # Check if episode ends

        # Update Q-table (Q-learning update rule)
        next_action = policy(next_state, explore=0.0)  # Greedy action selection
        q_table[state][action] += Alpha * (reward + Gamma * q_table[next_state][next_action] - q_table[state][action])

        state = next_state
        total_reward += reward

    print(f"Episode {episode} | Total Reward: {total_reward}")

# Save trained Q-table
with open("q_learning_q_table.pkl", "wb") as f:
    pkl.dump(q_table, f)

print("\nTraining complete. Q-table saved!")
cliffEnv.close()
