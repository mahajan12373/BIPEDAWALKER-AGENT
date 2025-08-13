import gymnasium as gym
import numpy as np
import pickle as pkl
import time

# Load trained Q-table
with open("q_learning_q_table.pkl", "rb") as f:
    q_table = pkl.load(f)

# Initialize environment with rendering enabled
cliffEnv = gym.make("CliffWalking-v0", render_mode="human")

# Run 1 episode to visualize the learned policy
state, _ = cliffEnv.reset()
done = False
total_reward = 0

while not done:
    action = int(np.argmax(q_table[state]))  # Choose best action
    next_state, reward, terminated, truncated, _ = cliffEnv.step(action)
    done = terminated or truncated
    total_reward += reward
    time.sleep(0.10)  # Adjust sleep time to slow down visualization
    state = next_state

print(f"Final Reward: {total_reward}")
cliffEnv.close()
