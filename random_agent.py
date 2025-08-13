import gymnasium as gym
import numpy as np
import time  # Optional: to slow down for viewing

env = gym.make("CliffWalking-v0", render_mode="human")
done = False
state, info = env.reset()

# Action mapping for clarity
action_names = ["up", "right", "down", "left"]

while not done:
    env.render()  # Show the GUI
    action = np.random.randint(0, 4)  # Random action: 0-3
    print(f"{state} --> {action_names[action]}")  # Corrected print
    state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    time.sleep(0.2)  # Optional: slow down to see movement

env.close()
print(f"Final state: {state}, Reward: {reward}")