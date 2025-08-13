import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Define the Actor (Policy) Network
class Actor(nn.Module):
    def _init_(self, state_dim, action_dim, hidden_dim=128):
        super(Actor, self)._init_()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return self.softmax(x)

# Define the Critic (Value) Network
class Critic(nn.Module):
    def _init_(self, state_dim, hidden_dim=128):
        super(Critic, self)._init_()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# Actor-Critic Agent
class ActorCriticAgent:
    def _init_(self, state_dim, action_dim, lr_actor=1e-4, lr_critic=1e-3, gamma=0.99):
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)
        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.gamma = gamma
        self.mse_loss = nn.MSELoss()

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        probs = self.actor(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob

    def update(self, state, action, reward, next_state, done, log_prob):
        state = torch.FloatTensor(state).unsqueeze(0)
        next_state = torch.FloatTensor(next_state).unsqueeze(0)
        reward = torch.FloatTensor([reward])
        done = torch.FloatTensor([1 - done])

        # Update Critic
        value = self.critic(state)
        next_value = self.critic(next_state)
        target_value = reward + self.gamma * next_value * done
        critic_loss = self.mse_loss(value, target_value.detach())

        self.optimizer_critic.zero_grad()
        critic_loss.backward()
        self.optimizer_critic.step()

        # Update Actor
        advantage = target_value - value
        actor_loss = -log_prob * advantage.detach()

        self.optimizer_actor.zero_grad()
        actor_loss.backward()
        self.optimizer_actor.step()

# Example usage
if _name_ == "_main_":
    # Define the state and action dimensions
    state_dim = 10  # Example state dimension
    action_dim = 5  # Example action dimension

    # Initialize the agent
    agent = ActorCriticAgent(state_dim, action_dim)

    # Simulate a training loop
    for episode in range(1000):
        state = np.random.rand(state_dim)  # Example state
        action, log_prob = agent.select_action(state)
        next_state = np.random.rand(state_dim)  # Example next state
        reward = np.random.rand()  # Example reward
        done = np.random.choice([0, 1], p=[0.9, 0.1])  # Example done flag

        agent.update(state, action, reward, next_state, done, log_prob)

        if done:
            print(f"Episode {episode} finished")

