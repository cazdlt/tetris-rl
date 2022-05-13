import gym
import numpy as np

# 1. Load Environment and Q-table structure
env = gym.make("FrozenLake8x8-v1", is_slippery=True)

n_states = env.observation_space.n
n_actions = env.action_space.n
Q = np.zeros([n_states, n_actions])


lr = 0.66  # learning rate
gamma = 0.9  # discount factor
TOTAL_EPISODES = 5000
MAX_STEPS = 100
rev_list = []  # rewards per episode calculate#

# 3. Q-learning Algorithm


def pick_action(Q, eps):
    action = np.argmax(Q[state, :] + np.random.randn(1, n_actions) * eps)
    return int(action)


for episode in range(TOTAL_EPISODES):
    
    print("Current episode:", episode)

    # Reset environment
    state = env.reset()
    total_reward = 0.0
    
    # The Q-Table learning algorithm
    for step in range(MAX_STEPS):
        # env.render()

        exploration_factor = (1 - episode / TOTAL_EPISODES) ** 2
        action = pick_action(Q, exploration_factor)

        # Get new state & reward from environment
        obs, reward, done, info = env.step(action)
        # Update Q-Table with new knowledge
        Q[state, action] = (1 - lr) * Q[state, action] + lr * (
            reward + gamma * np.max(Q[obs, :])
        )
        total_reward += reward
        state = obs
        if done:
            break

    rev_list.append(total_reward)
    # env.render()

# Show solution
print(rev_list)
state = env.reset()
env.render()
for step in range(MAX_STEPS):
    action = pick_action(Q, 0)
    state, reward, done, info = env.step(action)
    env.render()
    if reward == 1:
        print("Solved!")
        break
else:
    print("Not solved")
