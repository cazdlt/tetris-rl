import random
import gym
import numpy as np

from agent import Agent
from experiment import Experiment


class QAgent:
    def __init__(self, env: gym.Env, learning_rate: float, discount_factor: float):
        self.n_states = env.observation_space.n  # type: ignore
        self.n_actions = env.action_space.n  # type: ignore
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.Q = np.zeros([self.n_states, self.n_actions])

    def pick_action(self, current_state, exploration_factor=0):
        p = random.uniform(0, 1)
        if (p < exploration_factor) or np.sum(self.Q[current_state, :]) == 0:
            action = random.randrange(self.n_actions)
        else:
            action = np.argmax(self.Q[current_state, :])
        return int(action)

    def update_policy(self, old_state, action, new_state, reward):
        self.Q[old_state, action] = (1 - self.alpha) * self.Q[
            old_state, action
        ] + self.alpha * (reward + self.gamma * np.max(self.Q[new_state, :]))


def main():

    LEARNING_RATE = 0.66  # learning rate
    DISCOUNT_FACTOR = 0.9  # discount factor
    TOTAL_EPISODES = 20000
    MAX_STEPS = 100

    # 1. Load Environment and Q-table structure
    env = gym.make("FrozenLake8x8-v1", is_slippery=True)
    experiment = Experiment(env)
    agent = QAgent(env, LEARNING_RATE, DISCOUNT_FACTOR)
    results=experiment.train(agent, TOTAL_EPISODES, MAX_STEPS, render=False)

    print(results)

    print("solving test episode")
    result = experiment.solve_episode(agent, MAX_STEPS, render=True)
    print("result", result)


if __name__ == "__main__":
    main()
