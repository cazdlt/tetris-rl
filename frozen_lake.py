import gym

from experiment import Experiment
from agents import QAgent


def main():

    LEARNING_RATE = 0.66  # learning rate
    DISCOUNT_FACTOR = 0.9  # discount factor
    TOTAL_EPISODES = 100
    MAX_STEPS = 100

    # 1. Load Environment and Q-table structure
    env = gym.make("FrozenLake8x8-v1", is_slippery=True)
    experiment = Experiment(env)
    agent = QAgent(env, LEARNING_RATE, DISCOUNT_FACTOR)
    results = experiment.train(agent, TOTAL_EPISODES, MAX_STEPS, render=False)

    print(results)

    print("solving test episode")
    result = experiment.solve_episode(agent, MAX_STEPS, render=True)
    print("result", result)

    env.close()


if __name__ == "__main__":
    main()
