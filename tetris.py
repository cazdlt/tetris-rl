import gym
from gym_tetris import actions
from nes_py.wrappers import JoypadSpace

from agents import DeepQAgent
from experiment import Experiment
from environments import TetrisEnv


def main():

    TOTAL_EPISODES = 5
    MAX_STEPS = 1e6

    # 1. Load Environment and Q-table structure
    env = gym.make("TetrisA-v4", level=18)
    env = JoypadSpace(env, actions.SIMPLE_MOVEMENT)
    experiment = Experiment(env, sum_rewards=False)
    agent = DeepQAgent(env)
    results = experiment.train(agent, TOTAL_EPISODES, MAX_STEPS, render=True)

    print(results)

    print("solving test episode")
    result = experiment.solve_episode(agent, MAX_STEPS, render=True)
    print("result", result)

    env.close()


if __name__ == "__main__":
    main()


