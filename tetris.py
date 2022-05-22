from rl.agents import DeepQAgent
from rl.experiment import Experiment
from rl.environments import tetris


def main():

    TOTAL_EPISODES = 5
    MAX_STEPS = 1e6
    LEVEL = 18

    env = tetris.make_env(level=LEVEL)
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
