from rl.agents import DeepQAgent
from rl.environments import Tetris
from rl.experiment import Experiment


def main():

    TOTAL_EPISODES = 5
    MAX_STEPS = 1_000_000
    LEVEL = 18

    env = Tetris.make_env(level=LEVEL, render_mode="human")
    experiment = Experiment(
        name="DeepQ",
        env=env,
        solve_condition=Tetris.solve_condition,
    )
    agent = DeepQAgent(env)
    results = experiment.train(agent, TOTAL_EPISODES, MAX_STEPS, render=True)

    print(results)

    print("solving test episode")
    result = experiment.solve_episode(agent, MAX_STEPS, render=True)
    print("result", result)

    env.close()


if __name__ == "__main__":
    main()
