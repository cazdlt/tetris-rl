from rl.agents import DeepQAgent
from rl.environments import Tetris
from rl.experiment import Experiment


def main():
    TETRIS_LEVEL = 18
    EXPERIMENT_NAME = "Tetris"
    TRAIN_TOTAL_EPISODES = 5
    TEST_TOTAL_EPISODES = 2
    MAX_STEPS = 1_000
    SEED = 42

    env = Tetris.make_env(level=TETRIS_LEVEL, render_mode=None)
    experiment = Experiment(
        EXPERIMENT_NAME, env, seed=SEED, solve_condition=Tetris.solve_condition
    )
    agent = DeepQAgent(env)

    print("training agent on tetris")
    results = experiment.train(agent, TRAIN_TOTAL_EPISODES, MAX_STEPS, render=False)
    print(results.summary())

    print("testing")
    result = experiment.test(agent, TEST_TOTAL_EPISODES, MAX_STEPS, render=False)
    print(result.summary())

    env.close()


if __name__ == "__main__":
    main()
