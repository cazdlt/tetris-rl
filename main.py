from rl.agents import QAgent
from rl.environments import Environment, FrozenLake, Tetris
from rl.experiment import Experiment

environments: dict[str, Environment] = {
    "frozen_lake": FrozenLake,
    "tetris": Tetris,
}


def main():

    # Q Learning Params
    LEARNING_RATE = 0.66  # learning rate
    DISCOUNT_FACTOR = 0.9  # discount factor

    # Environment Params
    ENVIRONMENT = "frozen_lake"
    IS_SLIPPERY = True

    # Experiment Params
    EXPERIMENT_NAME = "TableQ"
    TRAIN_TOTAL_EPISODES = 2000
    TEST_TOTAL_EPISODES = 100
    MAX_STEPS = 250
    SEED = 42

    current_env = environments[ENVIRONMENT]
    env = current_env.make_env(is_slippery=IS_SLIPPERY)
    experiment = Experiment(
        EXPERIMENT_NAME, env, seed=SEED, solve_condition=current_env.solve_condition
    )
    agent = QAgent(env, LEARNING_RATE, DISCOUNT_FACTOR)

    print("training agent on frozen lake")
    results = experiment.train(agent, TRAIN_TOTAL_EPISODES, MAX_STEPS, render=False)
    print("Plotting training results. Close the figure to continue.")
    window = int(TRAIN_TOTAL_EPISODES / 50)
    results.plot_metric_evolution("total_reward", rolling_window=window)

    print("solving test episode")
    result = experiment.test(agent, TEST_TOTAL_EPISODES, MAX_STEPS, render=False)
    print(result.summary())

    env.close()


if __name__ == "__main__":
    main()
