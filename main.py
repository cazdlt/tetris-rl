from rl.agents import QAgent
from rl.environments import Environment, FrozenLake, Tetris, Taxi, Cartpole
from rl.experiment import Experiment

environments: dict[str, Environment] = {
    "frozen_lake": FrozenLake,
    "tetris": Tetris,
    "taxi": Taxi,
    "cartpole": Cartpole,
}


def main():

    # Q Learning Params
    LEARNING_RATE = 0.66  # learning rate
    DISCOUNT_FACTOR = 0.9  # discount factor

    # Environment Params
    ENVIRONMENT = "cartpole"

    # Frozen Lake
    IS_SLIPPERY = True
    
    # Tetris
    TETRIS_LEVEL = 18

    # Experiment Params
    EXPERIMENT_NAME = "TableQ"
    TRAIN_TOTAL_EPISODES = 2000
    TEST_TOTAL_EPISODES = 100
    MAX_STEPS = 250
    SEED = 42

    env_args = {
        "taxi": {},
        "frozen_lake": {"is_slippery": IS_SLIPPERY},
        "tetris": {"level": TETRIS_LEVEL},
        "cartpole":{},
    }
    current_env = environments[ENVIRONMENT]

    env = current_env.make_env(**env_args[ENVIRONMENT])
    experiment = Experiment(
        EXPERIMENT_NAME, env, seed=SEED, solve_condition=current_env.solve_condition
    )
    agent = QAgent(env, LEARNING_RATE, DISCOUNT_FACTOR)

    print("training agent on frozen lake")
    results = experiment.train(agent, TRAIN_TOTAL_EPISODES, MAX_STEPS, render=False)
    print("Plotting training results. Close the figure to continue.")
    window = int(TRAIN_TOTAL_EPISODES / 50)
    results.plot_metric_evolution("total_reward", rolling_window=window)

    print("testing")
    result = experiment.test(agent, TEST_TOTAL_EPISODES, MAX_STEPS, render=False)
    print(result.summary())

    print("showing result")
    experiment.solve_episode(agent, MAX_STEPS, render=True)

    env.close()


if __name__ == "__main__":
    main()
