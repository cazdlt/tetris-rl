from rl.experiment import Experiment
from rl.environments import frozen_lake
from rl.agents import QAgent


def main():

    LEARNING_RATE = 0.66  # learning rate
    DISCOUNT_FACTOR = 0.9  # discount factor
    TRAIN_TOTAL_EPISODES = 1000
    TEST_TOTAL_EPISODES = 100
    MAX_STEPS = 250
    SEED = 42

    env = frozen_lake.make_env(is_slippery=False)
    experiment = Experiment("TableQ", env, seed=SEED, solve_condition=frozen_lake.solve_condition)
    agent = QAgent(env, LEARNING_RATE, DISCOUNT_FACTOR)

    print("training agent on frozen lake")
    results = experiment.train(agent, TRAIN_TOTAL_EPISODES, MAX_STEPS, render=False)
    print("training results")
    print(results.average_return())
    #print(results.rolling_average_return())
    print(results.solve_rate())
    #print(results.rolling_solve_rate())

    print("solving test episode")
    result = experiment.test(agent, TEST_TOTAL_EPISODES, MAX_STEPS, render=False)
    print("result")
    print(result.average_return())
    print(result.solve_rate())

    env.close()


if __name__ == "__main__":
    main()
