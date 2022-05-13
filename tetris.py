import gym
from gym_tetris import actions
from nes_py.wrappers import JoypadSpace

env = gym.make("TetrisA-v3", level=18)
env = JoypadSpace(env, actions.SIMPLE_MOVEMENT)

done = False
obs = env.reset()
for step in range(10000):

    if done:
        print("Done")
        break

    action = env.action_space.sample()
    state, reward, done, info = env.step(action)

    env.render()

print("Finished")
env.close()


