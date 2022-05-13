from agents import Agent
import gym

class Experiment:
    def __init__(self, env: gym.Env, sum_rewards=True):
        self.env = env
        self.sum_rewards=sum_rewards

    def render_environment(self, do_render: bool):
        if do_render:
            self.env.render()


    def solve_episode(
        self,
        agent: Agent,
        max_steps: int,
        exploration_factor=0,
        train=False,
        render=False,
    ):
        current_state = self.env.reset()
        total_reward = 0.0
        total_steps = 0

        self.render_environment(render)
        for step in range(int(max_steps)):
            action = agent.pick_action(current_state, exploration_factor)
            new_state, reward, done, info = self.env.step(action)
            self.render_environment(render)
            total_reward += reward
            total_steps+=1

            if train:
                agent.update_policy(current_state, action, new_state, reward)

            current_state = new_state
            if done:
                break

        return {
            "return": total_reward,
            "last_reward": reward,
            "steps": total_steps,
        }

    def train(self, agent: Agent, total_episodes: int, max_steps: int, render=False):

        results=[]
        for episode in range(total_episodes):

            print("\nCurrent episode:", episode)
            exploration_factor = (1 - episode / total_episodes) ** 0.5
            result = self.solve_episode(
                agent, max_steps, exploration_factor, train=True, render=render
            )
            results.append(result)
            print("Finished episode. Return:", result["return"])

        return results