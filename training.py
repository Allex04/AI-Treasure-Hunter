from enviroment import TreasureHunter
from qlearningagent import QLearningAgent
import matplotlib.pyplot as plt
import numpy as np

class Training:
    def __init__(self, 
    n_episodes = 1000, 
    learning_rate=0.1, 
    discount_factor=0.9, 
    exploration_rate=0.1, 
    max_steps=100, 
    wall_penalty=-2,
    step_penalty=-1,
    trap_penalty=-10,
    small_treasure_reward=10,
    big_treasure_reward=30,
    map_id = 0):
        self.game = TreasureHunter(
              max_steps,
              wall_penalty,
              step_penalty,
              trap_penalty,
              small_treasure_reward,
              big_treasure_reward,
              map_id
        )
        self.agent = QLearningAgent(
            self.game.grid_size,
            self.game.n_actions,
            learning_rate,
            discount_factor,
            exploration_rate 
            )
        self.n_episodes = n_episodes
        self.episode_rewards = []

    def train(self):
        for i in range (self.n_episodes):
            state = self.game.reset()
            total_reward = 0
            truncated = False
            terminal = False
            while not truncated and not terminal:
                action = self.agent.choose_action(state)
                next_state, reward, terminal, truncated = self.game.step(action)
                self.agent.update_q_value(state, action, reward, next_state, terminal)
                total_reward += reward
                state = next_state
                
            self.episode_rewards.append(total_reward)

    def plot_rewards(self):
        rewards = self.episode_rewards
        episodes = range(1, len(rewards) + 1)

        plt.figure(figsize=(12, 6))

        plt.plot(episodes, rewards,
                alpha=0.3, label="Episode Reward")

        window = 50

        if len(rewards) >= window:
            moving_avg = np.convolve(
                rewards,
                np.ones(window) / window,
                mode="valid"
            )

            plt.plot(
                range(window, len(rewards) + 1),
                moving_avg,
                linewidth=2,
                label="Moving Average (50 episodes)"
            )

        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Q-Learning Training Progress")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


    def evaluate(self):
            old_exploration_rate = self.agent.exploration_rate
            self.agent.exploration_rate = 0
            state = self.game.reset()
            total_reward = 0
            truncated = False
            terminal = False
            path = [state]
            steps = 0
            treasure = ""
            while not truncated and not terminal:
                            action = self.agent.choose_action(state)
                            next_state, reward, terminal, truncated = self.game.step(action)
                            total_reward += reward
                            state = next_state
                            path.append(state)
                            steps += 1
                            if self.game.grid[state] == 3:
                                  treasure = "small"
                            elif self.game.grid[state] == 4:
                                  treasure = "big"
                            else:
                                  continue
                                  
            self.agent.exploration_rate = old_exploration_rate
            return path, total_reward, steps, treasure



if __name__ == "__main__":
    training = Training(
        map_id=3,
        n_episodes=2000,
        discount_factor=0.95,
        exploration_rate=0.3
    )

    print("Selected map:")
    print(training.game.grid)

    training.train()

    print("\nFirst 10 episodes:")
    print(training.episode_rewards[:10])

    print("\nLast 10 episodes:")
    print(training.episode_rewards[-10:])

    path, total_reward, steps, treasure = training.evaluate()

    print("\nEvaluation Results:")
    print("Path:", path)
    print("Total Reward:", total_reward)
    print("Steps:", steps)
    print("Treasure:", treasure)

    training.plot_rewards()
