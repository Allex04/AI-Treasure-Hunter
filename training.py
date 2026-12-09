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
    big_treasure_reward=30):
        self.game = TreasureHunter(
              max_steps,
              wall_penalty,
              step_penalty,
              trap_penalty,
              small_treasure_reward,
              big_treasure_reward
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
    n_episodes=2000,
    learning_rate=0.2,
    discount_factor=0.95,
    exploration_rate=0.3,
    max_steps=150,
    wall_penalty=-5,
    step_penalty=-2,
    trap_penalty=-25,
    small_treasure_reward=15,
    big_treasure_reward=50
)

    print("Episodes:", training.n_episodes)
    print("Learning rate:", training.agent.learning_rate)
    print("Discount factor:", training.agent.discount_factor)
    print("Exploration rate:", training.agent.exploration_rate)

    print("Max steps:", training.game.max_steps)
    print("Wall penalty:", training.game.wall_penalty)
    print("Step penalty:", training.game.step_penalty)
    print("Trap penalty:", training.game.trap_penalty)
    print("Small treasure:", training.game.small_treasure_reward)
    print("Big treasure:", training.game.big_treasure_reward)