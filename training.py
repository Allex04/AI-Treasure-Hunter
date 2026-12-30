from enviroment import TreasureHunter
from qlearningagent import QLearningAgent
import matplotlib.pyplot as plt
import numpy as np

class Training:
    def __init__(
        self,
        n_episodes=1000,
        learning_rate=0.1,
        discount_factor=0.9,
        exploration_rate=None,
        max_steps=100,
        wall_penalty=-2,
        step_penalty=-1,
        trap_penalty=-10,
        small_treasure_reward=10,
        big_treasure_reward=30,
        map_id=0,
        use_epsilon_decay=False,
        epsilon_decay=0.997,
        min_epsilon=0.05,
    ):
        if exploration_rate is None:
            exploration_rate = 1.0 if use_epsilon_decay else 0.1
        if not 0 <= exploration_rate <= 1:
            raise ValueError("Initial epsilon must be between 0 and 1")
        if use_epsilon_decay:
            if not 0 <= min_epsilon <= exploration_rate:
                raise ValueError("Minimum epsilon must be between 0 and initial epsilon")
            if not 0 <= epsilon_decay <= 1:
                raise ValueError("Epsilon decay must be between 0 and 1")
        self.use_epsilon_decay = use_epsilon_decay
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.episode_epsilons = []
        self.discounted_return = None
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
        self.episode_treasures = []

    def train(self, on_episode=None):
        """Optionally report the start and every resulting state after each episode."""
        for i in range (self.n_episodes):
            epsilon = self.agent.exploration_rate
            state = self.game.reset()
            if on_episode is not None:
                path = [state]
            total_reward = 0
            truncated = False
            terminal = False
            while not truncated and not terminal:
                action = self.agent.choose_action(state)
                next_state, reward, terminal, truncated = self.game.step(action)
                self.agent.update_q_value(state, action, reward, next_state, terminal)
                total_reward += reward
                state = next_state
                if on_episode is not None:
                    path.append(state)

            if self.game.grid[state] == 3:
                treasure = "small"
            elif self.game.grid[state] == 4:
                treasure = "big"
            else:
                treasure = "none"
                
            self.episode_epsilons.append(epsilon)
            if self.use_epsilon_decay:
                self.agent.exploration_rate = max(self.min_epsilon, epsilon * self.epsilon_decay)
            self.episode_rewards.append(total_reward)
            self.episode_treasures.append(treasure)
            if on_episode is not None:
                on_episode(path, treasure)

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
        """Keep the original return tuple for console and experiment callers."""
        old_epsilon = self.agent.exploration_rate
        self.agent.exploration_rate = 0
        try:
            state = self.game.reset()
            path = [state]
            total_reward = 0
            self.discounted_return = 0
            while True:
                action = self.agent.choose_action(state)
                state, reward, terminal, truncated = self.game.step(action)
                self.discounted_return += self.agent.discount_factor ** (len(path) - 1) * reward
                total_reward += reward
                path.append(state)
                if terminal or truncated:
                    break
            treasure = {3: "small", 4: "big"}.get(self.game.grid[state], "")
            return path, total_reward, len(path) - 1, treasure
        finally:
            self.agent.exploration_rate = old_epsilon

    def plot_learning_curve(self):

        window = 100

        small_rates = []
        big_rates = []
        none_rates = []

        for i in range(len(self.episode_treasures) - window + 1):

            current_window = self.episode_treasures[i:i + window]

            small_rate = current_window.count("small") / window * 100
            big_rate = current_window.count("big") / window * 100
            none_rate = current_window.count("none") / window * 100

            small_rates.append(small_rate)
            big_rates.append(big_rate)
            none_rates.append(none_rate)

        episodes = range(window, len(self.episode_treasures) + 1)

        plt.figure(figsize=(12, 6))

        plt.plot(episodes, small_rates, label="Small Treasure")
        plt.plot(episodes, big_rates, label="Big Treasure")
        plt.plot(episodes, none_rates, label="No Treasure")

        plt.xlabel("Episode")
        plt.ylabel("Percentage (%)")
        plt.title("Learning Curve – Treasure Discovery Rate")

        plt.ylim(0, 100)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()



if __name__ == "__main__":
    training = Training(
    map_id=1,
    n_episodes=2000,
    learning_rate=0.1,
    discount_factor=0.99,
    exploration_rate=0.5,
    trap_penalty=-10
)

    training.train()

    training.plot_learning_curve()

    path, reward, steps, treasure = training.evaluate()

    print("\nEvaluation:")
    print("Path:", path)
    print("Reward:", reward)
    print("Steps:", steps)
    print("Treasure:", treasure)

    print("Total episodes:", len(training.episode_treasures))
    print("Small:", training.episode_treasures.count("small"))
    print("Big:", training.episode_treasures.count("big"))
    print("None:", training.episode_treasures.count("none"))

    print("\nQ-values for start state:")
    print(training.agent.q_table[0, 0])

    print("\nBest action:")
    print(np.argmax(training.agent.q_table[0, 0]))
