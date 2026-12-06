from enviroment import TreasureHunter
from qlearningagent import QLearningAgent

class Training:
    def __init__(self, n_episodes = 1000):
        self.game = TreasureHunter()
        self.agent = QLearningAgent(
            self.game.grid_size,
            self.game.n_actions)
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


if __name__ == "__main__":
    training = Training(n_episodes=1000)
    training.train()

    print("First 10 episodes:")
    print(training.episode_rewards[:10])

    print("Last 10 episodes:")
    print(training.episode_rewards[-10:])

    print("Total episodes:")
    print(len(training.episode_rewards))
    