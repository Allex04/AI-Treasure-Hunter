import numpy as np
from enviroment import TreasureHunter


class ValueIteration:
    def __init__(
        self,
        env,
        discount_factor=0.9,
        tolerance=1e-8,
        max_iterations=10000
    ):
        if not 0 <= discount_factor < 1:
            raise ValueError("Value Iteration requires 0 <= discount_factor < 1")
        self.env = env
        self.discount_factor = discount_factor
        self.tolerance = tolerance
        self.max_iterations = max_iterations

        self.v_table = np.zeros(
            (env.grid_size, env.grid_size)
        )

    def get_action_value(self, state, action):
        next_state, reward, terminal = self.env.get_transition(
            state, action
        )

        if terminal:
            return reward

        return reward + self.discount_factor * self.v_table[next_state]

    def solve(self):
        for iteration in range(self.max_iterations):
            new_v_table = self.v_table.copy()

            for row in range(self.env.grid_size):
                for col in range(self.env.grid_size):
                    state = (row, col)

                    if self.env.grid[state] == 1:
                        continue

                    if self.env.is_terminal(state):
                        continue

                    action_values = [
                        self.get_action_value(state, action)
                        for action in range(self.env.n_actions)
                    ]

                    new_v_table[state] = max(action_values)

            delta = np.max(
                np.abs(new_v_table - self.v_table)
            )

            self.v_table = new_v_table

            if delta < self.tolerance:
                return iteration + 1

        raise RuntimeError("Value Iteration did not converge")

    def get_best_action(self, state):
        action_values = [
            self.get_action_value(state, action)
            for action in range(self.env.n_actions)
        ]

        return int(np.argmax(action_values))

    def evaluate(self):
        state = self.env.reset()

        path = [state]
        total_reward = 0
        discounted_reward = 0
        terminal = False
        truncated = False

        while not terminal and not truncated:
            action = self.get_best_action(state)

            state, reward, terminal, truncated = self.env.step(action)

            discounted_reward += (
                self.discount_factor ** (len(path) - 1)
            ) * reward

            total_reward += reward
            path.append(state)

        return path, total_reward, discounted_reward


if __name__ == "__main__":
    for map_id in range(4):
        for gamma in [0.9, 0.99]:
            env = TreasureHunter(map_id=map_id)

            agent = ValueIteration(
                env,
                discount_factor=gamma
            )

            iterations = agent.solve()

            path, reward, discounted_reward = agent.evaluate()

            print(f"\nMap: {map_id}, Gamma: {gamma}")
            print("Iterations:", iterations)
            print("Path:", path)
            print("Steps:", len(path) - 1)
            print("Total reward:", reward)
            print("Discounted reward:", discounted_reward)
            print("Start value:", agent.v_table[env.start_state])
            print("Treasure:", env.grid[path[-1]])