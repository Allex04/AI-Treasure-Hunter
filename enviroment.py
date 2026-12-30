import numpy as np
import matplotlib.pyplot as plt
from maps import MAPS

class TreasureHunter:
    def __init__(self, max_steps = 100, wall_penalty = -2, step_penalty = -1, trap_penalty = -10, small_treasure_reward = 10, big_treasure_reward = 30, map_id = 0):
        self.grid = np.array(MAPS[map_id], dtype=int)
        self.grid_size = 8        
        self.n_actions = 4
        self.max_steps = max_steps
        self.wall_penalty = wall_penalty
        self.step_penalty = step_penalty
        self.trap_penalty = trap_penalty
        self.small_treasure_reward = small_treasure_reward
        self.big_treasure_reward = big_treasure_reward
        self.steps = 0
    
        self.start_state = (0,0)
        self.state = self.start_state

    def reset(self):
        self.state = self.start_state
        self.steps = 0
        return self.state

    def is_terminal(self, state):
        return bool(self.grid[state] == 3 or self.grid[state] == 4)

    def is_truncated(self):
        return self.steps >= self.max_steps

    def get_next_state(self, state, action):
        next_state = list(state)
        if action == 0:  # Move up
            next_state[0] = max(0, state[0] - 1)
        elif action == 1:  # Move right
            next_state[1] = min(self.grid_size-1, state[1] + 1)
        elif action == 2:  # Move down
            next_state[0] = min(self.grid_size-1, state[0] + 1)
        elif action == 3:  # Move left
            next_state[1] = max(0, state[1] - 1)
        if self.grid[tuple(next_state)] == 1:
            return tuple(state)
        else:
            return tuple(next_state)

    def get_transition(self, state, action):
        next_state = self.get_next_state(state, action)

        if next_state == state:
            reward = self.wall_penalty
        elif self.grid[next_state] == 0:
            reward = self.step_penalty
        elif self.grid[next_state] == 2:
            reward = self.trap_penalty
        elif self.grid[next_state] == 3:
            reward = self.small_treasure_reward
        elif self.grid[next_state] == 4:
            reward = self.big_treasure_reward

        terminal = self.is_terminal(next_state)

        return next_state, reward, terminal
    
    def step(self, action):
        next_state, reward, terminal = self.get_transition(
            self.state, action
        )

        self.steps += 1
        self.state = next_state
        truncated = self.is_truncated()

        return next_state, reward, terminal, truncated


#test 
if __name__ == "__main__":
    game = TreasureHunter(
        max_steps=50,
        wall_penalty=-5,
        step_penalty=-2,
        trap_penalty=-25,
        small_treasure_reward=15,
        big_treasure_reward=50
    )

    game0 = TreasureHunter(map_id=0)
    game1 = TreasureHunter(map_id=1)

    print("Map 0:")
    print(game0.grid)

    print("Map 1:")
    print(game1.grid)

    print("Maps are different:",
        not np.array_equal(game0.grid, game1.grid))

    game.state = (2, 1)
    print(game.step(1))  # wall

    game.state = (4, 3)
    print(game.step(1))  # trap

    game.state = (0, 5)
    print(game.step(1))  # small treasure

    game.state = (7, 6)
    print(game.step(1))  # big treasure

    game.reset()
    game.steps = 49
    print(game.step(1))  # truncation




