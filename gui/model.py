"""Worker bridge. Only the worker accesses Training until the final snapshot."""
from collections import deque
from queue import SimpleQueue, Empty
from threading import Thread
import numpy as np
from maps import MAPS
from enviroment import TreasureHunter
from value_iteration import ValueIteration
from training import Training

NAMES = ("Open field", "Trap crossing", "Winding maze", "Forked trail")
ACTIONS = ("Up", "Right", "Down", "Left")
SLIDERS = [
    ("Learning rate", "Alpha", 0, 100, 10, "How much each new experience changes the agent's estimates."),
    ("Discount factor", "Gamma", 0, 100, 90, "Higher values give future rewards more weight."),
    ("Exploration", "Epsilon", 0, 100, 10, "Chance of trying a random move during training."),
    ("Episodes", "", 1, 50, 10, "How many attempts the agent gets to learn."),
    ("Trap penalty", "", -50, 0, -10, "Points lost when stepping onto a trap."),
    ("Animation speed", "", 1, 16, 4, "Changes playback speed only."),
    ("Decay multiplier", "", 900, 1000, 997, "Multiply epsilon by this factor after each episode."),
    ("Minimum epsilon", "", 0, 100, 5, "Exploration stops decreasing at this probability."),
]


def solve_worker(solver, messages):
    try:
        iterations = solver.solve()
        env = solver.env
        actions = np.zeros((*env.grid.shape, env.n_actions))
        for cell in np.ndindex(env.grid.shape):
            if env.grid[cell] != 1 and not env.is_terminal(cell):
                actions[cell] = [solver.get_action_value(cell, a) for a in range(env.n_actions)]
        messages.put((iterations, solver.v_table.copy(), actions))
    except Exception as error:
        messages.put(error)


def rolling(data, window):
    sums = np.cumsum(np.r_[0., data])
    return (sums[window:] - sums[:-window]) / window


def train_worker(run, messages):
    visits = np.zeros((8, 8), dtype=int)
    trained = set()
    recent = deque(maxlen=4)

    def report(path, treasure):
        for cell in path:
            visits[cell] += 1
        trained.update(path[:-1])
        recent.append((tuple(path), treasure))
        n = len(run.episode_rewards)
        if n % 50 == 0 or n == run.n_episodes:
            messages.put((trained.copy(), visits.copy(), tuple(recent), run.agent.q_table.copy(),
                          tuple(run.episode_rewards), tuple(run.episode_treasures),
                          tuple(run.episode_epsilons)))

    try:
        run.train(report)
    except Exception as error:
        messages.put(error)


class Simulator:
    def __init__(self):
        self.values = [item[4] for item in SLIDERS[:6]]
        self.decay_settings = [item[4] for item in SLIDERS[6:]]
        self.vi = False
        self.decay = False
        self.other_epsilon = 100
        self.mode = "Paths"
        self.trails = True
        self.status = 'Ready'
        self.select(3)

    @property
    def busy(self):
        return self.status in ("Training", "Solving", "Evaluating")

    @property
    def total(self):
        return self.values[3]*100

    def algorithm(self, vi):
        if self.busy or self.vi == vi:
            return
        self.vi = vi
        if vi:
            self.values[1] = min(self.values[1], 99)
        self.mode = "Values" if vi else "Paths"
        self.reset()

    def schedule(self, decay):
        if self.busy or self.vi or self.decay == decay:
            return
        self.decay = decay
        self.values[2], self.other_epsilon = self.other_epsilon, self.values[2]
        self.reset()

    def select(self, index):
        if self.busy:
            return
        self.index = index
        self.grid = MAPS[index]
        self.reset()

    def reset(self):
        self.status = "Ready"
        self.notice = ""
        self.run = None
        self.messages = SimpleQueue()
        self.path = [(0,0)]
        self.position = 0
        self.result = None
        self.discounted_return = None
        self.epsilons = ()
        self.iterations = 0
        self.state_values = None
        self.trained = set()
        self.visits = np.zeros((8,8), dtype=int)
        self.q = np.zeros((8,8,4))
        self.recent = self.rewards = self.outcomes = ()
        self.average = []
        self.rates = ()

    def train(self):
        if self.busy:
            return
        self.reset()
        a,g,e,_,penalty,_ = self.values
        if self.vi:
            env = TreasureHunter(map_id=self.index, trap_penalty=penalty)
            self.run = ValueIteration(env, discount_factor=g/100)
            self.status = "Solving"
            Thread(target=solve_worker, args=(self.run, self.messages), daemon=True).start()
            return
        self.run = Training(map_id=self.index, n_episodes=self.total,
                            learning_rate=a/100, discount_factor=g/100,
                            exploration_rate=e/100, trap_penalty=penalty,
                            use_epsilon_decay=self.decay,
                            epsilon_decay=self.decay_settings[0]/1000,
                            min_epsilon=self.decay_settings[1]/100)
        self.status = "Training"
        Thread(target=train_worker,args=(self.run,self.messages),daemon=True).start()

    def evaluate(self):
        if self.status not in ("Trained","Solved","Completed"):
            return
        self.mode = 'Paths'
        if self.vi:
            self.path, reward, self.discounted_return = self.run.evaluate()
            kind = self.run.env.grid[self.path[-1]]
            self.result = [reward, len(self.path)-1, {3: "small", 4: "big"}.get(kind, "")]
        else:
            self.path, *self.result = self.run.evaluate()
            self.discounted_return = self.run.discounted_return
        self.position = 0
        self.status = "Evaluating"

    def tick(self, dt):
        if self.status in ("Training", "Solving"):
            snapshot = None
            try:
                while True:
                    snapshot = self.messages.get_nowait()
            except Empty:
                pass
            if isinstance(snapshot, Exception):
                self.reset()
                self.notice = "Solve failed" if self.vi else "Training failed"
                print(snapshot)
            elif snapshot is not None and self.vi:
                self.iterations, self.state_values, self.q = snapshot
                self.status = "Solved"
            elif snapshot is not None:
                self.trained,self.visits,self.recent,self.q,self.rewards,self.outcomes,self.epsilons = snapshot
                self.average = rolling(self.rewards,50)
                outcomes = np.asarray(self.outcomes)
                self.rates = tuple(100*rolling(outcomes == key,100)
                                   for key in ("small","big","none"))
                if len(self.rewards) == self.total:
                    self.status = "Trained"
        elif self.status == "Evaluating":
            self.position = min(len(self.path)-1,self.position+dt*self.values[5])
            if self.position == len(self.path)-1:
                self.status = "Completed"

    def preferred(self, cell):
        r,c = cell
        if self.grid[r][c] in (1,3,4):
            return ()
        if self.vi and self.state_values is None:
            return ()
        if not self.vi and (cell not in self.trained or not self.values[0]):
            return ()
        row = self.q[cell]
        return tuple(np.flatnonzero(row == row.max()))
