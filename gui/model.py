"""Worker bridge. Only the worker accesses Training until the final snapshot."""
from collections import deque
from queue import SimpleQueue, Empty
from threading import Thread
import numpy as np
from maps import MAPS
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
]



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
                          tuple(run.episode_rewards), tuple(run.episode_treasures)))

    try:
        run.train(report)
    except Exception as error:
        messages.put(error)


class Simulator:
    def __init__(self):
        self.values = [item[4] for item in SLIDERS]
        self.mode = "Paths"
        self.trails = True
        self.status = 'Ready'
        self.select(3)

    @property
    def busy(self):
        return self.status in ("Training", "Evaluating")

    @property
    def total(self):
        return self.values[3]*100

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
        self.run = Training(map_id=self.index, n_episodes=self.total,
                            learning_rate=a/100, discount_factor=g/100,
                            exploration_rate=e/100, trap_penalty=penalty)
        self.status = "Training"
        Thread(target=train_worker,args=(self.run,self.messages),daemon=True).start()

    def evaluate(self):
        if self.status not in ("Trained","Completed"):
            return
        self.mode = 'Paths'
        self.path, *self.result = self.run.evaluate()
        self.position = 0
        self.status = "Evaluating"

    def tick(self, dt):
        if self.status == "Training":
            snapshot = None
            try:
                while True:
                    snapshot = self.messages.get_nowait()
            except Empty:
                pass
            if isinstance(snapshot, Exception):
                self.reset()
                self.notice = "Training failed"
                print(snapshot)
            elif snapshot is not None:
                self.trained,self.visits,self.recent,self.q,self.rewards,self.outcomes = snapshot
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
        if self.grid[r][c] in (1,3,4) or cell not in self.trained or not self.values[0]:
            return ()
        row = self.q[cell]
        return tuple(np.flatnonzero(row == row.max()))
