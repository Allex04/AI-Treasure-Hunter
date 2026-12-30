"""Small deterministic checks for exploration schedules and GUI planning."""
import os
import random
import time
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np
import pygame as pg

from enviroment import TreasureHunter
from gui.dashboard import Dashboard
from gui.model import Simulator
from training import Training
from value_iteration import ValueIteration


class ScheduleTests(unittest.TestCase):
    def test_decay_floor_and_evaluation(self):
        run = Training(n_episodes=5, exploration_rate=.8, use_epsilon_decay=True,
                       epsilon_decay=.5, min_epsilon=.15, discount_factor=.75)
        actual = []
        run.train(lambda *_: actual.append(run.agent.exploration_rate))
        self.assertEqual(run.episode_epsilons, [.8, .4, .2, .15, .15])
        self.assertEqual(actual, [.4, .2, .15, .15, .15])
        before = run.agent.q_table.copy()
        path, reward, steps, _ = run.evaluate()
        self.assertEqual(run.agent.exploration_rate, .15)
        self.assertEqual(len(run.episode_epsilons), 5)
        np.testing.assert_array_equal(run.agent.q_table, before)
        rewards = [run.game.wall_penalty if a == b else
                   {0: -1, 2: -10, 3: 10, 4: 30}[run.game.grid[b]]
                   for a, b in zip(path, path[1:])]
        self.assertEqual(steps, len(rewards))
        self.assertEqual(reward, sum(rewards))
        self.assertAlmostEqual(run.discounted_return,
                               sum(.75**i * r for i, r in enumerate(rewards)))

    def test_defaults_and_disabled(self):
        decay = Training(n_episodes=2, use_epsilon_decay=True)
        decay.train()
        self.assertEqual(decay.episode_epsilons, [1., .997])
        self.assertEqual(decay.min_epsilon, .05)
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                random.seed(41)
                run = Training(n_episodes=20, exploration_rate=.2,
                               use_epsilon_decay=enabled, epsilon_decay=1 if enabled else .5)
                run.train()
                self.assertEqual(run.episode_epsilons, [.2]*20)
                if enabled:
                    np.testing.assert_array_equal(run.agent.q_table, baseline)
                else:
                    baseline = run.agent.q_table.copy()
        with self.assertRaises(ValueError):
            Training(use_epsilon_decay=True, exploration_rate=.1, min_epsilon=.2)

    def test_resume_after_evaluation(self):
        run = Training(n_episodes=1, use_epsilon_decay=True, discount_factor=1)
        run.train()
        _, reward, _, _ = run.evaluate()
        self.assertEqual(run.discounted_return, reward)
        run.train()
        self.assertEqual(run.episode_epsilons, [1., .997])

    def test_gamma_range(self):
        for gamma in (-.01, 1, 1.01):
            with self.assertRaises(ValueError):
                ValueIteration(TreasureHunter(), discount_factor=gamma)
        solver = ValueIteration(TreasureHunter(), discount_factor=0)
        solver.solve()
        self.assertEqual(solver.evaluate()[2], solver.v_table[0, 0])


class GuiTests(unittest.TestCase):
    def setUp(self):
        pg.font.init()
        self.m = Simulator()
        self.ui = Dashboard(self.m)

    def click(self, x, y):
        self.ui.draw((-1, -1), 0)
        for event in (pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP):
            self.ui.pointer(pg.event.Event(event, button=1), (x, y))

    def wait(self, expected):
        deadline = time.monotonic() + 15
        while self.m.busy:
            self.assertLess(time.monotonic(), deadline)
            self.m.tick(.05)
            time.sleep(.002)
        self.assertEqual(self.m.status, expected)

    def test_decay_controls(self):
        self.click(255, 140)
        m = self.m
        self.assertTrue(m.decay)
        self.assertEqual(m.values[2], 100)
        self.assertEqual(m.decay_settings, [997, 5])
        self.click(186, 394)
        self.click(186, 440)
        self.click(186, 486)
        self.click(52, 532)
        self.click(1300, 465)
        self.click(100, 681)
        self.wait("Trained")
        self.ui.draw((-1, -1), 0)
        self.assertTrue(self.ui.show_epsilon)
        self.assertEqual(m.epsilons, tuple(m.run.episode_epsilons))
        self.assertEqual(len(m.epsilons), 100)
        self.assertEqual(m.epsilons[:2], (.5, .475))
        self.assertEqual(m.epsilons[-1], .25)
        self.click(100, 140)
        self.assertEqual(m.values[2], 10)
        self.assertFalse(m.epsilons)

    def test_value_iteration(self):
        m = self.m
        m.values[1] = 100
        self.click(680, 55)
        self.assertTrue(m.vi)
        self.assertEqual(m.values[1], 99)
        for index in range(4):
            self.click(75+69*index, 230)
            self.assertIsNone(m.state_values)
            self.click(100, 680)
            self.wait("Solved")
            reference = ValueIteration(TreasureHunter(map_id=index), .99)
            self.assertEqual(m.iterations, reference.solve())
            np.testing.assert_array_equal(m.state_values, reference.v_table)
            for cell in np.ndindex(8, 8):
                if reference.env.grid[cell] in (0, 2):
                    self.assertIn(reference.get_best_action(cell), m.preferred(cell))
                else:
                    self.assertFalse(m.preferred(cell))
            for x, mode in [(850, "Values"), (950, "Policy")]:
                self.click(x, 135)
                self.assertEqual(m.mode, mode)
                self.ui.draw((424, 206), 0)
            self.click(100, 740)
            path, reward, discounted = reference.evaluate()
            self.assertEqual(m.path, path)
            self.assertEqual(m.result[:2], [reward, len(path)-1])
            self.assertEqual(m.discounted_return, discounted)
            self.assertAlmostEqual(discounted, m.state_values[0, 0])
            m.tick(.1)
            self.ui.draw((-1, -1), 0)
            m.tick(100)
            self.assertEqual(m.status, "Completed")
        self.click(520, 55)
        self.assertFalse(m.vi)
        self.assertIsNone(m.result)


if __name__ == "__main__":
    unittest.main()
