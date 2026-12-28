"""Run with python -m tests.check_gui from the project root."""
import os
import random
import time
from collections import deque
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER","dummy")
import numpy as np
import pygame as pg
from experiments import Experiments
from training import Training
from gui.dashboard import Dashboard
from gui.model import Simulator
from gui.__main__ import main


def check(index):
    options = dict(map_id=index,n_episodes=500,learning_rate=.23,
                   discount_factor=.96,exploration_rate=.35,trap_penalty=-17)
    reference = Training(**options)
    visits = np.zeros((8,8),int)
    paths = deque(maxlen=4)
    game = reference.game
    reset,step = game.reset,game.step

    def start():
        state = reset()
        visits[state] += 1
        paths.append([state])
        return state

    def move(action):
        result = step(action)
        visits[result[0]] += 1
        paths[-1].append(result[0])
        return result

    random.seed(42)
    with patch.object(game,"reset",start),patch.object(game,"step",move):
        reference.train()
    expected = reference.evaluate()
    rng = random.getstate()
    m = Simulator()
    m.select(index)
    m.values = [23,96,35,5,-17,16]
    ui = Dashboard(m)
    down = pg.event.Event(pg.MOUSEBUTTONDOWN,button=1)
    ui.draw((-1,-1),0)
    random.seed(42)
    ui.pointer(down,(100,680))
    assert m.status == "Training"
    frames = 0
    deadline = time.monotonic()+30
    while m.busy:
        assert time.monotonic()<deadline
        ui.draw((424,206),0)
        ui.pointer(down,(52,321))
        assert m.values[0]==23
        frames += 1
        m.tick(.02)
    assert m.status=="Trained"
    np.testing.assert_array_equal(m.visits,visits)
    np.testing.assert_array_equal(m.q,reference.agent.q_table)
    assert list(m.rewards)==reference.episode_rewards
    assert list(m.outcomes)==reference.episode_treasures
    assert m.recent == tuple(zip(map(tuple,paths),m.outcomes[-4:]))
    np.testing.assert_allclose(m.average,np.convolve(m.rewards,np.ones(50)/50,"valid"),atol=1e-10)
    for rates,key in zip(m.rates,("small","big","none")):
        np.testing.assert_allclose(rates,[m.outcomes[j:j+100].count(key) for j in range(401)])
    for cell in np.ndindex(8,8):
        row = reference.agent.q_table[cell]
        best = tuple(np.where(row==row.max())[0]) if cell in m.trained else ()
        assert m.preferred(cell)==best
    for i,mode in enumerate(("Paths","Heatmap","Policy")):
        ui.pointer(down,(715+i*111,137))
        assert m.mode==mode
        ui.discovery = i==1
        with patch.object(ui,"label",wraps=ui.label) as labels:
            image = ui.draw((424,206) if i==2 else (-1,-1),0)
            if i==2:
                rendered = [call.args[0] for call in labels.call_args_list]
                assert all(f"{v:.5g}" in rendered for v in m.q[0,0])
                assert f"{visits[0,0]:,} visits" in rendered
        if index==3:
            pg.image.save(image,f"docs/screenshots/{mode.lower()}.png")
    ui.pointer(down,(100,740))
    assert (m.path,*m.result)==expected
    assert random.getstate()==rng
    np.testing.assert_array_equal(m.run.agent.q_table,m.q)
    assert m.run.agent.exploration_rate==.35
    for _ in range(101):
        m.tick(.1)
    assert m.status=="Completed"
    ui.discovery=False
    image=ui.draw((-1,-1),0)
    if index==3:
        pg.image.save(image,"docs/screenshots/dashboard.png")
    ui.pointer(down,(75+69*((index+1)%4),230))
    assert m.index==(index+1)%4 and not m.visits.any() and not m.result and not m.rewards
    m.values = [10,90,10,1,-10,4]
    ui.draw((-1,-1),0)
    ui.pointer(down,(100,680))
    assert m.status=="Training" and not m.visits.any()
    deadline = time.monotonic()+30
    while m.busy:
        assert time.monotonic()<deadline
        m.tick(.02)
        time.sleep(.005)
    ui.draw((-1,-1),0)
    assert m.status == "Trained" and len(m.rewards) == 100
    agent = m.run.agent
    assert (agent.learning_rate, agent.discount_factor, agent.exploration_rate) == (.1, .9, .1)
    assert m.run.game.trap_penalty == -10
    ui.pointer(down,(100,805))
    assert m.status=="Ready" and not m.visits.any() and not m.rewards
    result=Experiments().run_experiment("check",seed=42,**options)
    assert result["path"]==expected[0] and result["total_reward"]==expected[1]
    print(index,frames,"training frames",expected[1:])


if __name__=="__main__":
    pg.font.init()
    for index in range(4):
        check(index)
    model = Simulator()
    model.trained.add((0,0))
    model.q[0,0] = [1,2,2,0]
    assert model.preferred((0,0))==(1,2)
    pg.display.init()
    for key in (pg.K_F11,pg.K_ESCAPE,pg.K_ESCAPE):
        pg.event.post(pg.event.Event(pg.KEYDOWN,key=key))
    with patch.object(pg.display, "set_mode", wraps=pg.display.set_mode) as set_mode:
        main()
    assert [call.args[1] for call in set_mode.call_args_list] == [
        pg.RESIZABLE, pg.FULLSCREEN, pg.RESIZABLE
    ]
    print("Passed")
