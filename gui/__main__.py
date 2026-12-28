import pygame as pg
from .dashboard import Dashboard, SIZE
from .model import Simulator


def main():
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("AI Treasure Hunter | Q-learning simulator")
    w,h = pg.display.get_desktop_sizes()[0]
    scale = min(1,w*.96/1440,h*.9/900)
    window = pg.display.set_mode(tuple(round(n*scale) for n in SIZE),pg.RESIZABLE)
    model = Simulator()
    ui = Dashboard(model)
    fullscreen = False
    clock = pg.time.Clock()
    ui.draw((-1,-1),0)
    while True:
        dt = min(clock.tick(60)/1000,.1)
        frame = pg.Rect((0,0),SIZE).fit(window.get_rect())

        def logical(pos):
            return ((pos[0]-frame.x)*1440/max(1,frame.w),
                    (pos[1]-frame.y)*900/max(1,frame.h))

        for event in pg.event.get():
            if event.type == pg.KEYDOWN and (event.key == pg.K_F11 or
                                               (fullscreen and event.key == pg.K_ESCAPE)):
                if not fullscreen:
                    saved_size = window.get_size()
                    window = pg.display.set_mode((w,h),pg.FULLSCREEN)
                else:
                    window = pg.display.set_mode(saved_size,pg.RESIZABLE)
                fullscreen = not fullscreen
                frame = pg.Rect((0,0),SIZE).fit(window.get_rect())
                continue
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            if event.type in (pg.MOUSEBUTTONDOWN,pg.MOUSEBUTTONUP,pg.MOUSEMOTION):
                ui.pointer(event,logical(event.pos))
            if event.type == pg.WINDOWFOCUSLOST:
                ui.drag = None
        model.tick(dt)
        canvas = ui.draw(logical(pg.mouse.get_pos()),pg.time.get_ticks()/1000)
        window.fill("black")
        window.blit(canvas if frame.size == SIZE else pg.transform.smoothscale(canvas,frame.size),frame)
        pg.display.flip()


if __name__ == "__main__":
    main()
