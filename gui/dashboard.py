"""Pygame dashboard and pointer controls."""
from functools import lru_cache
from .board import heat
import pygame as pg
from .board import board, sprite, CYAN, GREEN, GOLD, RED, INK
from .model import SLIDERS, NAMES, ACTIONS

SIZE = (1440,900)
WHITE = "#edf6ff"
MUTED = "#c3d3e6"
PANEL = "#101e30"
EDGE = "#243850"
TRACK = "#31485e"


@lru_cache(None)
def font(size, bold):
    return pg.font.SysFont("segoeui,dejavusans,arial", size, bold)


class Dashboard:
    def __init__(self, model):
        self.model = model
        self.canvas = pg.Surface(SIZE)
        self.drag = None
        self.discovery = False
        self.chart_key = None
        self.buttons = {}

    def label(self, value, x, y, size=17, color=WHITE, bold=False, align="midleft"):
        img = font(size,bold).render(str(value),True,color)
        self.canvas.blit(img,img.get_rect(**{align:(x,y)}))

    def box(self,x,y,w,h,color,r=8,width=0):
        pg.draw.rect(self.canvas,color,(x,y,w,h),width,border_radius=r)

    def panel(self,x,y,w,h):
        self.box(x,y,w,h,PANEL,18)
        self.box(x,y,w,h,EDGE,18,1)

    def button(self,rect,title,action,active=False,enabled=True):
        x,y,w,h = rect
        area = pg.Rect(rect)
        hover = area.collidepoint(self.mouse) and enabled
        if not enabled:
            active = False
        if enabled:
            self.buttons[area.topleft] = (area,action)
        fill = ("#81fff2" if hover else CYAN) if active else (TRACK if hover else EDGE)
        self.box(x,y,w,h,fill if enabled else "#19283b",10)
        self.label(title,x+w//2,y+h//2,17,INK if active else WHITE if enabled else MUTED,True,"center")

    def change(self,x):
        i = self.drag
        low, high = SLIDERS[i][2:4]
        value = round(low+(high-low)*max(0,min(1,(x-52)/268)))
        if self.model.values[i] != value:
            self.model.values[i] = value
            if i != 5:
                changed = self.model.run is not None or self.model.notice
                self.model.reset()
                if changed:
                    self.model.notice = "Settings changed - retrain"

    def pointer(self,event,point):
        x,y = point
        if event.type == pg.MOUSEBUTTONUP:
            self.drag = None
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            for area,action in self.buttons.values():
                if area.collidepoint(point):
                    action()
                    return
            for i in range(len(SLIDERS)):
                if self.model.busy and i != 5:
                    continue
                if 43 <= x <= 329 and abs(y-321-i*60)<14:
                    self.drag = i
        if self.drag is not None:
            self.change(x)

    def controls(self):
        m = self.model
        self.panel(28,108,316,764)
        self.label("Agent settings",52,145,22,WHITE,True)
        self.label(f"Map {m.index:02}   /   {NAMES[m.index]}",52,188,17,MUTED,True)
        for i in range(4):
            self.button((52+i*69,211,61,40),f"0{i}",lambda i=i:m.select(i),m.index==i,not m.busy)
        a,g,e,n,p,s = m.values
        values = [f"{v/100:.2f}" for v in (a,g,e)] + [f"{n*100:,}",str(p),f"{s/4:g}x"]
        for i,(name,alias,low,high,_,tip) in enumerate(SLIDERS):
            y = 321+i*60
            accent = TRACK if m.busy and i != 5 else CYAN
            self.label(name,52,y-26)
            if alias:
                self.label(alias,184,y-26,15,MUTED)
            self.label(values[i],320,y-26,17,CYAN,True,"midright")
            w = round(268*(m.values[i]-low)/(high-low))
            self.box(52,y-3,268,6,TRACK)
            self.box(52,y-3,w,6,accent)
            hover = pg.Rect(42,y-41,288,54).collidepoint(self.mouse)
            if hover:
                self.tip = 'Available after this run' if m.busy and i != 5 else tip
            pg.draw.circle(self.canvas,accent,(52+w,y),10 if hover else 8)
            pg.draw.circle(self.canvas,INK,(52+w,y),4)
        self.button((52,661,268,48),"Train Agent",m.train,not m.busy,not m.busy)
        self.button((52,721,268,48),"Evaluate Agent",m.evaluate,enabled=m.status in ("Trained","Completed"))
        self.button((52,781,268,48),"Reset",m.reset,enabled=not m.busy)
        self.label(m.notice,186,849,15,GOLD,True,"center")

    def analytics(self):
        m = self.model
        total = m.total
        count = len(m.rewards)
        small, big = m.outcomes.count("small"), m.outcomes.count("big")
        self.panel(1064,108,348,314)
        self.label("Training progress",1088,144,21,WHITE,True)
        self.label("Episodes",1088,189,17,MUTED)
        self.label(f"{count:,} / {total:,}",1388,189,18,WHITE,True,"midright")
        self.box(1088,211,300,8,TRACK)
        self.box(1088,211,int(300*count/total),8,CYAN)
        for i,(name,num,color) in enumerate([("Small treasure",small,GREEN),("Big treasure",big,GOLD),("Failed",count-small-big,RED)]):
            y = 251+i*36
            pg.draw.circle(self.canvas,color,(1094,y),5)
            self.label(name,1110,y)
            self.label(f"{num:,}",1310,y,17,WHITE,True,"midright")
            self.label(f"{num/count:.1%}" if count else "-",1388,y,17,color,True,"midright")
        self.box(1088,350,300,1,EDGE)
        self.label("Success rate",1088,384,18)
        self.label(f"{(small+big)/count:.1%}" if count else "-",1388,382,27,CYAN,True,"midright")

        self.chart()
        self.panel(1064,693,348,179)
        self.label("Evaluation",1088,727,21,WHITE,True)
        reward,steps,treasure = m.result or ("-","-","-")
        if m.status == "Evaluating":
            self.label(f"Playback  {int(m.position)}/{steps}",1388,727,14,CYAN,True,"midright")
        for i,(title,value,color) in enumerate([("Total reward",reward,CYAN),("Steps",steps,WHITE),("Treasure",(treasure or "none").title(),GOLD if treasure=="big" else GREEN if treasure=="small" else WHITE)]):
            x = 1135+i*101
            self.label(value,x,786,27,color,True,"center")
            self.label(title,x,829,16,MUTED,False,"center")

    def chart(self):
        m = self.model
        self.panel(1064,438,348,239)
        self.button((1076,450,132,34),"Reward curve",lambda:setattr(self,"discovery",False),not self.discovery)
        self.button((1213,450,187,34),"Treasure discovery",lambda:setattr(self,"discovery",True),self.discovery)
        key = (m.messages,len(m.rewards),self.discovery)
        area = pg.Rect(1070,488,336,180)
        if key == self.chart_key:
            self.canvas.blit(self.cached_chart,area)
            return
        n = len(m.rewards)
        if self.discovery:
            low,high = 0,100
            series = zip(m.rates,(GREEN,GOLD,RED))
            self.label("Rate (%)  /  100 eps",1084,503,14,MUTED)
            for x,title,color in [(1220,"Small",GREEN),(1284,"Big",GOLD),(1330,"Failed",RED)]:
                self.label(title,x,503,14,color,True)
        else:
            low,high = min(m.rewards,default=-1),max(m.rewards,default=1)
            if low == high:
                low,high = low-1,high+1
            self.label("Reward",1088,503,15,MUTED)
            self.label("50-episode mean",1388,503,15,CYAN,True,"midright")
            series = [(m.rewards,"#6986a6"),(m.average,CYAN)]
        for i in range(3):
            y = 525+i*52
            self.label(f"{high-(high-low)*i/2:g}",1123,y,14,MUTED,False,"midright")
            self.box(1130,y,258,1,TRACK)
        for data,color in series:
            points = [(1130+round(257*(n-len(data)+i)/max(1,n-1)),
                       629-round(104*(v-low)/(high-low))) for i,v in enumerate(data)]
            if len(points)>1:
                pg.draw.lines(self.canvas,color,False,points,1 if data is m.rewards else 2)
            elif points:
                pg.draw.circle(self.canvas,color,points[0],3)
        if not n or (self.discovery and n<100):
            self.label("Waiting for 100 episodes" if self.discovery else "Train to see rewards",1259,551,15,WHITE,False,"center")
        self.label("1" if n else "-",1130,649,14,MUTED)
        self.label("Episode",1259,649,14,MUTED,False,"center")
        self.label(n or "-",1388,649,14,MUTED,False,"midright")
        self.cached_chart = self.canvas.subsurface(area).copy()
        self.chart_key = key

    def inspect(self):
        x,y = self.mouse
        if not (384<=x<1024 and 166<=y<806):
            return
        m = self.model
        cell = r,c = int((y-166)//80),int((x-384)//80)
        kind = m.grid[r][c]
        if kind == 1:
            return
        self.box(386+c*80,168+r*80,76,76,WHITE,10,2)
        best = m.preferred(cell)
        self.panel(28,253,316,394)
        self.box(28,253,316,394,CYAN,18,1)
        self.label(f"State {cell}",52,289,21,WHITE,True)
        self.label(f"{m.visits[cell]:,} visits",320,289,16,CYAN,True,"midright")
        self.label("Action",52,334,15,MUTED)
        self.label("Q-value",320,334,15,MUTED,False,"midright")
        for i,name in enumerate(ACTIONS):
            y = 375+i*42
            color = CYAN if i in best else WHITE
            if i in best:
                self.box(43,y-18,286,36,"#153947")
            self.label(name,52,y,17,color,i in best)
            self.label(f"{m.q[cell][i]:.5g}",320,y,17,color,i in best,"midright")
        self.label("Preferred action(s)",52,555,16,MUTED)
        description = "Terminal" if kind in (3,4) else "Untrained" if m.visits[cell] else "Unvisited"
        self.label(" / ".join(ACTIONS[i] for i in best) or description,52,594,16,CYAN,True)

    def legend(self):
        m = self.model
        if m.mode == "Heatmap":
            peak = m.visits.max()
            self.label("Visits (square root)",391,837,16,MUTED,True)
            self.label("0",574,837)
            for i in range(240):
                self.box(600+i,830,1,14,heat(i if peak else 0,239),0)
            self.label(f"{peak:,}",852,837)
        elif m.mode == "Policy":
            self.label("Best moves   /   Multiple arrows = tie      Circle = untrained",390,837,17,MUTED)
        else:
            if not m.result:
                self.button((384,819,127,36),"Hide trails" if m.trails else "Show trails",lambda:setattr(m,"trails",not m.trails))
            else:
                self.label("Evaluation",391,837,17,CYAN,True)
            for x,title,color in [(534,"Failed",RED),(639,f"Trap {m.values[4]}",RED),(758,"Small +10",GREEN),(900,"Big +30",GOLD)]:
                if x==534 and m.result:
                    continue
                pg.draw.circle(self.canvas,color,(x,837),5)
                self.label(title,x+13,837,16,color,True)

    def draw(self,mouse,time):
        self.mouse,self.tip = mouse,None
        self.buttons.clear()
        m = self.model
        self.canvas.fill(INK)
        sprite(self.canvas,"bot",58,54)
        self.label("AI Treasure Hunter",100,38,30,WHITE,True)
        self.label("Reinforcement Learning Simulator",101,73,17,MUTED)
        self.label("F11   Fullscreen     /     Esc   Back or exit",1190,54,16,MUTED,True,"midright")
        self.box(1216,32,196,44,"#12353f",22)
        pg.draw.circle(self.canvas,CYAN,(1241,54),5)
        self.label(m.status,1260,54,18,CYAN,True)
        self.controls()
        self.panel(360,108,688,764)
        self.label(f"Map {m.index:02}   /   {NAMES[m.index]}",386,137,19,WHITE,True)
        for i,mode in enumerate(("Paths","Heatmap","Policy")):
            self.button((694+i*111,119,106,36),mode,lambda mode=mode:setattr(m,"mode",mode),m.mode==mode)
        board(self.canvas,m,time)
        self.legend()
        self.analytics()
        self.inspect()
        if self.tip and self.drag is None:
            y = mouse[1]-48
            w = font(16,False).size(self.tip)[0]+28
            self.box(48,y,w,40,WHITE)
            self.label(self.tip,62,y+20,16,INK)
        return self.canvas
