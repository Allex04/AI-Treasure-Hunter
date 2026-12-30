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
        self.show_epsilon = False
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
        if enabled:
            self.buttons[area.topleft] = (area,action)
        fill = ("#81fff2" if hover else CYAN) if active else (TRACK if hover else EDGE)
        text_color = INK if active else WHITE
        if not enabled:
            fill = "#154047" if active else "#19283b"
            text_color = CYAN if active else MUTED
        self.box(x,y,w,h,fill,10)
        self.label(title,x+w//2,y+h//2,17,text_color,True,"center")

    def sliders(self):
        m = self.model
        if m.vi:
            return [(1,321),(4,381),(5,441)]
        if m.decay:
            return [(i,302+46*j) for j,i in enumerate((0,1,2,6,7,3,4,5))]
        return [(i,321+i*60) for i in range(6)]

    def bounds(self,i):
        if self.model.vi and i == 1:
            return 0,99
        if i == 7:
            return 0,self.model.values[2]
        return SLIDERS[i][2:4]

    def change(self,x):
        i = self.drag
        m = self.model
        if m.busy and i != 5:
            return
        low, high = self.bounds(i)
        value = round(low+(high-low)*max(0,min(1,(x-52)/268)))
        settings, index = (m.values,i) if i < 6 else (m.decay_settings,i-6)
        if settings[index] != value:
            settings[index] = value
            if i == 2 and m.decay:
                m.decay_settings[1] = min(m.decay_settings[1], value)
            if i != 5:
                changed = self.model.run is not None or self.model.notice
                self.model.reset()
                if changed:
                    self.model.notice = "Solve again" if m.vi else "Settings changed - retrain"

    def pointer(self,event,point):
        x,y = point
        if event.type == pg.MOUSEBUTTONUP:
            self.drag = None
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            for area,action in self.buttons.values():
                if area.collidepoint(point):
                    action()
                    return
            for i,track in self.sliders():
                if self.model.busy and i != 5:
                    continue
                if 43 <= x <= 329 and abs(y-track)<14:
                    self.drag = i
        if self.drag is not None:
            self.change(x)

    def controls(self):
        m = self.model
        self.panel(28,108,316,764)
        if m.vi:
            self.label("Solver settings",52,145,22,WHITE,True)
            self.label("Discount range: 0 to 0.99",52,505,17,MUTED)
            self.label("Solve to inspect the best moves",52,553,16)
            self.label("and the value of each cell.",52,577,16)
        else:
            self.button((39,122,147,40),"Constant Epsilon",lambda:m.schedule(False),not m.decay,not m.busy)
            self.button((191,122,142,40),"Epsilon Decay",lambda:m.schedule(True),m.decay,not m.busy)
        self.label(f"Map {m.index:02}   /   {NAMES[m.index]}",52,188,17,MUTED,True)
        for i in range(4):
            self.button((52+i*69,211,61,40),f"0{i}",lambda i=i:m.select(i),m.index==i,not m.busy)
        a,g,e,n,p,s = m.values
        values = [f"{v/100:.2f}" for v in (a,g,e)] + [f"{n*100:,}",str(p),f"{s/4:g}x"]
        values.extend([f"{m.decay_settings[0]/1000:.3f}",f"{m.decay_settings[1]/100:.2f}"])
        raw = m.values + m.decay_settings
        for i,y in self.sliders():
            name,alias,_,_,_,tip = SLIDERS[i]
            low,high = self.bounds(i)
            if i == 2 and m.decay:
                name,alias = "Initial epsilon",""
            accent = TRACK if m.busy and i != 5 else CYAN
            self.label(name,52,y-26)
            if alias:
                self.label(alias,184,y-26,15,MUTED)
            self.label(values[i],320,y-26,17,CYAN,True,"midright")
            w = round(268*(raw[i]-low)/max(1,high-low))
            self.box(52,y-3,268,6,TRACK)
            self.box(52,y-3,w,6,accent)
            hover = pg.Rect(42,y-41,288,54).collidepoint(self.mouse)
            if hover:
                self.tip = 'Available after this run' if m.busy and i != 5 else tip
            pg.draw.circle(self.canvas,accent,(52+w,y),10 if hover else 8)
            pg.draw.circle(self.canvas,INK,(52+w,y),4)
        self.button((52,661,268,48),"Solve Map" if m.vi else "Train Agent",m.train,not m.busy,not m.busy)
        self.button((52,721,268,48),"Evaluate Policy" if m.vi else "Evaluate Agent",m.evaluate,enabled=m.status in ("Trained","Solved","Completed"))
        self.button((52,781,268,48),"Reset",m.reset,enabled=not m.busy)
        self.label(m.notice,186,849,15,GOLD,True,"center")

    def solver_summary(self):
        m = self.model
        self.panel(1064,108,348,314)
        self.label("Value Iteration",1088,144,21,WHITE,True)
        start = "-" if not m.iterations else f"{m.state_values[0,0]:.4f}"
        for i,(title,value) in enumerate([
            ("Discount factor",f"{m.values[1]/100:.2f}"),
            ("Iterations",m.iterations or "-"),
            ("Start value",start),
            ("Tolerance",f"{m.run.tolerance:g}" if m.run else "-")]):
            y = 210+i*54
            self.label(title,1088,y,17,MUTED)
            self.label(value,1388,y,19,CYAN,True,"midright")
        self.panel(1064,438,348,239)
        self.label("Reading the policy",1088,475,20,WHITE,True)
        for i,line in enumerate([
            "Values show the best discounted",
            "return from each cell. Treasure",
            "rewards are paid on entry.",
            "Arrows show all best moves.",
            "Playback takes the first tied move",
            "in order: up, right, down, left."]):
            self.label(line,1088,514+i*26,16,MUTED)

    def training_summary(self):
        m = self.model
        total = m.total
        count = len(m.rewards)
        small, big = m.outcomes.count("small"), m.outcomes.count("big")
        self.panel(1064,108,348,314)
        self.label("Training",1088,144,21,WHITE,True)
        epsilon = m.epsilons[-1] if m.epsilons else m.values[2]/100
        self.label(f"Epsilon  {epsilon:.4f}",1388,144,16,CYAN,True,"midright")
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

    def analytics(self):
        m = self.model
        if m.vi:
            self.solver_summary()
        else:
            self.training_summary()
        self.panel(1064,693,348,179)
        self.label("Evaluation",1088,727,21,WHITE,True)
        reward,steps,treasure = m.result or ("-","-","-")
        if m.status == "Evaluating":
            self.label(f"Playback  {int(m.position)}/{steps}",1388,727,14,CYAN,True,"midright")
        discounted = "-" if m.discounted_return is None else f"{m.discounted_return:.3f}"
        self.label("Discounted return",1088,845,16,MUTED)
        self.label(discounted,1388,845,19,CYAN,True,"midright")
        for i,(title,value,color) in enumerate([("Total reward",reward,CYAN),("Steps",steps,WHITE),("Treasure",(treasure or "none").title(),GOLD if treasure=="big" else GREEN if treasure=="small" else WHITE)]):
            x = 1135+i*101
            self.label(value,x,770,24,color,True,"center")
            self.label(title,x,800,16,MUTED,False,"center")

    def select_chart(self, index):
        self.discovery = index == 1
        self.show_epsilon = index == 2

    def chart(self):
        m = self.model
        self.panel(1064,438,348,239)
        for i,name in enumerate(("Reward","Discovery","Epsilon")):
            active = (2 if self.show_epsilon else int(self.discovery)) == i
            self.button((1076+i*109,450,104,34),name,lambda i=i:self.select_chart(i),active)
        key = (m.messages,len(m.rewards),self.discovery,self.show_epsilon)
        area = pg.Rect(1070,488,336,180)
        if key == self.chart_key:
            self.canvas.blit(self.cached_chart,area)
            return
        n = len(m.rewards)
        if self.show_epsilon:
            low,high = 0,1
            series = [(m.epsilons,CYAN)]
            self.label("Epsilon used per episode",1088,503,15,MUTED)
        elif self.discovery:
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
            self.label("Waiting for 100 episodes" if self.discovery else "Train to see data",1259,551,15,WHITE,False,"center")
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
        info = f"{m.visits[cell]:,} visits"
        if m.vi:
            info = "Unsolved" if not m.iterations else f"V = {m.state_values[cell]:.5g}"
        self.label(info,320,289,16,CYAN,True,"midright")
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
        if m.vi and kind not in (3,4):
            description = "Unsolved"
        self.label(" / ".join(ACTIONS[i] for i in best) or description,52,594,16,CYAN,True)

    def legend(self):
        m = self.model
        if m.vi:
            caption = {"Values":"State values   /   Expected discounted return",
                       "Policy":"Optimal moves   /   Multiple arrows indicate a tie",
                       "Paths":"Evaluation path"}[m.mode]
            self.label(caption if m.iterations else "Solve the map to view results",391,837,17,MUTED)
        elif m.mode == "Heatmap":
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
        self.button((455,32,144,44),"Q-Learning",lambda:m.algorithm(False),not m.vi,not m.busy)
        self.button((606,32,164,44),"Value Iteration",lambda:m.algorithm(True),m.vi,not m.busy)
        self.controls()
        self.panel(360,108,688,764)
        self.label(f"Map {m.index:02}   /   {NAMES[m.index]}",386,137,19,WHITE,True)
        for i,mode in enumerate(("Paths","Values" if m.vi else "Heatmap","Policy")):
            self.button((694+i*111,119,106,36),mode,lambda mode=mode:setattr(m,"mode",mode),m.mode==mode)
        board(self.canvas,m,time)
        if m.mode == "Values" and m.iterations:
            for r,row in enumerate(m.grid):
                for c,kind in enumerate(row):
                    if kind == 1:
                        continue
                    x,y = 424+c*80,206+r*80
                    if kind:
                        y += 25
                    self.box(x-33,y-11,66,23,INK)
                    self.label(f"{m.state_values[r,c]:.2f}",x,y,16,CYAN,True,"center")
        self.legend()
        self.analytics()
        self.inspect()
        if self.tip and self.drag is None:
            y = mouse[1]-48
            w = font(16,False).size(self.tip)[0]+28
            self.box(48,y,w,40,WHITE)
            self.label(self.tip,62,y+20,16,INK)
        return self.canvas
