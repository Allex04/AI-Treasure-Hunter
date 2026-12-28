"""Original tile artwork drawn at logical resolution."""
import math
import pygame as pg

CYAN = "#50e4df"
GOLD = "#ffca62"
GREEN = "#62e5a1"
RED = "#ff747e"
INK = "#09121f"


def sprite(surface, kind, x, y):
    def box(dx, dy, w, h, color, radius=4):
        pg.draw.rect(surface, color, (x+dx, y+dy, w, h), border_radius=radius)

    def poly(color, *pts):
        pg.draw.polygon(surface, color, [(x+a, y+b) for a, b in pts])

    def dot(dx, dy, radius, color):
        pg.draw.circle(surface, color, (x+dx, y+dy), radius)

    pg.draw.ellipse(surface, INK, (x-25, y+11, 50, 13))
    if kind == 1:
        for a, b, w in [(-32,-29,36),(6,-29,26),(-32,-3,20),(-10,-3,42)]:
            box(a,b,w,33,"#29384e")
            box(a,b,w,24,"#788fa9")
            box(a,b+3,w,21,"#50647e")
            box(a+4,b+5,w-9,3,"#607691")
    elif kind == 2:
        box(-27,10,54,10,"#9f394e")
        for a, b in [(-16,-11),(16,-11),(0,-24)]:
            poly(RED,(a-11,13),(a,b),(a+11,13))
            poly("#bf4157",(a,13),(a,b),(a+11,13))
            poly("#ffd1be",(a-4,b+13),(a,b),(a,b+13))
    elif kind == 3:
        poly(GREEN,(-24,-6),(-13,-19),(13,-19),(24,-6),(0,21))
        poly("#1d9976",(-24,-6),(24,-6),(0,21))
        poly(GREEN,(-10,-6),(10,-6),(0,21))
        poly("#cdffe6",(-10,-6),(0,-19),(10,-6))
    elif kind == 4:
        box(-25,-20,50,42,"#a76728",8)
        box(-25,-21,50,37,GOLD,8)
        box(-19,-16,38,28,"#bc712d")
        for a in (-16,10):
            box(a,-19,6,34,"#ffe89a")
        box(-25,-5,50,6,INK,1)
        box(-7,-6,14,14,GOLD)
        dot(0,0,3,INK)
        for a,b in [(24,-25),(-27,-15)]:
            poly("#fff3ab",(a,b-7),(a+2,b-2),(a+6,b),(a+2,b+2),(a,b+7),(a-2,b+2),(a-6,b),(a-2,b-2))
    elif kind == "bot":
        box(-2,-24,4,10,CYAN)
        dot(0,-25,4,CYAN)
        box(-25,-6,50,15,"#279fae")
        box(-20,-17,40,36,"#55bcca",12)
        box(-20,-18,40,32,"#defbff",12)
        box(-16,-12,32,21,INK,9)
        for a in (-9,5):
            box(a,-6,5,10,CYAN)


def center(cell):
    r, c = cell
    return 424+c*80, 206+r*80


def heat(value, peak):
    if not value:
        return pg.Color("#122134")
    intensity = math.sqrt(value/max(1,peak))
    return pg.Color("#22445e").lerp("#62f4db", intensity)


def arrows(surface, cell, actions):
    x,y = center(cell)
    if not actions:
        pg.draw.circle(surface,"#9baec1",(x,y),5,1)
    for i in actions:
        d = pg.Vector2([(0,-1),(1,0),(0,1),(-1,0)][i])
        side = d.rotate(90)*7
        origin = pg.Vector2(x,y)
        tip = origin+d*29
        for color,w in [(INK,7),(CYAN,3)]:
            pg.draw.line(surface,color,origin+d*5,tip,w)
            pg.draw.lines(surface,color,False,[tip-d*8+side,tip,tip-d*8-side],w)


def trails(surface, recent):
    for i,(path,outcome) in enumerate(recent):
        layer = pg.Surface((640,640),pg.SRCALPHA)
        color = pg.Color({"big":GOLD,"small":GREEN,"none":RED}[outcome])
        newest = i == len(recent)-1
        color.a = 220 if newest else 105
        points = [(x-384+6*i-9,y-166+6*i-9) for x,y in map(center,path)]
        pg.draw.lines(layer,color,False,points,5 if newest else 3)
        surface.blit(layer,(384,166))


def board(surface, model, time):
    peak = model.visits.max()
    for r, row in enumerate(model.grid):
        for c, kind in enumerate(row):
            x, y = center((r,c))
            color = ["#192c40","#24364b","#402333","#143937","#403321"][kind]
            if model.mode == 'Heatmap' and kind != 1:
                color = heat(model.visits[r,c],peak)
            tile = pg.Rect(x-38,y-38,76,76)
            pg.draw.rect(surface, color, tile, border_radius=10)
            edge = ["#253e54","#37485f","#8a4052","#23705a","#896936"][kind]
            pg.draw.rect(surface, edge, tile, 1, border_radius=10)
            if kind in (3,4) and model.result and model.path[-1] == (r,c) and model.mode == 'Paths':
                chest = pg.Surface((76,76),pg.SRCALPHA)
                sprite(chest,kind,38,38)
                surface.blit(pg.transform.smoothscale(chest,(54,54)),(x-12,y-12))
            elif kind:
                sprite(surface,kind,x,y)
            elif (r,c) == (0,0) and model.mode == 'Paths':
                pg.draw.circle(surface,CYAN,(x,y),22,2)
            else:
                pg.draw.circle(surface,edge,(x,y),2)

            if model.mode == "Policy" and kind in (0,2):
                arrows(surface,(r,c),model.preferred((r,c)))

    if model.mode != "Paths":
        return
    if not model.result and model.trails:
        trails(surface,model.recent)
    points = list(map(center,model.path))
    step = int(model.position)
    t = model.position-step
    t = t*t*(3-2*t)
    pos = pg.Vector2(points[step]).lerp(points[min(step+1,len(points)-1)],t)
    for i, (a,b) in enumerate(zip(points, points[1:])):
        if i <= step and model.position:
            pg.draw.line(surface,CYAN,a,b if i < step else pos,4)
            pg.draw.circle(surface,CYAN,a,6)
            pg.draw.circle(surface,INK,a,3)
    x,y = round(pos.x),round(pos.y)
    arrival = 0
    if model.result and model.result[2]:
        if step == len(points)-1:
            arrival = 1
        elif step == len(points)-2:
            arrival = t
    size = round(64-22*arrival)
    bot = pg.Surface((64,64),pg.SRCALPHA)
    pg.draw.circle(bot,"#103341",(32,32),30)
    pg.draw.circle(bot,CYAN,(32,32),30,2)
    sprite(bot,"bot",32,32+round(2*math.sin(time*3)))
    offset = round(16*arrival)+size//2
    surface.blit(pg.transform.smoothscale(bot,(size,size)),(x-offset,y-offset))
