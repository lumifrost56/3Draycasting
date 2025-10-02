import numpy as np
import pygame as pg
import time

# initialize pygame
pg.init()

# define basic things
width, height = 1280, 720
screen = pg.display.set_mode((width, height))
clock = pg.time.Clock()

# hide mouse
pg.mouse.set_visible(False)
pg.event.set_grab(True)

# rotation matrices
def rotXmat(ang):
    return np.array([
        [1, 0, 0],
        [0, np.cos(ang), -np.sin(ang)],
        [0, np.sin(ang), np.cos(ang)]
    ])
def rotYmat(ang):
    return np.array([
        [np.cos(ang), 0, np.sin(ang)],
        [0, 1, 0],
        [-np.sin(ang), 0, np.cos(ang)]
    ])

# moving matrices
def forward(yaw):
    return np.array([
        np.sin(yaw),
        0,
        np.cos(yaw)
    ])
def right(yaw):
    return np.array([
        np.cos(yaw),
        0,
        -np.sin(yaw)
    ])

# skeleton of a block
blockskl = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [1, 0, 1],
    [0, 0, 1],
    [0, 1, 0],
    [1, 1, 0],
    [1, 1, 1],
    [0, 1, 1]
])

# edges of a block
blockedges = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7]
]

# class that deines a point
class Point:
    def __init__(self, world, pos):
        self.world = world
        self.pos = np.array(pos, float)
        self.screenpos = np.zeros(2)
    def get_camera_pos(self):
        npos = self.pos - self.world.camera.pos
        R = rotYmat(self.world.camera.rot[1]) @ rotXmat(self.world.camera.rot[0])
        npos = R.T @ npos
        return npos
    def get_persp_proj_pos(self):
        npos = self.get_camera_pos()
        if npos[2] <= 0: return None
        nx = (self.world.camera.f * npos[0]) / npos[2]
        ny = (self.world.camera.f * npos[1]) / npos[2]
        npos = np.array([nx, ny])
        return npos
    def get_screen_pos(self):
        npos = self.get_persp_proj_pos()
        if npos is None: return None
        u = (width / 2) + npos[0]
        v = (height / 2) - npos[1]
        npos = np.array([u, v])
        self.screenpos = npos
        return npos
    def draw(self):
        npos = self.get_screen_pos()
        if npos is None: return
        pg.draw.circle(screen, "white", npos, 3)

# class that defines a block
class Block:
    def __init__(self, world, pos):
        self.world = world
        self.pos = np.array(pos, float)
        self.pts = blockskl + self.pos
        self.pts = [Point(self.world, pt) for pt in self.pts]
    def draw(self):
        for pt in self.pts: pt.draw()
        for i1, i2 in blockedges:
            pos1 = self.pts[i1].screenpos
            pos2 = self.pts[i2].screenpos
            if pos1 is None or pos2 is None: break
            pg.draw.line(screen, "gray", pos1, pos2, 2)

# class that defines the camera
class Camera:
    def __init__(self, world):
        self.world = world
        self.pos = np.zeros(3)
        self.rot = np.zeros(3)
        self.fov = np.deg2rad(80)
        self.f = height / (2 * np.tan(self.fov / 2))
        self.sensitivity = 0.0015
        self.speed = 5
        self.rdist = 5
    def update(self, dt):
        vel = np.zeros(3)
        keys = pg.key.get_pressed()
        if keys[pg.K_w]: vel += forward(self.rot[1])
        if keys[pg.K_s]: vel -= forward(self.rot[1])
        if keys[pg.K_a]: vel -= right(self.rot[1])
        if keys[pg.K_d]: vel += right(self.rot[1])
        if keys[pg.K_SPACE]: vel[1] += 1
        if keys[pg.K_LSHIFT]: vel[1] -= 1
        velmag = np.linalg.norm(vel)
        if velmag != 0: vel /= velmag
        self.pos += vel * self.speed * dt
        mx, my = pg.mouse.get_rel()
        self.rot[1] += mx * self.sensitivity
        self.rot[0] += my * self.sensitivity
        self.rot[0] = np.clip(self.rot[0], -np.pi/2, np.pi/2)
    def raycast(self):
        dx = np.cos(self.rot[0]) * np.sin(self.rot[1])
        dy = -np.sin(self.rot[0])
        dz = np.cos(self.rot[0]) * np.cos(self.rot[1])
        d = np.array([dx, dy, dz])
        d /= np.linalg.norm(d)
        bx, by, bz = np.floor(self.pos[0]), np.floor(self.pos[1]), np.floor(self.pos[2])
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1
        sz = 1 if dz > 0 else -1
        if dx != 0:
            nx = (bx + 1) if dx > 0 else bx
            tmx = (nx - self.pos[0]) / dx
            tdx = 1 / abs(dx)
        else:
            tmx = float('inf')
            tdx = float('inf')
        if dy != 0:
            ny = (by + 1) if dy > 0 else by
            tmy = (ny - self.pos[1]) / dy
            tdy = 1 / abs(dy)
        else:
            tmy = float('inf')
            tdy = float('inf')
        if dz != 0:
            nz = (bz + 1) if dz > 0 else bz
            tmz = (nz - self.pos[2]) / dz
            tdz = 1 / abs(dz)
        else:
            tmz = float('inf')
            tdz = float('inf')
        t = 0
        mintm = 0
        face = ''
        while t <= self.rdist:
            mintm = min(tmx, tmy, tmz)
            if mintm == tmx:
                bx += sx
                t = tmx
                tmx += tdx
                face = ('-x' if sx < 0 else '+x')
            elif mintm == tmy:
                by += sy
                t = tmy
                tmy += tdy
                face = ('-y' if sy < 0 else '+y')
            elif mintm == tmz:
                bz += sz
                t = tmz
                tmz += tdz
                face = ('-z' if sz < 0 else '+z')
            if (bx, by, bz) in self.world.occupied:
                return [(bx, by, bz), face]
        return None
    def draw(self):
        r = self.raycast()
        if r is None: pg.draw.circle(screen, "red", (width / 2, height / 2), 3)
        else: pg.draw.circle(screen, "green", (width / 2, height / 2), 3)

# class that defines the world
class World:
    def __init__(self):
        self.camera = Camera(self)
        self.blocks = []
        self.occupied = set()
    def add(self, pos):
        self.blocks.append(Block(self, pos))
        self.occupied.add(tuple(pos))
    def draw(self):
        for block in self.blocks: block.draw()
        self.camera.draw()

# time before frame end
lt = time.time()
# exit trigger
xt = False

# create the world
world = World()

# add points
world.add([1, 0, 5])
world.add([1, 1, 5])
world.add([3, 0, 2])
world.add([2, 0, 2])
world.add([1, 0, 2])

# main loop
while True:
    # calculate delta time
    dt = time.time() - lt
    # update time before frame end
    lt = time.time()
    # check for events
    for event in pg.event.get():
        if event.type == pg.QUIT: xt = True
    # exit if triggered
    if xt: break
    # update camera
    world.camera.update(dt)
    # refresh the screen
    screen.fill((0, 0, 0))
    # draw the world
    world.draw()
    # update the screen
    pg.display.flip()
    # set fps
    clock.tick(60)

# exit at the end
pg.quit()