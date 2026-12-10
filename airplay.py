import cv2
import mediapipe as mp
import pygame
import pickle
import random
import math
import json
import os
import numpy as np
import pandas as pd
from collections import deque, Counter

WIDTH = 800
HEIGHT = 600
ROAD_LEFT = 150
ROAD_RIGHT = 650
CAR_W = 40
CAR_H = 70
HOVER_FRAMES = 45
BIRD_X = 200
PIPE_W = 70

model = pickle.load(open("gesture_model.pkl", "rb"))
columns = [c + str(i) for i in range(21) for c in "xy"]

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AirPlay")
clock = pygame.time.Clock()
big_font = pygame.font.SysFont("arial", 48, bold=True)
mid_font = pygame.font.SysFont("arial", 28, bold=True)
font = pygame.font.SysFont("arial", 22)
small_font = pygame.font.SysFont("arial", 18)

cap = cv2.VideoCapture(0)


def make_tone(freq, ms, volume):
    n = int(44100 * ms / 1000)
    t = np.arange(n) / 44100
    wave = np.sin(2 * np.pi * freq * t) * np.linspace(1, 0, n)
    data = (wave * volume * 32767).astype(np.int16)
    stereo = np.column_stack((data, data))
    return pygame.mixer.Sound(buffer=stereo.tobytes())


sounds = {}
try:
    sounds["shoot"] = make_tone(700, 60, 0.12)
    sounds["good"] = make_tone(880, 90, 0.3)
    sounds["bonus"] = make_tone(1250, 160, 0.3)
    sounds["bad"] = make_tone(160, 280, 0.45)
    sounds["over"] = make_tone(110, 600, 0.5)
    sounds["start"] = make_tone(520, 140, 0.3)
except Exception:
    sounds = {}


def play(name):
    if name in sounds:
        sounds[name].play()


highscores = {"space": 0, "race": 0, "flappy": 0, "ninja": 0}
if os.path.exists("highscores.json"):
    try:
        loaded = json.load(open("highscores.json"))
        for k in highscores:
            if k in loaded:
                highscores[k] = loaded[k]
    except Exception:
        pass


def save_scores():
    try:
        json.dump(highscores, open("highscores.json", "w"))
    except Exception:
        pass


popups = []


def add_popup(text, x, y, color):
    popups.append([text, x, y, 45, color])

cards = {
    "space": pygame.Rect(40, 230, 340, 150),
    "race": pygame.Rect(420, 230, 340, 150),
    "flappy": pygame.Rect(40, 395, 340, 150),
    "ninja": pygame.Rect(420, 395, 340, 150),
}

card_text = {
    "space": ("Space Shooter", "Fist = shoot", "Palm = shield"),
    "race": ("Car Racing", "Fist = brake", "Palm = boost"),
    "flappy": ("Flappy Bird", "Hand up / down", "Palm = slow-mo"),
    "ninja": ("Fruit Ninja", "Swipe to slice", "Palm = slow-mo"),
}

trail = deque(maxlen=8)


def normalize(hand):
    wx = hand.landmark[0].x
    wy = hand.landmark[0].y
    row = []
    for p in hand.landmark:
        row.append(p.x - wx)
        row.append(p.y - wy)
    biggest = max(abs(v) for v in row)
    if biggest == 0:
        return None
    return [v / biggest for v in row]


def clamp(v):
    return min(max(v, 0), 1)


def seg_dist(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def reset_space():
    global ship_x, ship_y, asteroids, bullets, score, lives, shield, last_shot, powerups, triple_timer
    powerups = []
    triple_timer = 0
    ship_x = WIDTH / 2
    ship_y = HEIGHT - 100
    asteroids = []
    bullets = []
    score = 0
    lives = 3
    shield = 100
    last_shot = 0


def reset_race():
    global car_x, enemies, distance, lives, boost, base_speed, dash_offset, hurt_timer, bonus
    bonus = 0
    car_x = WIDTH / 2
    enemies = []
    distance = 0
    lives = 3
    boost = 100
    base_speed = 6
    dash_offset = 0
    hurt_timer = 0


def reset_flappy():
    global bird_y, pipes, fscore, lives, slow, f_speed, f_hurt, fbonus
    fbonus = 0
    bird_y = HEIGHT / 2
    pipes = []
    fscore = 0
    lives = 3
    slow = 100
    f_speed = 4
    f_hurt = 0


def reset_ninja():
    global fruits, pieces, nscore, lives, nslow, spawn_timer, flash, prev_blade
    fruits = []
    pieces = []
    nscore = 0
    lives = 3
    nslow = 100
    spawn_timer = 60
    flash = 0
    prev_blade = None
    trail.clear()


def current_score():
    if game == "space":
        return score
    if game == "race":
        return int(distance) + bonus
    if game == "flappy":
        return fscore + fbonus
    return nscore


def start_game(name):
    global game, state, ready_timer, back_hold, recorded, new_record
    game = name
    recorded = False
    new_record = False
    popups.clear()
    play("start")
    if name == "space":
        reset_space()
    elif name == "race":
        reset_race()
    elif name == "flappy":
        reset_flappy()
    else:
        reset_ninja()
    state = "playing"
    ready_timer = 90
    back_hold = 0


def draw_text(text, f, color, x, y, center=False):
    img = f.render(text, True, color)
    if center:
        x = x - img.get_width() / 2
    screen.blit(img, (x, y))


def draw_car(x, y, color):
    pygame.draw.rect(screen, color, (x - CAR_W / 2, y - CAR_H / 2, CAR_W, CAR_H), border_radius=8)
    pygame.draw.rect(screen, (200, 230, 255), (x - CAR_W / 2 + 6, y - CAR_H / 2 + 12, CAR_W - 12, 16))
    pygame.draw.rect(screen, (20, 20, 20), (x - CAR_W / 2 - 4, y - CAR_H / 2 + 8, 6, 16))
    pygame.draw.rect(screen, (20, 20, 20), (x + CAR_W / 2 - 2, y - CAR_H / 2 + 8, 6, 16))
    pygame.draw.rect(screen, (20, 20, 20), (x - CAR_W / 2 - 4, y + CAR_H / 2 - 24, 6, 16))
    pygame.draw.rect(screen, (20, 20, 20), (x + CAR_W / 2 - 2, y + CAR_H / 2 - 24, 6, 16))


reset_space()
reset_race()
reset_flappy()
reset_ninja()
game = "space"
state = "menu"
ready_timer = 0
back_hold = 0
hover_name = None
hover_count = 0
history = deque(maxlen=5)
space_target_x = WIDTH / 2
space_target_y = HEIGHT - 100
race_target_x = WIDTH / 2
bird_target_y = HEIGHT / 2
cursor_x = WIDTH / 2
cursor_y = HEIGHT / 2
car_y = HEIGHT - 110
recorded = False
new_record = False
lost_frames = 0
paused = False
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if state == "menu":
                running = False
            else:
                state = "menu"

    ok, frame = cap.read()
    if not ok:
        print("camera not working")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = "none"
    hand_found = False
    if result.multi_hand_landmarks:
        hand_found = True
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        row = normalize(hand)
        if row is not None:
            pred = model.predict(pd.DataFrame([row], columns=columns))[0]
            history.append(pred)
            gesture = Counter(history).most_common(1)[0][0]
        center = hand.landmark[9]
        tip = hand.landmark[8]
        space_target_x = clamp((center.x - 0.15) / 0.7) * WIDTH
        space_target_y = clamp((center.y - 0.15) / 0.7) * HEIGHT
        race_target_x = ROAD_LEFT + 30 + clamp((center.x - 0.2) / 0.6) * (ROAD_RIGHT - ROAD_LEFT - 60)
        bird_target_y = 30 + clamp((center.y - 0.2) / 0.6) * (HEIGHT - 60)
        cursor_x = clamp((tip.x - 0.15) / 0.7) * WIDTH
        cursor_y = clamp((tip.y - 0.15) / 0.7) * HEIGHT
    else:
        history.clear()

    if hand_found:
        lost_frames = 0
    else:
        lost_frames = lost_frames + 1
    paused = state == "playing" and ready_timer == 0 and lost_frames > 20

    shielding = False
    boosting = False
    braking = False
    speed = base_speed

    if paused:
        prev_blade = None

    elif state == "menu":
        hovered = None
        if hand_found:
            for name in cards:
                if cards[name].collidepoint(cursor_x, cursor_y):
                    hovered = name
        if hovered is not None and hovered == hover_name:
            hover_count = hover_count + 1
        else:
            hover_count = 0
        hover_name = hovered
        if hover_count >= HOVER_FRAMES:
            start_game(hovered)
            hover_count = 0
            hover_name = None

    elif state == "playing" and game == "space":
        ship_x = ship_x + (space_target_x - ship_x) * 0.3
        ship_y = ship_y + (space_target_y - ship_y) * 0.3

        if ready_timer > 0:
            ready_timer = ready_timer - 1
        else:
            now = pygame.time.get_ticks()
            if gesture == "fist" and now - last_shot > 250:
                bullets.append([ship_x, ship_y - 20, 0])
                if triple_timer > 0:
                    bullets.append([ship_x, ship_y - 20, -3])
                    bullets.append([ship_x, ship_y - 20, 3])
                last_shot = now
                play("shoot")

            if triple_timer > 0:
                triple_timer = triple_timer - 1

            for pu in powerups[:]:
                pu[1] = pu[1] + 3
                if math.hypot(pu[0] - ship_x, pu[1] - ship_y) < 32:
                    powerups.remove(pu)
                    play("bonus")
                    if pu[2] == "triple":
                        triple_timer = 300
                        add_popup("TRIPLE SHOT!", ship_x, ship_y - 40, (255, 255, 0))
                    else:
                        lives = min(5, lives + 1)
                        add_popup("+1 LIFE", ship_x, ship_y - 40, (255, 120, 120))
                elif pu[1] > HEIGHT + 20:
                    powerups.remove(pu)

            if gesture == "palm" and shield > 0:
                shielding = True
                shield = shield - 1.2
            else:
                shield = min(100, shield + 0.4)

            if random.random() < 0.03 + score / 8000:
                size = random.randint(15, 35)
                asteroids.append([random.randint(size, WIDTH - size), -size, size, random.uniform(2, 4 + score / 300)])

            for b in bullets:
                b[1] = b[1] - 10
                b[0] = b[0] + b[2]
            bullets = [b for b in bullets if b[1] > -10]

            for a in asteroids:
                a[1] = a[1] + a[3]

            for a in asteroids[:]:
                hit = False
                for b in bullets[:]:
                    if math.hypot(a[0] - b[0], a[1] - b[1]) < a[2]:
                        bullets.remove(b)
                        hit = True
                        break
                if hit:
                    asteroids.remove(a)
                    score = score + 10
                    play("good")
                    if random.random() < 0.15:
                        if random.random() < 0.6:
                            powerups.append([a[0], a[1], "triple"])
                        else:
                            powerups.append([a[0], a[1], "life"])
                    continue
                if math.hypot(a[0] - ship_x, a[1] - ship_y) < a[2] + 18:
                    asteroids.remove(a)
                    if not shielding:
                        lives = lives - 1
                        play("bad")
                        if lives <= 0:
                            state = "gameover"
                    continue
                if a[1] > HEIGHT + 50:
                    asteroids.remove(a)

    elif state == "playing" and game == "race":
        car_x = car_x + (race_target_x - car_x) * 0.25

        if ready_timer > 0:
            ready_timer = ready_timer - 1
        else:
            if gesture == "fist":
                braking = True
                speed = base_speed * 0.5
            if gesture == "palm" and boost > 0:
                boosting = True
                speed = base_speed * 1.7
                boost = boost - 1.2
            else:
                boost = min(100, boost + 0.3)

            base_speed = min(base_speed + 0.003, 13)
            distance = distance + speed / 10
            dash_offset = (dash_offset + speed) % 80

            if hurt_timer > 0:
                hurt_timer = hurt_timer - 1

            near_top = False
            for e in enemies:
                if e[1] < 150:
                    near_top = True
            if not near_top and random.random() < 0.02 + base_speed / 500:
                ex = random.randint(ROAD_LEFT + 40, ROAD_RIGHT - 40)
                color = random.choice([(220, 50, 50), (240, 200, 40), (60, 180, 80), (180, 80, 220), (240, 130, 30)])
                enemies.append([ex, -CAR_H, color, False])

            for e in enemies:
                e[1] = e[1] + speed * 0.75

            for e in enemies[:]:
                if e[1] > HEIGHT + CAR_H:
                    enemies.remove(e)
                    continue
                if not e[3] and e[1] > car_y + CAR_H / 2:
                    e[3] = True
                    if abs(e[0] - car_x) < CAR_W + 22:
                        bonus = bonus + 50
                        add_popup("NEAR MISS +50", car_x, car_y - 70, (255, 255, 0))
                        play("bonus")
                if abs(e[0] - car_x) < CAR_W - 4 and abs(e[1] - car_y) < CAR_H - 6:
                    enemies.remove(e)
                    if hurt_timer == 0:
                        lives = lives - 1
                        hurt_timer = 60
                        play("bad")
                        if lives <= 0:
                            state = "gameover"

    elif state == "playing" and game == "flappy":
        bird_y = bird_y + (bird_target_y - bird_y) * 0.25

        if ready_timer > 0:
            ready_timer = ready_timer - 1
        else:
            speed = f_speed
            if gesture == "palm" and slow > 0:
                speed = f_speed * 0.5
                slow = slow - 1
            else:
                slow = min(100, slow + 0.3)

            f_speed = min(4 + fscore / 15, 9)

            if f_hurt > 0:
                f_hurt = f_hurt - 1

            if len(pipes) == 0 or pipes[-1][0] < WIDTH - 280:
                if len(pipes) == 0:
                    gap_y = HEIGHT / 2
                else:
                    gap_y = pipes[-1][1] + random.randint(-180, 180)
                gap_y = min(max(gap_y, 150), HEIGHT - 150)
                pipes.append([WIDTH + 20, gap_y, False, False])

            gap = max(190 - fscore * 2, 140)

            for pipe in pipes:
                pipe[0] = pipe[0] - speed
                if not pipe[2] and pipe[0] + PIPE_W < BIRD_X - 16:
                    pipe[2] = True
                    fscore = fscore + 1
                    play("good")
                if not pipe[3] and abs(pipe[0] + PIPE_W / 2 - BIRD_X) < 26 and abs(pipe[1] - bird_y) < 30:
                    pipe[3] = True
                    fbonus = fbonus + 2
                    add_popup("+2", BIRD_X + 30, bird_y - 30, (255, 220, 0))
                    play("bonus")

            pipes = [pipe for pipe in pipes if pipe[0] > -PIPE_W - 10]

            for pipe in pipes:
                if pipe[0] < BIRD_X + 16 and pipe[0] + PIPE_W > BIRD_X - 16:
                    if bird_y - 14 < pipe[1] - gap / 2 or bird_y + 14 > pipe[1] + gap / 2:
                        if f_hurt == 0:
                            lives = lives - 1
                            f_hurt = 60
                            play("bad")
                            if lives <= 0:
                                state = "gameover"

    elif state == "playing" and game == "ninja":
        if hand_found:
            trail.append((cursor_x, cursor_y))
        else:
            trail.clear()

        if ready_timer > 0:
            ready_timer = ready_timer - 1
        else:
            dt = 1
            if gesture == "palm" and nslow > 0:
                dt = 0.5
                nslow = nslow - 1
            else:
                nslow = min(100, nslow + 0.3)

            if flash > 0:
                flash = flash - 1

            spawn_timer = spawn_timer - dt
            if spawn_timer <= 0:
                for i in range(random.randint(1, 3)):
                    fx = random.randint(120, WIDTH - 120)
                    fvx = (WIDTH / 2 - fx) / 94 * random.uniform(0.2, 0.9)
                    fvy = -random.uniform(15, 18)
                    if random.random() < 0.2:
                        fruits.append([fx, HEIGHT + 30, fvx, fvy, 26, (30, 30, 30), "bomb"])
                    else:
                        fcolor, fr = random.choice([((230, 50, 50), 28), ((255, 150, 0), 28), ((60, 190, 70), 34), ((250, 230, 50), 24)])
                        fruits.append([fx, HEIGHT + 30, fvx, fvy, fr, fcolor, "fruit"])
                spawn_timer = max(70 - nscore * 1.5, 35)

            for f in fruits:
                f[0] = f[0] + f[2] * dt
                f[1] = f[1] + f[3] * dt
                f[3] = f[3] + 0.35 * dt

            if hand_found and prev_blade is not None:
                blade_speed = math.hypot(cursor_x - prev_blade[0], cursor_y - prev_blade[1])
                sliced = 0
                if blade_speed > 14:
                    for f in fruits[:]:
                        if seg_dist(f[0], f[1], prev_blade[0], prev_blade[1], cursor_x, cursor_y) < f[4]:
                            fruits.remove(f)
                            if f[6] == "bomb":
                                lives = lives - 1
                                flash = 12
                                play("bad")
                                if lives <= 0:
                                    state = "gameover"
                            else:
                                nscore = nscore + 1
                                sliced = sliced + 1
                                play("good")
                                pieces.append([f[0], f[1], -2 - random.random() * 2, -3, f[4], f[5], 40])
                                pieces.append([f[0], f[1], 2 + random.random() * 2, -3, f[4], f[5], 40])
                if sliced >= 2:
                    nscore = nscore + sliced
                    add_popup("COMBO x" + str(sliced) + "!", cursor_x, cursor_y - 30, (255, 255, 0))
                    play("bonus")

            for f in fruits[:]:
                if f[1] > HEIGHT + 40 and f[3] > 0:
                    fruits.remove(f)
                    if f[6] == "fruit":
                        lives = lives - 1
                        play("bad")
                        if lives <= 0:
                            state = "gameover"

            for p in pieces:
                p[0] = p[0] + p[2] * dt
                p[1] = p[1] + p[3] * dt
                p[3] = p[3] + 0.35 * dt
                p[6] = p[6] - 1
            pieces = [p for p in pieces if p[6] > 0]

        if hand_found:
            prev_blade = (cursor_x, cursor_y)
        else:
            prev_blade = None

    elif state == "gameover":
        if gesture == "peace":
            start_game(game)
        elif gesture == "point":
            back_hold = back_hold + 1
            if back_hold >= HOVER_FRAMES:
                state = "menu"
                back_hold = 0
        else:
            back_hold = 0

    for p in popups:
        p[2] = p[2] - 1.2
        p[3] = p[3] - 1
    popups = [p for p in popups if p[3] > 0]

    if state == "gameover" and not recorded:
        recorded = True
        final_score = current_score()
        if final_score > highscores[game]:
            highscores[game] = final_score
            new_record = True
            save_scores()
        play("over")

    if state == "menu":
        screen.fill((10, 10, 30))
        draw_text("AirPlay", big_font, (255, 255, 255), WIDTH / 2, 50, True)
        draw_text("Point at a game and hold still", font, (200, 200, 200), WIDTH / 2, 120, True)

        for name in cards:
            rect = cards[name]
            if name == hover_name:
                color = (50, 90, 160)
            else:
                color = (30, 40, 70)
            pygame.draw.rect(screen, color, rect, border_radius=16)
            pygame.draw.rect(screen, (120, 160, 255), rect, 3, border_radius=16)
            title, line1, line2 = card_text[name]
            draw_text(title, mid_font, (255, 255, 255), rect.centerx, rect.y + 12, True)
            draw_text(line1, font, (200, 200, 200), rect.x + 135, rect.y + 48)
            draw_text(line2, font, (200, 200, 200), rect.x + 135, rect.y + 76)
            draw_text("Best: " + str(highscores[name]), small_font, (255, 220, 100), rect.x + 135, rect.y + 108)
            ix = rect.x + 70
            iy = rect.y + 85
            if name == "space":
                pygame.draw.polygon(screen, (0, 200, 255), [(ix, iy - 28), (ix - 22, iy + 22), (ix + 22, iy + 22)])
            elif name == "race":
                pygame.draw.rect(screen, (0, 160, 255), (ix - 18, iy - 30, 36, 60), border_radius=8)
            elif name == "flappy":
                pygame.draw.circle(screen, (255, 220, 0), (ix, iy), 24)
                pygame.draw.circle(screen, (0, 0, 0), (ix + 9, iy - 7), 4)
                pygame.draw.polygon(screen, (255, 120, 0), [(ix + 22, iy), (ix + 36, iy + 4), (ix + 22, iy + 8)])
            else:
                pygame.draw.circle(screen, (230, 60, 60), (ix, iy), 24)
                pygame.draw.line(screen, (255, 255, 255), (ix - 28, iy + 28), (ix + 28, iy - 28), 4)
            if name == hover_name:
                fill = hover_count / HOVER_FRAMES
                pygame.draw.rect(screen, (60, 60, 60), (rect.x + 20, rect.bottom - 16, rect.width - 40, 8))
                pygame.draw.rect(screen, (0, 255, 150), (rect.x + 20, rect.bottom - 16, (rect.width - 40) * fill, 8))

        if hand_found:
            pygame.draw.circle(screen, (255, 255, 0), (int(cursor_x), int(cursor_y)), 12)
        else:
            draw_text("Show your hand to the camera", font, (255, 120, 120), WIDTH / 2, 480, True)
        draw_text("Esc = quit", small_font, (150, 150, 150), 15, HEIGHT - 30)

    else:
        if game == "space":
            screen.fill((10, 10, 30))
            for a in asteroids:
                pygame.draw.circle(screen, (150, 150, 150), (int(a[0]), int(a[1])), a[2])
            for pu in powerups:
                if pu[2] == "triple":
                    pygame.draw.circle(screen, (255, 220, 0), (int(pu[0]), int(pu[1])), 15)
                    draw_text("3", small_font, (0, 0, 0), pu[0], pu[1] - 10, True)
                else:
                    pygame.draw.circle(screen, (255, 80, 80), (int(pu[0]), int(pu[1])), 15)
                    draw_text("+", font, (255, 255, 255), pu[0], pu[1] - 14, True)
            for b in bullets:
                pygame.draw.rect(screen, (255, 255, 0), (b[0] - 3, b[1] - 10, 6, 20))
            if state == "playing":
                pygame.draw.polygon(screen, (0, 200, 255), [(ship_x, ship_y - 22), (ship_x - 18, ship_y + 18), (ship_x + 18, ship_y + 18)])
                if shielding:
                    pygame.draw.circle(screen, (0, 255, 150), (int(ship_x), int(ship_y)), 32, 3)
                draw_text("Score: " + str(score), font, (255, 255, 255), 15, 10)
                draw_text("Lives: " + str(lives), font, (255, 100, 100), 15, 40)
                pygame.draw.rect(screen, (60, 60, 60), (15, 75, 120, 14))
                pygame.draw.rect(screen, (0, 255, 150), (15, 75, max(shield, 0) * 1.2, 14))
                draw_text("shield", font, (200, 200, 200), 145, 70)
                if triple_timer > 0:
                    draw_text("TRIPLE SHOT", small_font, (255, 255, 0), 15, 98)
        elif game == "race":
            screen.fill((30, 120, 40))
            pygame.draw.rect(screen, (60, 60, 60), (ROAD_LEFT, 0, ROAD_RIGHT - ROAD_LEFT, HEIGHT))
            pygame.draw.rect(screen, (255, 255, 255), (ROAD_LEFT - 6, 0, 6, HEIGHT))
            pygame.draw.rect(screen, (255, 255, 255), (ROAD_RIGHT, 0, 6, HEIGHT))
            for i in range(-1, 9):
                y = i * 80 + dash_offset
                pygame.draw.rect(screen, (230, 230, 230), (WIDTH / 2 - 4, y, 8, 40))
            for e in enemies:
                draw_car(e[0], e[1], e[2])
            if state == "playing":
                if hurt_timer == 0 or (hurt_timer // 5) % 2 == 0:
                    draw_car(car_x, car_y, (0, 160, 255))
                if boosting:
                    pygame.draw.polygon(screen, (255, 160, 0), [(car_x - 10, car_y + CAR_H / 2), (car_x + 10, car_y + CAR_H / 2), (car_x, car_y + CAR_H / 2 + 35)])
                if braking:
                    pygame.draw.rect(screen, (255, 0, 0), (car_x - CAR_W / 2, car_y + CAR_H / 2 - 4, CAR_W, 5))
                draw_text("Score: " + str(int(distance) + bonus), font, (255, 255, 255), 10, 10)
                draw_text("Lives: " + str(lives), font, (255, 120, 120), 10, 40)
                draw_text("Speed: " + str(int(speed * 12)) + " km/h", font, (255, 255, 255), 10, 70)
                pygame.draw.rect(screen, (60, 60, 60), (10, 105, 120, 14))
                pygame.draw.rect(screen, (255, 160, 0), (10, 105, max(boost, 0) * 1.2, 14))
                draw_text("boost", font, (255, 255, 255), 140, 98)

        elif game == "flappy":
            screen.fill((110, 200, 255))
            for pipe in pipes:
                if not pipe[3]:
                    pygame.draw.circle(screen, (255, 200, 0), (int(pipe[0] + PIPE_W / 2), int(pipe[1])), 11)
                    pygame.draw.circle(screen, (200, 140, 0), (int(pipe[0] + PIPE_W / 2), int(pipe[1])), 11, 2)
            for pipe in pipes:
                gap = max(190 - fscore * 2, 140)
                top_h = pipe[1] - gap / 2
                bottom_y = pipe[1] + gap / 2
                pygame.draw.rect(screen, (40, 170, 60), (pipe[0], 0, PIPE_W, top_h))
                pygame.draw.rect(screen, (40, 170, 60), (pipe[0], bottom_y, PIPE_W, HEIGHT - bottom_y))
                pygame.draw.rect(screen, (30, 130, 45), (pipe[0] - 5, top_h - 25, PIPE_W + 10, 25))
                pygame.draw.rect(screen, (30, 130, 45), (pipe[0] - 5, bottom_y, PIPE_W + 10, 25))
            if state == "playing":
                if f_hurt == 0 or (f_hurt // 5) % 2 == 0:
                    pygame.draw.circle(screen, (255, 220, 0), (BIRD_X, int(bird_y)), 18)
                    pygame.draw.circle(screen, (0, 0, 0), (BIRD_X + 7, int(bird_y) - 5), 4)
                    pygame.draw.polygon(screen, (255, 120, 0), [(BIRD_X + 16, int(bird_y)), (BIRD_X + 28, int(bird_y) + 4), (BIRD_X + 16, int(bird_y) + 8)])
                draw_text("Score: " + str(fscore + fbonus), font, (0, 0, 0), 10, 10)
                draw_text("Lives: " + str(lives), font, (200, 0, 0), 10, 40)
                pygame.draw.rect(screen, (60, 60, 60), (10, 75, 120, 14))
                pygame.draw.rect(screen, (0, 120, 255), (10, 75, max(slow, 0) * 1.2, 14))
                draw_text("slow-mo", font, (0, 0, 0), 140, 70)

        else:
            screen.fill((45, 35, 60))
            for p in pieces:
                pygame.draw.circle(screen, p[5], (int(p[0]), int(p[1])), int(p[4] * 0.7))
            for f in fruits:
                pygame.draw.circle(screen, f[5], (int(f[0]), int(f[1])), f[4])
                if f[6] == "bomb":
                    pygame.draw.circle(screen, (255, 120, 0), (int(f[0] + 12), int(f[1] - 22)), 6)
                    pygame.draw.circle(screen, (200, 200, 200), (int(f[0] - 8), int(f[1] - 8)), 5)
                else:
                    pygame.draw.circle(screen, (255, 255, 255), (int(f[0] - f[4] * 0.35), int(f[1] - f[4] * 0.35)), 5)
            for i in range(1, len(trail)):
                pygame.draw.line(screen, (255, 255, 255), trail[i - 1], trail[i], i // 2 + 2)
            if flash > 0:
                overlay = pygame.Surface((WIDTH, HEIGHT))
                overlay.set_alpha(90)
                overlay.fill((255, 0, 0))
                screen.blit(overlay, (0, 0))
            if state == "playing":
                draw_text("Score: " + str(nscore), font, (255, 255, 255), 10, 10)
                draw_text("Lives: " + str(lives), font, (255, 120, 120), 10, 40)
                pygame.draw.rect(screen, (60, 60, 60), (10, 75, 120, 14))
                pygame.draw.rect(screen, (0, 120, 255), (10, 75, max(nslow, 0) * 1.2, 14))
                draw_text("slow-mo", font, (255, 255, 255), 140, 70)

        for p in popups:
            draw_text(p[0], font, p[4], p[1], p[2], True)

        if paused:
            draw_text("PAUSED", big_font, (255, 255, 0), WIDTH / 2, 200, True)
            draw_text("Show your hand to continue", font, (255, 255, 255), WIDTH / 2, 265, True)

        if state == "playing" and ready_timer > 0:
            if game == "space":
                draw_text("SPACE SHOOTER", big_font, (255, 255, 255), WIDTH / 2, 150, True)
                draw_text("Move your hand to fly   |   FIST = shoot   |   PALM = shield", font, (255, 255, 0), WIDTH / 2, 230, True)
            elif game == "race":
                draw_text("CAR RACING", big_font, (255, 255, 255), WIDTH / 2, 150, True)
                draw_text("Move your hand left and right   |   FIST = brake   |   PALM = boost", font, (255, 255, 0), WIDTH / 2, 230, True)
            elif game == "flappy":
                draw_text("FLAPPY BIRD", big_font, (255, 255, 255), WIDTH / 2, 150, True)
                draw_text("Move your hand up and down   |   PALM = slow motion", font, (255, 255, 0), WIDTH / 2, 230, True)
            else:
                draw_text("FRUIT NINJA", big_font, (255, 255, 255), WIDTH / 2, 150, True)
                draw_text("Swipe your index finger through the fruit   |   avoid bombs   |   PALM = slow motion", small_font, (255, 255, 0), WIDTH / 2, 235, True)
            draw_text(str(ready_timer // 30 + 1), big_font, (255, 255, 255), WIDTH / 2, 290, True)

        if state == "gameover":
            if game == "space":
                draw_text("GAME OVER", big_font, (255, 80, 80), WIDTH / 2, 170, True)
                draw_text("Score: " + str(score), mid_font, (255, 255, 255), WIDTH / 2, 240, True)
            elif game == "race":
                draw_text("CRASHED!", big_font, (255, 80, 80), WIDTH / 2, 170, True)
                draw_text("Score: " + str(int(distance) + bonus) + "   (bonus " + str(bonus) + ")", mid_font, (255, 255, 255), WIDTH / 2, 240, True)
            elif game == "flappy":
                draw_text("GAME OVER", big_font, (255, 80, 80), WIDTH / 2, 170, True)
                draw_text("Score: " + str(fscore + fbonus), mid_font, (255, 255, 255), WIDTH / 2, 240, True)
            else:
                draw_text("GAME OVER", big_font, (255, 80, 80), WIDTH / 2, 170, True)
                draw_text("Score: " + str(nscore), mid_font, (255, 255, 255), WIDTH / 2, 240, True)
            if new_record:
                draw_text("NEW HIGH SCORE!", font, (255, 255, 0), WIDTH / 2, 272, True)
            else:
                draw_text("Best: " + str(highscores[game]), font, (200, 200, 200), WIDTH / 2, 272, True)
            draw_text("PEACE sign = play again", font, (255, 255, 0), WIDTH / 2, 300, True)
            draw_text("Hold POINT = back to menu", font, (0, 255, 150), WIDTH / 2, 335, True)
            pygame.draw.rect(screen, (60, 60, 60), (WIDTH / 2 - 100, 370, 200, 8))
            pygame.draw.rect(screen, (0, 255, 150), (WIDTH / 2 - 100, 370, 200 * back_hold / HOVER_FRAMES, 8))

        draw_text("Esc = menu", small_font, (200, 200, 200), 15, HEIGHT - 30)

    small = cv2.resize(frame, (200, 150))
    small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    cam_surface = pygame.surfarray.make_surface(small.swapaxes(0, 1))
    screen.blit(cam_surface, (WIDTH - 205, 5))
    draw_text("gesture: " + gesture, font, (255, 255, 0), WIDTH - 205, 160)
    draw_text("FPS: " + str(int(clock.get_fps())), font, (255, 255, 255), WIDTH - 205, 187)

    pygame.display.flip()
    clock.tick(30)

cap.release()
pygame.quit()