"""Play the world model with your keyboard.

    uv run python -m game_wms.tuxkart.play                    # newest checkpoint in runs/base-100k
    uv run python -m game_wms.tuxkart.play --ckpt runs/base-100k/ckpt_010000.pt

Controls:
    arrow keys      drive (up = accelerate, down = brake/reverse, left/right = steer)
    space           drift
    n               nitro
    [ / ]           less / more guidance (how strongly the model follows your keys)
    - / =           fewer / more denoising steps (faster / sharper)
    backspace       restart from a new random spot on the track
    h               show / hide the controls overlay
    esc             quit

Nothing here runs the real game; see game.py for how frames are made.
"""
import argparse
import time
from pathlib import Path

import pygame

from game_wms.tuxkart.game import Game

SCALE = 5      # the window is 640 px; 128 or 256 px frames are stretched to fit


HELP = ["arrows  drive", "space   drift", "n       nitro", "[ ]     guidance", "- =     steps",
        "bksp    restart", "h       hide help", "esc     quit"]


def draw_keys(screen, font, held, x, y, size=46, gap=6):
    """Arrow-key pad in the corner of the picture; held keys light up."""
    up, down, left, right, drift, nitro = held[:6]
    cells = [("^", up, x + size + gap, y), ("<", left, x, y + size + gap),
             ("v", down, x + size + gap, y + size + gap), (">", right, x + 2 * (size + gap), y + size + gap)]
    for label, on, cx, cy in cells:
        box = pygame.Surface((size, size), pygame.SRCALPHA)
        box.fill((255, 200, 40, 230) if on else (0, 0, 0, 120))
        screen.blit(box, (cx, cy))
        pygame.draw.rect(screen, (255, 255, 255), (cx, cy, size, size), 2, border_radius=6)
        t = font.render(label, True, (20, 20, 20) if on else (240, 240, 240))
        screen.blit(t, t.get_rect(center=(cx + size // 2, cy + size // 2)))
    w = (3 * size + gap) // 2
    for i, (label, on) in enumerate((("DRIFT", drift), ("NITRO", nitro))):
        cx, cy = x + i * (w + gap), y + 2 * (size + gap)
        box = pygame.Surface((w, 26), pygame.SRCALPHA)
        box.fill((80, 170, 255, 230) if on else (0, 0, 0, 120))
        screen.blit(box, (cx, cy))
        pygame.draw.rect(screen, (255, 255, 255), (cx, cy, w, 26), 2, border_radius=6)
        t = font.render(label, True, (240, 240, 240))
        screen.blit(t, t.get_rect(center=(cx + w // 2, cy + 13)))


def draw_help(screen, font):
    """Semi-transparent controls legend in the top-left corner."""
    lines = [font.render(l, True, (240, 240, 240)) for l in HELP]
    w = max(l.get_width() for l in lines) + 20
    panel = pygame.Surface((w, len(lines) * 20 + 14), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 140))
    screen.blit(panel, (10, 10))
    for i, l in enumerate(lines):
        screen.blit(l, (20, 17 + i * 20))


def read_keys():
    """The 8 keys in ACTION_KEYS order: up down left right drift nitro fire rescue."""
    k = pygame.key.get_pressed()
    return [k[pygame.K_UP], k[pygame.K_DOWN], k[pygame.K_LEFT], k[pygame.K_RIGHT],
            k[pygame.K_SPACE], k[pygame.K_n], 0, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, help="checkpoint (default: newest in runs/base-100k)")
    p.add_argument("--data", default="data/lighthouse_latents")
    p.add_argument("--steps", type=int, default=10, help="denoising steps per frame (10 = same as the eval videos)")
    p.add_argument("--start", choices=["anywhere", "line"], default="anywhere",
                   help="where sessions begin: anywhere on the lap, or just after the start/finish line")
    p.add_argument("--guidance", type=float, default=1.0, help="1 = off; 2-4 makes keys matter more")
    args = p.parse_args()

    game = Game(args.ckpt, args.data, args.steps, args.guidance, args.start)
    print(f"checkpoint step {game.ckpt_step}, {len(game.starts):,} possible starting points", flush=True)

    pygame.init()
    screen = pygame.display.set_mode((128 * SCALE, 128 * SCALE + 40))
    pygame.display.set_caption(f"tuxkart-wm · step {game.ckpt_step}")
    font = pygame.font.SysFont("monospace", 16)
    big = pygame.font.SysFont("monospace", 24, bold=True)
    show_help = True
    image = game.restart()
    fps = 0.0

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_h:
                    show_help = not show_help
                elif ev.key == pygame.K_BACKSPACE:
                    image = game.restart()
                elif ev.key == pygame.K_RIGHTBRACKET:
                    game.guidance = round(game.guidance + 0.5, 1)
                elif ev.key == pygame.K_LEFTBRACKET:
                    game.guidance = max(1.0, round(game.guidance - 0.5, 1))
                elif ev.key == pygame.K_EQUALS:
                    game.steps = min(20, game.steps + 1)
                elif ev.key == pygame.K_MINUS:
                    game.steps = max(1, game.steps - 1)

        t0 = time.time()
        held = read_keys()
        image = game.step(held)
        fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-3)

        surf = pygame.surfarray.make_surface(image.transpose(1, 0, 2))
        screen.blit(pygame.transform.scale(surf, (128 * SCALE, 128 * SCALE)), (0, 0))
        draw_keys(screen, big, held, 128 * SCALE - 160, 128 * SCALE - 140)
        if show_help:
            draw_help(screen, font)
        pygame.draw.rect(screen, (20, 22, 28), (0, 128 * SCALE, 128 * SCALE, 40))
        names = [n for n, h in zip(("up", "down", "left", "right", "drift", "nitro"), held) if h]
        hud = (f"{fps:4.1f} fps  steps {game.steps}  guidance {game.guidance:.1f}  "
               f"keys: {'+'.join(names) or '-'}")
        screen.blit(font.render(hud, True, (230, 230, 230)), (10, 128 * SCALE + 11))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
