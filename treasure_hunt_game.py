
import pygame
import numpy as np
import os
import random

pygame.init()

# -------------------------------
# GAME SETTINGS
# -------------------------------

WIDTH = 750
HEIGHT = 650
ROWS = 6
COLS = 6
CELL = 80

GRID_X = 135
GRID_Y = 115

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Treasure Hunt - Q-Learning Game")

clock = pygame.time.Clock()

# Colours
WHITE = (255, 255, 255)
DARK = (35, 45, 55)
GREEN = (115, 180, 95)
LIGHT_GREEN = (145, 205, 115)
BROWN = (120, 75, 40)
GOLD = (255, 195, 30)
BLUE = (55, 115, 220)
GREY = (100, 100, 100)
RED = (220, 65, 65)

font = pygame.font.SysFont("arial", 23, bold=True)
small_font = pygame.font.SysFont("arial", 17)
title_font = pygame.font.SysFont("arial", 34, bold=True)

# -------------------------------
# GAME MAP
# -------------------------------

START = (0, 0)
TREASURE = (5, 5)

OBSTACLES = [
    (0, 2),
    (1, 2),
    (2, 2),
    (3, 4),
    (4, 1),
    (4, 4)
]

# Same action order as the Q-learning training file
ACTIONS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

# Load the trained Q-table
q_path = "models/treasure_hunt_q_table.npy"

if os.path.exists(q_path):
    q_table = np.load(q_path)
else:
    q_table = None

# -------------------------------
# GAME VARIABLES
# -------------------------------

player = list(START)
score = 0
moves = 0
game_over = False
won = False

game_mode = "HUMAN"
ai_timer = 0

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------

def reset_game(mode="HUMAN"):
    global player, score, moves
    global game_over, won, game_mode, ai_timer

    player = list(START)
    score = 0
    moves = 0
    game_over = False
    won = False
    game_mode = mode
    ai_timer = 0

def draw_text(text, x, y, colour=WHITE, selected_font=font):
    image = selected_font.render(text, True, colour)
    screen.blit(image, (x, y))

def move_player(action):
    global player, score, moves
    global game_over, won

    if game_over:
        return

    dr, dc = ACTIONS[action]

    new_row = player[0] + dr
    new_col = player[1] + dc

    moves += 1

    # Check boundaries
    if not (0 <= new_row < ROWS and 0 <= new_col < COLS):
        score -= 5
        return

    new_position = (new_row, new_col)

    # Check obstacles
    if new_position in OBSTACLES:
        score -= 10
        return

    player = [new_row, new_col]
    score -= 1

    # Check treasure
    if new_position == TREASURE:
        score += 100
        won = True
        game_over = True

def draw_button(text, x, y, width, height, colour):
    rect = pygame.Rect(x, y, width, height)
    pygame.draw.rect(screen, colour, rect, border_radius=10)
    pygame.draw.rect(screen, WHITE, rect, 2, border_radius=10)

    label = small_font.render(text, True, WHITE)
    screen.blit(
        label,
        label.get_rect(center=rect.center)
    )

    return rect

# -------------------------------
# DRAW GAME
# -------------------------------

def draw_game():

    screen.fill(DARK)

    draw_text(
        "TREASURE HUNT",
        245, 25, GOLD, title_font
    )

    draw_text(
        "Find the hidden treasure!",
        270, 70, WHITE, small_font
    )

    # Draw map cells
    for row in range(ROWS):
        for col in range(COLS):

            x = GRID_X + col * CELL
            y = GRID_Y + row * CELL

            colour = GREEN if (row + col) % 2 == 0 else LIGHT_GREEN

            pygame.draw.rect(
                screen, colour,
                (x, y, CELL, CELL)
            )

            pygame.draw.rect(
                screen, DARK,
                (x, y, CELL, CELL), 2
            )

            # Draw obstacles
            if (row, col) in OBSTACLES:

                pygame.draw.circle(
                    screen, GREY,
                    (x + 40, y + 40), 25
                )

                pygame.draw.circle(
                    screen, WHITE,
                    (x + 32, y + 32), 5
                )

            # Draw treasure
            if (row, col) == TREASURE:

                pygame.draw.rect(
                    screen, BROWN,
                    (x + 15, y + 28, 50, 35),
                    border_radius=5
                )

                pygame.draw.rect(
                    screen, GOLD,
                    (x + 15, y + 25, 50, 12),
                    border_radius=4
                )

                pygame.draw.circle(
                    screen, GOLD,
                    (x + 40, y + 43), 5
                )

    # Draw starting position
    sx = GRID_X + START[1] * CELL
    sy = GRID_Y + START[0] * CELL

    draw_text(
        "S", sx + 30, sy + 25,
        BLUE, title_font
    )

    # Draw player
    px = GRID_X + player[1] * CELL + CELL // 2
    py = GRID_Y + player[0] * CELL + CELL // 2

    pygame.draw.circle(
        screen, BLUE, (px, py), 25
    )

    pygame.draw.circle(
        screen, WHITE, (px, py), 25, 3
    )

    # Player face
    pygame.draw.circle(screen, WHITE, (px - 8, py - 5), 4)
    pygame.draw.circle(screen, WHITE, (px + 8, py - 5), 4)
    pygame.draw.arc(
        screen, WHITE,
        (px - 10, py, 20, 14),
        3.14, 6.28, 2
    )

    # Information panel
    draw_text(
        f"Score: {score}",
        150, 615, GOLD, small_font
    )

    draw_text(
        f"Moves: {moves}",
        300, 615, WHITE, small_font
    )

    draw_text(
        f"Mode: {game_mode}",
        460, 615, WHITE, small_font
    )

    # Buttons
    human_button = draw_button(
        "Human Play", 100, 535, 145, 45, BLUE
    )

    ai_button = draw_button(
        "AI Play", 270, 535, 145, 45, GREEN
    )

    restart_button = draw_button(
        "Restart", 440, 535, 145, 45, RED
    )

    # Game messages
    if won:
        draw_text(
            "TREASURE FOUND! YOU WIN!",
            200, 500, GOLD, font
        )

    elif game_over:
        draw_text(
            "GAME OVER",
            300, 500, RED, font
        )

    elif game_mode == "AI":
        draw_text(
            "AI is searching for treasure...",
            210, 500, WHITE, small_font
        )

    else:
        draw_text(
            "Use ARROW KEYS to move",
            240, 500, WHITE, small_font
        )

    return human_button, ai_button, restart_button

# -------------------------------
# MAIN GAME LOOP
# -------------------------------

running = True

while running:

    dt = clock.tick(60)
    human_button, ai_button, restart_button = draw_game()

    pygame.display.flip()

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        # Keyboard controls
        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            if game_mode == "HUMAN" and not game_over:

                if event.key == pygame.K_UP:
                    move_player(0)

                elif event.key == pygame.K_DOWN:
                    move_player(1)

                elif event.key == pygame.K_LEFT:
                    move_player(2)

                elif event.key == pygame.K_RIGHT:
                    move_player(3)

        # Button controls
        if event.type == pygame.MOUSEBUTTONDOWN:

            if human_button.collidepoint(event.pos):
                reset_game("HUMAN")

            elif ai_button.collidepoint(event.pos):
                reset_game("AI")

            elif restart_button.collidepoint(event.pos):
                reset_game(game_mode)

    # ---------------------------
    # AI AUTOMATIC PLAY
    # ---------------------------

    if game_mode == "AI" and not game_over:

        ai_timer += dt

        if ai_timer >= 450:

            ai_timer = 0

            if q_table is None:
                draw_text(
                    "Train the AI first!",
                    270, 480, RED, small_font
                )

            else:
                state = player[0] * COLS + player[1]

                # Choose the best learned action
                action = int(np.argmax(q_table[state]))

                move_player(action)

    pygame.display.flip()

pygame.quit()