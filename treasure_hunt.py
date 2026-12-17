
import numpy as np
import matplotlib.pyplot as plt
import random
import os

# Create folders to save results
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -------------------------------
# 1. GAME SETTINGS
# -------------------------------

ROWS = 6
COLS = 6

START = (0, 0)
TREASURE = (5, 5)

# 1 represents an obstacle
OBSTACLES = [
    (0, 2),
    (1, 2),
    (2, 2),
    (3, 4),
    (4, 1),
    (4, 4)
]

# Actions: Up, Down, Left, Right
ACTIONS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

# -------------------------------
# 2. Q-LEARNING SETTINGS
# -------------------------------

LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.9
EPISODES = 2000
MAX_STEPS = 100

EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05

# Q-table
q_table = np.zeros((ROWS * COLS, 4))

# -------------------------------
# 3. HELPER FUNCTIONS
# -------------------------------

def get_state(position):
    return position[0] * COLS + position[1]


def take_action(position, action):
    move = ACTIONS[action]

    new_row = position[0] + move[0]
    new_col = position[1] + move[1]

    # Check map boundaries
    if new_row < 0 or new_row >= ROWS:
        return position, -5, False

    if new_col < 0 or new_col >= COLS:
        return position, -5, False

    new_position = (new_row, new_col)

    # Check obstacles
    if new_position in OBSTACLES:
        return position, -10, False

    # Check treasure
    if new_position == TREASURE:
        return new_position, 100, True

    # Normal movement
    return new_position, -1, False


# -------------------------------
# 4. TRAIN THE AI AGENT
# -------------------------------

rewards_history = []
steps_history = []

for episode in range(EPISODES):

    position = START
    total_reward = 0
    steps = 0
    done = False

    for step in range(MAX_STEPS):

        state = get_state(position)

        # Exploration or exploitation
        if random.random() < EPSILON:
            action = random.randint(0, 3)
        else:
            action = np.argmax(q_table[state])

        new_position, reward, done = take_action(
            position, action
        )

        next_state = get_state(new_position)

        # Q-learning update
        old_value = q_table[state, action]

        next_max = np.max(q_table[next_state])

        new_value = old_value + LEARNING_RATE * (
            reward + DISCOUNT_FACTOR * next_max - old_value
        )

        q_table[state, action] = new_value

        position = new_position
        total_reward += reward
        steps += 1

        if done:
            break

    EPSILON = max(
        MIN_EPSILON,
        EPSILON * EPSILON_DECAY
    )

    rewards_history.append(total_reward)
    steps_history.append(steps)

    if (episode + 1) % 500 == 0:
        print(
            f"Episode {episode + 1}: "
            f"Reward = {total_reward}, "
            f"Steps = {steps}"
        )

print("\nTraining completed!")

# Save Q-table
np.save("models/treasure_hunt_q_table.npy", q_table)

# -------------------------------
# 5. FIND THE LEARNED PATH
# -------------------------------

position = START
learned_path = [START]
visited = {START}

for step in range(MAX_STEPS):

    state = get_state(position)
    action = np.argmax(q_table[state])

    new_position, reward, done = take_action(
        position, action
    )

    if new_position == position:
        break

    position = new_position
    learned_path.append(position)

    if done:
        break

    if position in visited:
        break

    visited.add(position)

print("\nLearned Path:")
print(learned_path)

if position == TREASURE:
    print("AI successfully found the treasure!")
else:
    print("AI did not reach the treasure. Try training again.")

# -------------------------------
# 6. GRAPH 1: TRAINING REWARDS
# -------------------------------

plt.figure(figsize=(9, 5))

plt.plot(rewards_history, alpha=0.5, label="Episode Reward")

window = 50
if len(rewards_history) >= window:
    moving_average = np.convolve(
        rewards_history,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        range(window - 1, EPISODES),
        moving_average,
        label="50-Episode Average"
    )

plt.title("Q-Learning: Training Rewards")
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.legend()
plt.grid()
plt.savefig("results/rl_training_rewards.png")
plt.show()

# -------------------------------
# 7. GRAPH 2: STEPS PER EPISODE
# -------------------------------

plt.figure(figsize=(9, 5))

plt.plot(steps_history)

plt.title("Steps Taken in Each Episode")
plt.xlabel("Episodes")
plt.ylabel("Number of Steps")
plt.grid()
plt.savefig("results/rl_steps_per_episode.png")
plt.show()

# -------------------------------
# 8. GRAPH 3: TREASURE HUNT MAP
# -------------------------------

game_map = np.zeros((ROWS, COLS))

for obstacle in OBSTACLES:
    game_map[obstacle] = 1

game_map[TREASURE] = 2

plt.figure(figsize=(7, 7))
plt.imshow(game_map, cmap="Pastel1")

# Draw grid lines
plt.xticks(range(COLS))
plt.yticks(range(ROWS))
plt.grid(color="black", linewidth=1)

# Mark start
plt.scatter(
    START[1], START[0],
    color="blue", s=200, label="Start"
)

# Mark treasure
plt.scatter(
    TREASURE[1], TREASURE[0],
    color="gold", marker="*", s=400,
    label="Treasure"
)

# Mark learned path
if len(learned_path) > 1:
    path_rows = [p[0] for p in learned_path]
    path_cols = [p[1] for p in learned_path]

    plt.plot(
        path_cols, path_rows,
        color="red", marker="o",
        linewidth=2, label="AI Learned Path"
    )

plt.title("AI Treasure Hunt Game - Q-Learning")
plt.legend()
plt.savefig("results/rl_treasure_hunt_path.png")
plt.show()

print("\nAll graphs saved in the results folder!")
print("Q-table saved in the models folder!")
