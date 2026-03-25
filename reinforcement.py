"""
Reinforcement Learning Model
==============================
Implements Q-Learning in a GridWorld environment.
The agent learns to navigate from a start point to a goal,
avoiding obstacles and maximizing rewards.
"""

import numpy as np
from utils import print_header, print_section, print_metric


class GridWorld:
    """Grid environment for the agent."""

    ACTIONS = ["up", "down", "left", "right"]
    MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, size=5, n_obstacles=4, seed=42):
        np.random.seed(seed)
        self.size = size
        self.grid = np.zeros((size, size))
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)

        placed = 0
        while placed < n_obstacles:
            r, c = np.random.randint(0, size), np.random.randint(0, size)
            if (r, c) != self.start and (r, c) != self.goal and self.grid[r, c] == 0:
                self.grid[r, c] = -1
                placed += 1

        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        dr, dc = self.MOVES[action]
        new_r = max(0, min(self.size - 1, self.state[0] + dr))
        new_c = max(0, min(self.size - 1, self.state[1] + dc))

        if self.grid[new_r, new_c] == -1:
            reward = -5
        elif (new_r, new_c) == self.goal:
            reward = 100
            self.state = (new_r, new_c)
        elif (new_r, new_c) == self.state:
            reward = -2  # hit wall
        else:
            reward = -1  # step cost
            self.state = (new_r, new_c)

        done = self.state == self.goal
        return self.state, reward, done

    def render(self, path=None):
        lines = []
        for r in range(self.size):
            row = ""
            for c in range(self.size):
                if (r, c) == self.start:
                    row += " S "
                elif (r, c) == self.goal:
                    row += " G "
                elif path and (r, c) in path:
                    row += " * "
                elif self.grid[r, c] == -1:
                    row += " X "
                else:
                    row += " . "
            lines.append(f"    {row}")
        return "\n".join(lines)


class QLearningAgent:
    """Q-Learning agent."""

    def __init__(self, state_size, n_actions, lr=0.1, gamma=0.95, epsilon=1.0,
                 epsilon_decay=0.995, epsilon_min=0.01):
        self.q_table = np.zeros((state_size, state_size, n_actions))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.n_actions = n_actions

    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[state[0], state[1]])

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q_table[state[0], state[1], action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state[0], next_state[1]])

        self.q_table[state[0], state[1], action] += self.lr * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def extract_policy(agent, env):
    """Extract the optimal policy from the Q-table."""
    policy = np.full((env.size, env.size), "", dtype=object)
    arrows = {"up": "^", "down": "v", "left": "<", "right": ">"}

    for r in range(env.size):
        for c in range(env.size):
            if env.grid[r, c] == -1:
                policy[r, c] = "X"
            elif (r, c) == env.goal:
                policy[r, c] = "G"
            else:
                best_action = np.argmax(agent.q_table[r, c])
                policy[r, c] = arrows[GridWorld.ACTIONS[best_action]]

    return policy


def get_optimal_path(agent, env):
    """Get the optimal path according to the Q-table."""
    state = env.reset()
    path = [state]
    max_steps = env.size * env.size * 2

    for _ in range(max_steps):
        action = np.argmax(agent.q_table[state[0], state[1]])
        state, _, done = env.step(action)
        path.append(state)
        if done:
            break

    return path


def train(env, agent, episodes=1000):
    """Train the agent."""
    rewards_history = []
    steps_history = []
    wins = 0

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(env.size * env.size * 4):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1

            if done:
                wins += 1
                break

        agent.decay_epsilon()
        rewards_history.append(total_reward)
        steps_history.append(steps)

    return rewards_history, steps_history, wins


def main():
    print_header("Q-Learning in GridWorld", "REINFORCEMENT")

    grid_size = 6
    n_obstacles = 6
    episodes = 2000

    print_section("Configuration")
    print_metric("Grid size", f"{grid_size}x{grid_size}")
    print_metric("Obstacles", n_obstacles)
    print_metric("Training episodes", episodes)
    print_metric("Algorithm", "Q-Learning")
    print_metric("Learning rate", 0.1)
    print_metric("Gamma (discount)", 0.95)
    print_metric("Initial epsilon", 1.0)

    env = GridWorld(size=grid_size, n_obstacles=n_obstacles)
    agent = QLearningAgent(state_size=grid_size, n_actions=4)

    print_section("Environment Map")
    print("    S=Start  G=Goal  X=Obstacle  .=Free")
    print(env.render())

    print_section("Training...")
    rewards, steps, wins = train(env, agent, episodes)

    print_section("Training Results")
    print_metric("Total episodes", episodes)
    print_metric("Wins", f"{wins}/{episodes} ({wins / episodes * 100:.1f}%)")
    print_metric("Final epsilon", agent.epsilon)

    block_size = episodes // 5
    print_section("Progress by Block")
    print(f"    {'Block':<12} {'Avg Reward':>12} {'Avg Steps':>12} {'Wins':>10}")
    print(f"    {'-' * 48}")
    for i in range(5):
        start = i * block_size
        end = start + block_size
        avg_r = np.mean(rewards[start:end])
        avg_s = np.mean(steps[start:end])
        block_wins = sum(1 for r in rewards[start:end] if r > 0)
        print(f"    {i + 1:<12} {avg_r:>12.1f} {avg_s:>12.1f} {block_wins:>10}")

    print_section("Learned Policy")
    print("    ^=up  v=down  <=left  >=right  X=obstacle  G=goal")
    policy = extract_policy(agent, env)
    for r in range(grid_size):
        row = "    "
        for c in range(grid_size):
            row += f" {policy[r, c]} "
        print(row)

    env_test = GridWorld(size=grid_size, n_obstacles=n_obstacles)
    path = get_optimal_path(agent, env_test)

    print_section("Optimal Path Found")
    print("    S=Start  G=Goal  *=Path  X=Obstacle")
    path_set = set(path)
    print(env_test.render(path=path_set))
    print_metric("Optimal path steps", len(path) - 1)

    print_section("Q-Table Summary")
    print_metric("States explored", int(np.sum(np.any(agent.q_table != 0, axis=2))))
    print_metric("Max Q-value", np.max(agent.q_table))
    print_metric("Min Q-value (non-zero)", np.min(agent.q_table[agent.q_table != 0]) if np.any(agent.q_table != 0) else 0)

    print(f"\n{'=' * 60}")
    print("  Reinforcement learning analysis complete")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
