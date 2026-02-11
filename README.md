# Reinforcement Learning: Lunar Lander Optimization

This repository contains the implementation and evaluation of various Deep Reinforcement Learning (DRL) algorithms applied to the **OpenAI Gym LunarLander-v2** environment. The project explores the performance improvements gained by integrating advanced DQN architectures.

## Project Overview

The objective is to train an agent to safely land a lunar lander between two flags on a landing pad. The landing pad is always at coordinates (0,0). The lander is rewarded for successful landings and penalized for crashing or moving away from the pad.

### Implemented Algorithms

To optimize performance, the following architectures were implemented and compared:

* **DQN (Deep Q-Network):** The baseline reinforcement learning model using experience replay and a target network.
* **Double DQN (DDQN):** Addresses the overestimation bias of traditional DQN by decoupling action selection from action evaluation.
* **Dueling DQN:** Utilizes a dual-stream network to separately estimate state values and action advantages.
* **Noisy Networks:** Adds parametric noise to the linear layers of the network to encourage better exploration compared to epsilon-greedy methods.
* **Prioritized Experience Replay (PER):** Samples transitions with higher temporal-difference (TD) errors more frequently to accelerate learning from "important" experiences.

## Performance Metrics

The agents were trained over 5,000 to 7,700 episodes. Success was measured using average reward, episode length, and "Percentage Landed".

| Model | Final Episode | Average Score | Final Reward | Final Loss |
| --- | --- | --- | --- | --- |
| **DQN** | 5,000 | 274.47 | 277.86 | 982.46 |
| **Double DQN** | 5,000 | 253.13 | 288.46 | 3,309.55 |
| **Dueling DQN** | 5,000 | 275.85 | 255.79 | 1,094.57 |
| **Noisy DDQN** | 5,000 | 281.20 | 293.95 | 1,307.30 |
| **DDQN + PER** | 7,701 | 275.44 | 295.54 | 628.17 |

### Evaluation Results (Dueling Noisy PER)

The most advanced variant—**Dueling DQN with Noisy Networks and Prioritized Experience Replay**—achieved highly stable performance during evaluation:

* **Success Rate (Percentage Land):** 99.3%
* **Evaluation Episodes:** 1,000
* **Average Reward:** ~304.56

## Project Structure

* `RL.ipynb`: The main Jupyter notebook containing the model definitions, training loops, and evaluation logic.

## Requirements

* Python 3.x
* PyTorch
* Gym (LunarLander-v2)
* Weights & Biases (wandb)
* Pandas & NumPy

## How to Run

1. **Clone the repository.**
2. **Initialize W&B:** Run `wandb login` in your terminal.
3. **Train the agent:** Run the training function in the notebook for your desired model variant (e.g., `train(n_episodes=5000)`).
4. **Evaluate:** Use the evaluation cells to test the trained model weights over 1,000 episodes to verify the success rate.