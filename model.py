"""
Q-Learning on FrozenLake from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - init_q_table
import numpy as np

def init_q_table(num_states, num_actions):
    """Return a zero-initialized Q-table of shape (num_states, num_actions)."""
    # TODO: build a 2D float64 numpy array of zeros sized by states and actions.
    return np.zeros((num_states,num_actions), dtype=np.float64)
    pass

# Step 2 - max_q_value
import numpy as np

def max_q_value(q_table, state):
    """Return the maximum Q value across all actions for the given state."""
    # TODO: index the row for `state` and return its maximum value
    max=-np.inf
    for j in range(len(q_table[state])):
        if q_table[state][j]>max:
            max=q_table[state][j]
    
    return max
    pass

# Step 3 - greedy_action
import numpy as np

def greedy_action(q_table, state):
    """Return the action index with the highest Q value at the given state."""
    # TODO: return argmax over the action axis for this state's Q values
    return int(np.argmax(q_table[state]))
    pass

# Step 4 - sample_random_action
import random

def sample_random_action(action_space):
    # TODO: draw a uniformly random action from the given Gymnasium action space
    return int(action_space.sample())
    pass

# Step 5 - should_explore
def should_explore(epsilon, rng):
    """Return True with probability epsilon using the provided numpy Generator."""
    # TODO: draw a uniform sample from rng and compare it to epsilon
    return bool(rng.random()<epsilon)
    pass

# Step 6 - epsilon_greedy_action
import numpy as np

def epsilon_greedy_action(q_table, state, epsilon, action_space, rng):
    """Return an epsilon-greedy action for the given state."""
    # TODO: with prob epsilon explore via action_space, else pick a max-Q action (random among ties)
    if should_explore(epsilon, rng):
        return sample_random_action(action_space)

    max_q=np.max(q_table[state])
    best=np.flatnonzero(q_table[state]==max_q)
    return int(rng.choice(best))
    pass

# Step 7 - decay_epsilon
def decay_epsilon(epsilon, decay_rate, min_epsilon):
    # TODO: return max(min_epsilon, epsilon * decay_rate)
    return max(min_epsilon, epsilon*decay_rate)
    pass

# Step 8 - td_target
def td_target(reward, gamma, q_table, next_state, done):
    # TODO: compute r + gamma * max_a Q(next_state, a), zeroing the bootstrap when done.
    ans=0
    if not done:
        max_a=max_q_value(q_table,next_state)
        ans=reward+gamma*max_a
    else:
        ans=reward
    return ans
    pass

# Step 9 - td_error
def td_error(target, q_table, state, action):
    # TODO: return the TD error: target minus current Q(state, action)
    return target-q_table[state][action]
    pass

# Step 10 - q_learning_update
def q_learning_update(q_table, state, action, reward, next_state, done, alpha, gamma):
    # TODO: apply Q(s,a) += alpha * (target - Q(s,a)) in place and return the new Q value
    q_table[state,action]+=alpha*(td_target(reward,gamma,q_table,next_state,done)-q_table[state,action])
    return q_table[state,action]
    pass

# Step 11 - interaction_step
def interaction_step(env, q_table, state, epsilon, alpha, gamma, rng):
    action = epsilon_greedy_action(q_table, state, epsilon, env.action_space, rng)
    next_state, reward, terminated, truncated, _ = env.step(action)
    done = bool(terminated or truncated)
    q_learning_update(q_table, state, action, reward, next_state, done, alpha, gamma)
    return (int(next_state), float(reward), done)

# Step 12 - run_training_episode
def run_training_episode(env, q_table, epsilon, alpha, gamma, rng, max_steps=200):
    # TODO: reset env, then repeatedly call interaction_step until done or max_steps, returning total reward.
    state, _ = env.reset()
    total_reward = 0.0
    done = False
    steps = 0
    
    while not done and steps <= max_steps:
        state, reward, done = interaction_step(env,q_table,state,epsilon,alpha,gamma,rng)
        total_reward += reward
        steps += 1
    return float(total_reward)
    pass

# Step 13 - train_q_learning
import numpy as np

def train_q_learning(env, num_episodes, alpha=0.8, gamma=0.95, epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.99, seed=0, max_steps=200):
    # TODO: train a Q-learning agent for num_episodes; return (q_table, returns)
    rng=np.random.default_rng(seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    q_table = init_q_table(env.observation_space.n, env.action_space.n)
    epsilon=epsilon_start
    returns=[]
    for i in range(num_episodes):
        episode_return = run_training_episode(env,q_table,epsilon,alpha,gamma,rng,max_steps)
        returns.append(episode_return)
        epsilon = decay_epsilon(epsilon,epsilon_decay,epsilon_min)
    return q_table,returns
    pass

# Step 14 - extract_greedy_policy
import numpy as np
def extract_greedy_policy(q_table):
    best_actions = np.empty(len(q_table), dtype=np.int64)
    for state in range(len(q_table)):
        best_actions[state] = np.argmax(q_table[state])
    return best_actions

# Step 15 - run_greedy_episode
def run_greedy_episode(env, policy, seed=None, max_steps=200):
    """Run one greedy episode and return True if the goal was reached."""
    state, _ = env.reset(seed=seed)
    success = False

    for _ in range(max_steps):
        action = int(policy[state])
        state, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            success = reward > 0
            break

    return bool(success)

# Step 16 - evaluate_success_rate
def evaluate_success_rate(env, policy, num_episodes, seed=0, max_steps=200):
    # TODO: run num_episodes greedy rollouts and return the fraction that reached the goal.
    wins=0
    for ep in range(num_episodes) :
        ep_seed=None if seed is None else seed+ep
        if run_greedy_episode(env,policy,ep_seed,max_steps) : 
            wins+=1
        
    return wins/num_episodes
    pass

