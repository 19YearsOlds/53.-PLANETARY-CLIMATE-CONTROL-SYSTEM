"""
Deep Reinforcement Learning for Adaptive Climate Control
Uses PPO with Earth system state observation
"""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch.nn as nn

class ClimateEnv(gym.Env)
    def __init__(self, gcm):
        self.gcm = gcm
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(128,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=0, high=1, shape=(12,), dtype=np.float32
        )

    def reset(self, seed=None):
        obs = self.gcm.get_state_vector()
        return obs, {}
    
    def step(self, action):
        physical_action = action * self.action_limits

        next_state = self.gcm.apply_control(physical_action)

        temp_error = np.abs(np.mean(next_state['T_sfc']) - 288.0)
        precip_error = np.std(next_state['precip'])
        cost = np.sum(np.abs(physical_action))

        reward = -1e3 * temp_error - 1e2 * precip_error - cost

        terminated = temp_error > 5.0
        truncated = False

        return next_state, reward, terminated, truncated, {}
    
class ClimatePolicyNet(nn.Module):
    def __init__(self, obs_dim=128, act_dim=12):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, act_dim),
            nn.Tanh()
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nnReLU(),
            nn.Linear(512, 1)
        )

def train_climate_rl(gcm, total_timesteps=1e7):
    env = DummyVecEnv([lambda: ClimateEnv(gcm)])
    model = PPO("MlpPolicy", env, verbose=1, n_steps=2048,
                policy_kwargs={"net_arch": [512, 512]})
    model.learn(total_timesteps=total_timesteps)
    return model