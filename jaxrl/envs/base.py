"""Base environment interface for JAXRL v2."""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


class RLEnvironment(gym.Wrapper):
    """
    Base class for JAXRL environment wrappers.

    Provides a consistent interface across different RL environment libraries
    (Metaworld, Robomimic, DeepMind Control) while maintaining compatibility
    with Gymnasium API.

    All environments wrapped with this class will:
    - Use float32 precision for observations
    - Provide consistent observation/action space APIs
    - Support episode statistics tracking
    - Handle environment seeding properly
    """

    def __init__(self, env: gym.Env):
        """
        Initialize the RL environment wrapper.

        Args:
            env: The base environment to wrap
        """
        super().__init__(env)
        self._episode_stats = {
            'return': 0.0,
            'length': 0,
        }

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment.

        Returns:
            observation: The initial observation (float32)
            info: Additional information dictionary
        """
        obs, info = self.env.reset(**kwargs)
        obs = self._process_observation(obs)

        # Reset episode statistics
        self._episode_stats = {
            'return': 0.0,
            'length': 0,
        }

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Take a step in the environment.

        Args:
            action: The action to take

        Returns:
            observation: The next observation (float32)
            reward: The reward
            terminated: Whether the episode terminated
            truncated: Whether the episode was truncated
            info: Additional information dictionary
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._process_observation(obs)

        # Update episode statistics
        self._episode_stats['return'] += reward
        self._episode_stats['length'] += 1

        # Add episode statistics to info on episode end
        if terminated or truncated:
            info['episode'] = {
                'return': self._episode_stats['return'],
                'length': self._episode_stats['length'],
            }

        return obs, reward, terminated, truncated, info

    def _process_observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Process observation to ensure float32 precision.

        Args:
            obs: Raw observation from environment

        Returns:
            Processed observation as float32
        """
        if isinstance(obs, dict):
            return {k: v.astype(np.float32) if isinstance(v, np.ndarray) else v
                    for k, v in obs.items()}
        return obs.astype(np.float32)

    @property
    def observation_shape(self) -> Tuple[int, ...]:
        """Get the shape of observations."""
        return self.observation_space.shape

    @property
    def action_shape(self) -> Tuple[int, ...]:
        """Get the shape of actions."""
        return self.action_space.shape

    @property
    def observation_dtype(self) -> np.dtype:
        """Get the dtype of observations."""
        return np.float32

    @property
    def action_dtype(self) -> np.dtype:
        """Get the dtype of actions."""
        return self.action_space.dtype
