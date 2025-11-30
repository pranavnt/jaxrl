"""Robomimic environment wrapper for JAXRL v2."""

from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from jaxrl.envs.base import RLEnvironment

try:
    import robomimic
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    ROBOMIMIC_AVAILABLE = True
except ImportError:
    ROBOMIMIC_AVAILABLE = False


class RobomimicWrapper(RLEnvironment):
    """
    Wrapper for Robomimic environments with Robosuite backend.

    Robomimic provides high-quality robot manipulation datasets and environments
    built on Robosuite. This wrapper ensures compatibility with JAXRL training.

    Example:
        >>> env = RobomimicWrapper('Lift', robots='Panda', camera_names=['agentview'])
        >>> obs, info = env.reset()
        >>> action = env.action_space.sample()
        >>> obs, reward, terminated, truncated, info = env.step(action)

    Args:
        env_name: Name of the Robosuite environment (e.g., 'Lift', 'Can', 'PickPlaceCan')
        robots: Robot model to use (e.g., 'Panda', 'Sawyer', 'UR5e')
        camera_names: List of camera names for observations
        camera_height: Height of camera images
        camera_width: Width of camera images
        from_pixels: Whether to use pixel observations
        use_object_obs: Whether to include object state observations
        reward_shaping: Whether to use shaped rewards
        control_freq: Control frequency in Hz
        horizon: Episode horizon (max steps)
        seed: Random seed
    """

    # Common Robosuite environments
    AVAILABLE_ENVS = [
        'Lift', 'Stack', 'NutAssembly', 'NutAssemblySquare', 'NutAssemblyRound',
        'PickPlace', 'PickPlaceSingle', 'PickPlaceMilk', 'PickPlaceBread',
        'PickPlaceCereal', 'PickPlaceCan', 'Door', 'Wipe', 'TwoArmLift',
        'TwoArmPegInHole', 'TwoArmHandover',
    ]

    def __init__(
        self,
        env_name: str,
        robots: str = 'Panda',
        camera_names: Optional[List[str]] = None,
        camera_height: int = 84,
        camera_width: int = 84,
        from_pixels: bool = False,
        use_object_obs: bool = True,
        reward_shaping: bool = False,
        control_freq: int = 20,
        horizon: int = 500,
        seed: int = 0,
    ):
        """Initialize Robomimic environment."""
        if not ROBOMIMIC_AVAILABLE:
            raise ImportError(
                "Robomimic is not installed. Install with: "
                "pip install git+https://github.com/pranavnt/robomimic.git"
            )

        if env_name not in self.AVAILABLE_ENVS:
            print(f"Warning: {env_name} not in known environments. "
                  f"Available: {self.AVAILABLE_ENVS}")

        # Set default camera names
        if camera_names is None:
            camera_names = ['agentview', 'robot0_eye_in_hand']

        # Create environment configuration
        env_config = {
            'env_name': env_name,
            'robots': robots if isinstance(robots, list) else [robots],
            'camera_names': camera_names,
            'camera_heights': camera_height,
            'camera_widths': camera_width,
            'reward_shaping': reward_shaping,
            'control_freq': control_freq,
            'horizon': horizon,
            'use_object_obs': use_object_obs,
            'use_camera_obs': from_pixels,
        }

        # Create environment using Robomimic utilities
        env = EnvUtils.create_env_from_dict(env_config)
        env.reset()  # Initialize the environment
        env.seed(seed)

        # Store configuration
        self.env_name = env_name
        self.robots = robots
        self.camera_names = camera_names
        self.from_pixels = from_pixels
        self.camera_height = camera_height
        self.camera_width = camera_width
        self._horizon = horizon

        # Initialize base wrapper
        super().__init__(env)

        # Update observation space based on configuration
        if from_pixels:
            # Pixel observations: concatenate all camera views
            num_cameras = len(camera_names)
            obs_shape = (camera_height, camera_width, 3 * num_cameras)
            self.observation_space = gym.spaces.Box(
                low=0,
                high=255,
                shape=obs_shape,
                dtype=np.uint8,
            )
        else:
            # Use the environment's observation space
            # Robosuite returns dict observations, flatten them
            obs_keys = self._get_observation_keys()
            obs_dim = sum(
                self.env.observation_spec()[key].shape[0]
                for key in obs_keys
            )
            self.observation_space = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(obs_dim,),
                dtype=np.float32,
            )

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        # Robosuite returns obs directly, not (obs, info) tuple
        obs = self.env.reset()
        obs = self._process_robomimic_observation(obs)

        # Reset episode statistics
        self._episode_stats = {
            'return': 0.0,
            'length': 0,
        }

        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Take environment step."""
        # Robosuite returns (obs, reward, done, info)
        obs, reward, done, info = self.env.step(action)
        obs = self._process_robomimic_observation(obs)

        # Update episode statistics
        self._episode_stats['return'] += reward
        self._episode_stats['length'] += 1

        # Robosuite uses done instead of terminated/truncated
        terminated = done
        truncated = False

        # Add episode statistics on episode end
        if terminated or truncated:
            info['episode'] = {
                'return': self._episode_stats['return'],
                'length': self._episode_stats['length'],
            }

        # Add success information if available
        if 'success' in info:
            info['is_success'] = info['success']

        return obs, float(reward), terminated, truncated, info

    def _process_robomimic_observation(self, obs: Dict) -> np.ndarray:
        """
        Process Robomimic observation dict into array.

        Args:
            obs: Dictionary observation from Robosuite

        Returns:
            Processed observation as numpy array
        """
        if self.from_pixels:
            # Concatenate camera images
            images = []
            for camera_name in self.camera_names:
                if camera_name in obs:
                    img = obs[camera_name]
                    # Ensure correct shape (H, W, C)
                    if img.shape[0] == 3:  # CHW format
                        img = np.transpose(img, (1, 2, 0))
                    images.append(img)

            if not images:
                raise ValueError(
                    f"No camera observations found. Available keys: {obs.keys()}"
                )

            # Concatenate along channel dimension
            return np.concatenate(images, axis=-1).astype(np.uint8)
        else:
            # Flatten state observations
            obs_keys = self._get_observation_keys()
            obs_values = [obs[key].astype(np.float32) for key in obs_keys if key in obs]

            if not obs_values:
                raise ValueError(
                    f"No state observations found. Available keys: {obs.keys()}"
                )

            return np.concatenate(obs_values, axis=0)

    def _get_observation_keys(self) -> List[str]:
        """Get keys for state observations (non-image)."""
        # Get observation spec from environment
        obs_spec = self.env.observation_spec()

        # Filter out image observations
        state_keys = []
        for key in obs_spec.keys():
            # Skip image observations
            if 'image' in key.lower() or 'camera' in key.lower():
                continue
            state_keys.append(key)

        return state_keys

    @property
    def max_episode_steps(self) -> int:
        """Maximum number of steps per episode."""
        return self._horizon


def make_robomimic_env(
    env_name: str,
    robots: str = 'Panda',
    camera_names: Optional[List[str]] = None,
    from_pixels: bool = False,
    camera_height: int = 84,
    camera_width: int = 84,
    reward_shaping: bool = False,
    horizon: int = 500,
    seed: int = 0,
) -> RobomimicWrapper:
    """
    Create a Robomimic environment.

    Args:
        env_name: Name of the Robosuite environment
        robots: Robot model to use
        camera_names: List of camera names
        from_pixels: Whether to use pixel observations
        camera_height: Height of camera images
        camera_width: Width of camera images
        reward_shaping: Whether to use shaped rewards
        horizon: Episode horizon
        seed: Random seed

    Returns:
        Wrapped Robomimic environment

    Example:
        >>> env = make_robomimic_env('Lift', robots='Panda', seed=42)
        >>> obs, info = env.reset()
    """
    return RobomimicWrapper(
        env_name=env_name,
        robots=robots,
        camera_names=camera_names,
        from_pixels=from_pixels,
        camera_height=camera_height,
        camera_width=camera_width,
        reward_shaping=reward_shaping,
        horizon=horizon,
        seed=seed,
    )
