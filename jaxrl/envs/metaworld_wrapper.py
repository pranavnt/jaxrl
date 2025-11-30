"""Metaworld environment wrapper for JAXRL v2."""

from typing import Dict, Optional

import gymnasium as gym
import metaworld
import numpy as np

from jaxrl.envs.base import RLEnvironment


class MetaworldWrapper(RLEnvironment):
    """
    Wrapper for Metaworld environments that provides Gymnasium API compatibility.

    Metaworld provides 50 diverse robotic manipulation tasks. This wrapper ensures
    compatibility with JAXRL's training pipeline and provides consistent interface.

    Example:
        >>> env = MetaworldWrapper('pick-place-v2', camera_name='corner2', image_size=84)
        >>> obs, info = env.reset()
        >>> action = env.action_space.sample()
        >>> obs, reward, terminated, truncated, info = env.step(action)

    Args:
        task_name: Name of the Metaworld task (e.g., 'pick-place-v2', 'reach-v2')
        seed: Random seed for environment
        camera_name: Camera view for pixel observations (if using pixels)
        image_size: Size of rendered images (if using pixels)
        from_pixels: Whether to return pixel observations
        channels_first: Whether to return images in CHW format (default: HWC)
    """

    # Metaworld task registry (MT50 uses v3)
    MT50_TASKS = [
        'assembly-v3', 'basketball-v3', 'bin-picking-v3', 'box-close-v3',
        'button-press-topdown-v3', 'button-press-topdown-wall-v3',
        'button-press-v3', 'button-press-wall-v3', 'coffee-button-v3',
        'coffee-pull-v3', 'coffee-push-v3', 'dial-turn-v3', 'disassemble-v3',
        'door-close-v3', 'door-lock-v3', 'door-open-v3', 'door-unlock-v3',
        'hand-insert-v3', 'drawer-close-v3', 'drawer-open-v3', 'faucet-open-v3',
        'faucet-close-v3', 'hammer-v3', 'handle-press-side-v3', 'handle-press-v3',
        'handle-pull-side-v3', 'handle-pull-v3', 'lever-pull-v3', 'peg-insert-side-v3',
        'pick-place-wall-v3', 'pick-out-of-hole-v3', 'reach-v3', 'push-back-v3',
        'push-v3', 'pick-place-v3', 'plate-slide-v3', 'plate-slide-side-v3',
        'plate-slide-back-v3', 'plate-slide-back-side-v3', 'peg-unplug-side-v3',
        'soccer-v3', 'stick-push-v3', 'stick-pull-v3', 'push-wall-v3',
        'reach-wall-v3', 'shelf-place-v3', 'sweep-into-v3', 'sweep-v3',
        'window-open-v3', 'window-close-v3',
    ]

    def __init__(
        self,
        task_name: str,
        seed: int = 0,
        camera_name: Optional[str] = None,
        image_size: int = 84,
        from_pixels: bool = False,
        channels_first: bool = False,
    ):
        """Initialize Metaworld environment."""
        if task_name not in self.MT50_TASKS:
            raise ValueError(
                f"Unknown Metaworld task: {task_name}. "
                f"Available tasks: {self.MT50_TASKS}"
            )

        # Create Metaworld environment
        mt = metaworld.MT50(seed=seed)
        env_cls = mt.train_classes[task_name]

        # Create env with render settings if using pixels
        if from_pixels:
            env = env_cls(
                render_mode='rgb_array',
                camera_name=camera_name or 'corner2',
                height=image_size,
                width=image_size,
            )
        else:
            env = env_cls()

        # Set task
        tasks = [task for task in mt.train_tasks if task.env_name == task_name]
        if not tasks:
            raise ValueError(f"No tasks found for {task_name}")
        env.set_task(tasks[0])

        # Store configuration
        self.task_name = task_name
        self.from_pixels = from_pixels
        self.camera_name = camera_name or 'corner2'
        self.image_size = image_size
        self.channels_first = channels_first

        # Initialize base wrapper
        super().__init__(env)

        # Update observation space if using pixels
        if from_pixels:
            if channels_first:
                obs_shape = (3, image_size, image_size)
            else:
                obs_shape = (image_size, image_size, 3)

            self.observation_space = gym.spaces.Box(
                low=0,
                high=255,
                shape=obs_shape,
                dtype=np.uint8,
            )

    def reset(self, **kwargs):
        """Reset environment and optionally return pixels."""
        obs, info = super().reset(**kwargs)

        if self.from_pixels:
            obs = self._get_pixel_observation()

        return obs, info

    def step(self, action):
        """Take environment step and optionally return pixels."""
        obs, reward, terminated, truncated, info = super().step(action)

        if self.from_pixels:
            obs = self._get_pixel_observation()

        # Add success information if available
        if hasattr(self.env, 'evaluate_state'):
            try:
                success = self.env.evaluate_state(self.env.get_env_state(), action)
                info['success'] = float(success['success'])
            except (IndexError, KeyError, TypeError):
                # Some environments don't properly support evaluate_state
                pass

        return obs, reward, terminated, truncated, info

    def _get_pixel_observation(self) -> np.ndarray:
        """
        Render pixel observation from environment.

        Returns:
            Rendered image as numpy array
        """
        # Simply call render - env was configured with correct settings in __init__
        img = self.env.render()

        # Convert to channels first if needed
        if self.channels_first:
            img = np.transpose(img, (2, 0, 1))

        return img.astype(np.uint8)

    @property
    def max_episode_steps(self) -> int:
        """Maximum number of steps per episode."""
        return self.env.max_path_length


def make_metaworld_env(
    task_name: str,
    seed: int = 0,
    from_pixels: bool = False,
    image_size: int = 84,
    camera_name: Optional[str] = None,
    channels_first: bool = False,
) -> MetaworldWrapper:
    """
    Create a Metaworld environment.

    Args:
        task_name: Name of the Metaworld task
        seed: Random seed
        from_pixels: Whether to use pixel observations
        image_size: Size of rendered images
        camera_name: Camera view name
        channels_first: Whether to use CHW format

    Returns:
        Wrapped Metaworld environment

    Example:
        >>> env = make_metaworld_env('pick-place-v2', seed=42)
        >>> obs, info = env.reset()
    """
    return MetaworldWrapper(
        task_name=task_name,
        seed=seed,
        from_pixels=from_pixels,
        image_size=image_size,
        camera_name=camera_name,
        channels_first=channels_first,
    )
