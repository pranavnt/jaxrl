"""Dataset utilities for jaxrl."""

from typing import Tuple

import gymnasium as gym

from jaxrl.datasets.dataset import Dataset
from jaxrl.envs.utils import make_env


def make_env_and_dataset(env_name: str, seed: int, dataset_name: str,
                         video_save_folder: str = None) -> Tuple[gym.Env, Dataset]:
    """Create environment and dataset (placeholder for offline RL datasets).

    Args:
        env_name: Name of the environment
        seed: Random seed
        dataset_name: Name of the dataset (currently not supported)
        video_save_folder: Folder to save videos (optional)

    Returns:
        Tuple of (environment, dataset)

    Note:
        Dataset support for offline RL has been removed. This function
        currently only creates environments.
    """
    env = make_env(env_name, seed, video_save_folder)

    # Placeholder - offline datasets not currently supported
    raise NotImplementedError(
        f'Offline datasets are not currently supported. '
        f'Use online RL agents (SAC, DDPG, REDQ, DrQ) instead.'
    )
