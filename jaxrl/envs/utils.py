"""Utility functions for environment creation and management."""

from typing import Optional

import gymnasium as gym

from jaxrl.envs.metaworld_wrapper import MetaworldWrapper, make_metaworld_env
from jaxrl.envs.robomimic_wrapper import RobomimicWrapper, make_robomimic_env
from jaxrl.wrappers import DMCEnv, EpisodeMonitor, FrameStack, SinglePrecision


def make_env(
    env_name: str,
    seed: int = 0,
    from_pixels: bool = False,
    image_size: int = 84,
    frame_stack: int = 1,
    action_repeat: int = 1,
    **kwargs,
) -> gym.Env:
    """
    Create an environment with appropriate wrappers.

    Supports multiple environment types:
    - Metaworld tasks (e.g., 'pick-place-v2', 'reach-v2')
    - Robomimic/Robosuite tasks (e.g., 'Lift', 'Can')
    - DeepMind Control Suite (e.g., 'cheetah-run', 'walker-walk')
    - Gymnasium environments (e.g., 'HalfCheetah-v4')

    Args:
        env_name: Name of the environment
        seed: Random seed
        from_pixels: Whether to use pixel observations
        image_size: Size of rendered images
        frame_stack: Number of frames to stack
        action_repeat: Number of times to repeat each action
        **kwargs: Additional environment-specific arguments

    Returns:
        Wrapped environment ready for training

    Example:
        >>> # Create Metaworld environment
        >>> env = make_env('pick-place-v2', seed=42)
        >>>
        >>> # Create Robomimic environment
        >>> env = make_env('Lift', seed=42, robots='Panda')
        >>>
        >>> # Create DMC environment with pixels
        >>> env = make_env('cheetah-run', seed=42, from_pixels=True)
    """
    env = None

    # Determine environment type and create appropriate wrapper
    if _is_metaworld_task(env_name):
        # Metaworld environment
        env = make_metaworld_env(
            task_name=env_name,
            seed=seed,
            from_pixels=from_pixels,
            image_size=image_size,
            **kwargs,
        )

    elif _is_robomimic_task(env_name):
        # Robomimic/Robosuite environment
        env = make_robomimic_env(
            env_name=env_name,
            seed=seed,
            from_pixels=from_pixels,
            camera_height=image_size,
            camera_width=image_size,
            **kwargs,
        )

    elif '-' in env_name and not env_name.endswith(('-v2', '-v3', '-v4')):
        # DeepMind Control Suite (has hyphen but not gym version suffix)
        domain_name, task_name = env_name.split('-', 1)
        env = DMCEnv(
            domain_name=domain_name,
            task_name=task_name,
            task_kwargs={'random': seed},
        )

        # Add pixel observation wrapper for DMC if needed
        if from_pixels:
            from gymnasium.wrappers.pixel_observation import PixelObservationWrapper
            camera_id = 2 if domain_name == 'quadruped' else 0
            env = PixelObservationWrapper(
                env,
                pixels_only=True,
                render_kwargs={
                    'pixels': {
                        'height': image_size,
                        'width': image_size,
                        'camera_id': camera_id,
                    }
                },
            )

    else:
        # Standard Gymnasium environment
        try:
            env = gym.make(env_name)
        except Exception as e:
            raise ValueError(
                f"Could not create environment '{env_name}'. "
                f"Error: {e}\n"
                f"Supported types: Metaworld, Robomimic, DMC, Gymnasium"
            )

    # Add episode monitoring
    env = EpisodeMonitor(env)

    # Add action repeat if specified
    if action_repeat > 1:
        from jaxrl.wrappers import RepeatAction
        env = RepeatAction(env, action_repeat)

    # Add single precision wrapper for state observations
    if not from_pixels:
        env = SinglePrecision(env)

    # Add frame stacking for pixel observations
    if from_pixels and frame_stack > 1:
        env = FrameStack(env, num_stack=frame_stack)

    # Seed the environment
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    return env


def _is_metaworld_task(env_name: str) -> bool:
    """Check if environment name is a Metaworld task."""
    # Metaworld tasks end with -v3 and are in the MT50 list
    if not env_name.endswith('-v3'):
        return False

    # Import here to avoid circular dependency
    return env_name in MetaworldWrapper.MT50_TASKS


def _is_robomimic_task(env_name: str) -> bool:
    """Check if environment name is a Robomimic/Robosuite task."""
    # Robosuite tasks are typically CamelCase without version suffix
    if '-v' in env_name:  # Has version suffix, likely not Robosuite
        return False

    # Check if it's in the known Robosuite environments
    return env_name in RobomimicWrapper.AVAILABLE_ENVS


def get_env_info(env: gym.Env) -> dict:
    """
    Get useful information about an environment.

    Args:
        env: The environment

    Returns:
        Dictionary with environment information
    """
    info = {
        'observation_space': env.observation_space,
        'action_space': env.action_space,
        'observation_shape': env.observation_space.shape,
        'action_shape': env.action_space.shape,
        'observation_dtype': env.observation_space.dtype,
        'action_dtype': env.action_space.dtype,
    }

    # Add max episode steps if available
    if hasattr(env, 'max_episode_steps'):
        info['max_episode_steps'] = env.max_episode_steps
    elif hasattr(env, '_max_episode_steps'):
        info['max_episode_steps'] = env._max_episode_steps

    return info


def print_env_info(env: gym.Env):
    """Print environment information in a readable format."""
    info = get_env_info(env)

    print("Environment Information:")
    print(f"  Observation space: {info['observation_space']}")
    print(f"  Action space: {info['action_space']}")
    print(f"  Observation shape: {info['observation_shape']}")
    print(f"  Action shape: {info['action_shape']}")

    if 'max_episode_steps' in info:
        print(f"  Max episode steps: {info['max_episode_steps']}")
