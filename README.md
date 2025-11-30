[![DOI](https://zenodo.org/badge/330059679.svg)](https://zenodo.org/badge/latestdoi/330059679)

# JAX (Flax) RL v2

This repository contains JAX (Flax) implementations of Reinforcement Learning algorithms:

* [Soft Actor Critic with learnable temperature](https://arxiv.org/abs/1812.05905)
* [Advantage Weighted Actor Critic](https://arxiv.org/abs/2006.09359)
* [Image Augmentation Is All You Need](https://arxiv.org/abs/2004.13649)(only [K=1, M=1])
* [Deep Deterministic Policy Gradient](https://arxiv.org/abs/1509.02971) with [Clipped Double Q-Learning](https://arxiv.org/abs/1802.09477)
* [Randomized Ensembled Double Q-Learning: Learning Fast Without a Model](https://arxiv.org/abs/2101.05982)
* Behavioral Cloning

The goal of this repository is to provide simple and clean implementations to build research on top of. **Please do not use this repository for baseline results and use the original implementations instead ([SAC](https://github.com/rail-berkeley/softlearning/), [AWAC](https://github.com/vitchyr/rlkit/tree/master/examples/awac), [DrQ](https://github.com/denisyarats/drq)).**

If you use JAXRL in your work, please cite this repository in publications:
```
@misc{jaxrl,
  author = {Kostrikov, Ilya},
  doi = {10.5281/zenodo.5535154},
  month = {10},
  title = {{JAXRL: Implementations of Reinforcement Learning algorithms in JAX}},
  url = {https://github.com/ikostrikov/jaxrl},
  year = {2021}
}
```

You can find an updated version of this repository [here](https://github.com/ikostrikov/jaxrl2).

# Changelog

## v2.0.0 (2025)
- **Breaking**: Migrated to Python 3.10-3.12 (dropped 3.8-3.9 support)
- **Breaking**: Migrated from Poetry to [uv](https://docs.astral.sh/uv/) for dependency management
- **Breaking**: Migrated from `gym` to `gymnasium` (the maintained fork)
- Updated to latest JAX (0.4.x → 0.8.x), Flax (0.4.x → 0.12.x), and other dependencies
- Replaced `mujoco-py` with modern `mujoco` (3.x)
- Added development tooling: ruff, mypy, pytest
- Significantly faster dependency resolution and installation with uv

## January 10th, 2022
- Added an implementation of [Randomized Ensembled Double Q-Learning: Learning Fast Without a Model](https://arxiv.org/abs/2101.05982)

## July 20th, 2021
- Added an implementation of [Deep Deterministic Policy Gradient](https://arxiv.org/abs/1509.02971) with [Clipped Double Q-Learning](https://arxiv.org/abs/1802.09477)

## May 19th, 2021
- Added an implementation of [Soft Actor Critic v1](https://arxiv.org/abs/1801.01290)

## April 29th, 2021
- Added an implementation of data augmentation from [Image Augmentation Is All You Need](https://arxiv.org/abs/2004.13649)

# Installation

## Prerequisites

* **Python 3.10-3.12** (v2.0 requires Python 3.10+)
* **[uv](https://docs.astral.sh/uv/)** - Fast Python package installer and dependency manager
* System dependencies for MuJoCo rendering

## Quick Start with uv

### 1. Install uv

```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

### 2. Install System Dependencies

```bash
# On Ubuntu/Debian - MuJoCo rendering dependencies
sudo apt-get update && sudo apt-get install -y \
    libgl1-mesa-dev \
    libgl1-mesa-glx \
    libglew-dev \
    libosmesa6-dev
```

### 3. Install JAXRL

```bash
# Clone the repository
git clone https://github.com/ikostrikov/jaxrl.git
cd jaxrl

# Install dependencies with uv (creates .venv automatically)
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Linux/macOS
# or
.venv\Scripts\activate  # On Windows
```

### 4. GPU Support (Optional)

For CUDA support, uv will automatically install the appropriate jaxlib version. If you need a specific CUDA version:

```bash
# After uv sync, you can override with a specific JAX CUDA build
uv pip install --upgrade "jax[cuda12]"  # For CUDA 12
# or
uv pip install --upgrade "jax[cuda11]"  # For CUDA 11
```

For further GPU instructions, see the [official JAX documentation](https://github.com/google/jax#installation).

## Installation Notes

- **No MuJoCo 2.1 setup required**: v2 uses the modern `mujoco` package (3.x) which includes binaries
- **No LD_LIBRARY_PATH needed**: The new mujoco package handles library paths automatically
- **Faster installation**: uv resolves and installs dependencies 10-100x faster than pip/poetry

# Development

To develop on JAXRL:

```bash
# Install with dev dependencies
uv sync --all-extras

# Run linting
uv run ruff check jaxrl/

# Run formatting
uv run ruff format jaxrl/

# Run type checking
uv run mypy jaxrl/

# Run tests (if available)
uv run pytest
```

# Supported Environments

JAXRL v2 supports three main categories of RL environments:

## Metaworld (Included by default)

[Metaworld](https://github.com/Farama-Foundation/Metaworld) provides 50 diverse robotic manipulation tasks (MT50 benchmark).

### Available Tasks

The MT50 task suite includes:
- **Manipulation**: `pick-place-v3`, `reach-v3`, `push-v3`, `drawer-open-v3`, `button-press-v3`
- **Tool Use**: `hammer-v3`, `peg-insert-side-v3`, `stick-push-v3`
- **Complex Tasks**: `assembly-v3`, `disassemble-v3`, `door-open-v3`
- And 40+ more tasks!

### Usage

```python
from jaxrl.envs import make_metaworld_env

# Create environment with state observations
env = make_metaworld_env('pick-place-v3', seed=42)

# Create environment with pixel observations
env = make_metaworld_env(
    'reach-v3',
    seed=42,
    from_pixels=True,
    image_size=84,
    camera_name='corner2'
)

# Using the unified make_env function
from jaxrl.envs.utils import make_env
env = make_env('pick-place-v3', seed=42, from_pixels=False)
```

### Test Metaworld

```bash
python examples/test_metaworld.py
```

## Robomimic/Robosuite (Optional)

[Robomimic](https://github.com/pranavnt/robomimic) provides high-quality robot manipulation environments built on Robosuite 1.4.1.

### Installation

Robomimic is optional due to build complexity (requires egl-probe which needs CMake):

```bash
# Install Robomimic support
uv sync --extra robomimic
```

### Available Tasks

- **Single Arm**: `Lift`, `Stack`, `PickPlace`, `Door`, `Wipe`
- **Assembly**: `NutAssembly`, `NutAssemblySquare`, `NutAssemblyRound`
- **Two Arm**: `TwoArmLift`, `TwoArmPegInHole`, `TwoArmHandover`

### Usage

```python
from jaxrl.envs import make_robomimic_env

# Create environment with state observations
env = make_robomimic_env(
    'Lift',
    robots='Panda',
    seed=42,
)

# Create environment with pixel observations
env = make_robomimic_env(
    'Lift',
    robots='Panda',
    seed=42,
    from_pixels=True,
    camera_names=['agentview', 'robot0_eye_in_hand'],
    camera_height=84,
    camera_width=84,
)

# Using the unified make_env function
from jaxrl.envs.utils import make_env
env = make_env('Lift', seed=42, robots='Panda')
```

### Test Robomimic

```bash
python examples/test_robomimic.py
```

## DeepMind Control Suite

[DeepMind Control Suite](https://github.com/deepmind/dm_control) provides continuous control tasks.

### Available Tasks

- Locomotion: `cheetah-run`, `walker-walk`, `humanoid-walk`
- Manipulation: `reacher-easy`, `finger-spin`, `cartpole-swingup`
- And many more!

### Usage

```python
from jaxrl.envs.utils import make_env

# Create DMC environment
env = make_env('cheetah-run', seed=42)

# With pixels
env = make_env('cheetah-run', seed=42, from_pixels=True, image_size=84)
```

## Unified Environment Interface

All environments can be created using the unified `make_env` function:

```python
from jaxrl.envs.utils import make_env

# Metaworld
env = make_env('pick-place-v3', seed=42)

# Robomimic (if installed)
env = make_env('Lift', seed=42, robots='Panda')

# DeepMind Control Suite
env = make_env('cheetah-run', seed=42)

# Gymnasium environments (classic control)
env = make_env('HalfCheetah-v4', seed=42)
```

### Common Options

```python
env = make_env(
    env_name='pick-place-v3',
    seed=42,
    from_pixels=False,    # Use pixel observations
    image_size=84,        # Image size for pixel obs
    frame_stack=1,        # Number of frames to stack
    action_repeat=1,      # Action repeat
)
```

# [Examples](examples/)

# Troubleshooting

If you experience out-of-memory errors, especially with enabled video saving, please consider reading [docs](https://jax.readthedocs.io/en/latest/gpu_memory_allocation.html#gpu-memory-allocation) on JAX GPU memory allocation. Also, you can try running with the following environment variable:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.80 python ...
```

If you run your code on a remote machine and want to save videos for DeepMind Control Suite, please use EGL for rendering:
```bash
MUJOCO_GL=egl python train.py --env_name=cheetah-run --save_dir=./tmp/ --save_video
```

# Tensorboard

Launch tensorboard to see training and evaluation logs

```bash
tensorboard --logdir=./tmp/
```

# Results

## Continous control from states

![gym](./learning_curves/images/results.png)

## Continous control from pixels

![gym](./learning_curves/images/results_drq.png)


# Docker

## Build

Copy your MuJoCo key to ./vendor

```bash
cd remote
docker build -t ikostrikov/jaxrl . -f Dockerfile 
```

## Test
```bash
 sudo docker run -v <examples-dir>:/jaxrl/ ikostrikov/jaxrl:latest python /jaxrl/train.py --env_name=HalfCheetah-v2 --save_dir=/jaxrl/tmp/

# On GPU
 sudo docker run --rm --gpus all -v <examples-dir>:/jaxrl/ --gpus=all ikostrikov/jaxrl:latest python /jaxrl/train.py --env_name=HalfCheetah-v2 --save_dir=/jaxrl/tmp/
```

# Contributing

When contributing to this repository, please first discuss the change you wish to make via issue. If you are not familiar with pull requests, please read [this documentation](https://opensource.com/article/19/7/create-pull-request-github).

# Acknowledgements 

Thanks to [@evgenii-nikishin](https://github.com/evgenii-nikishin) for helping with JAX. And [@dibyaghosh](https://github.com/dibyaghosh) for helping with vmapped ensembles.
