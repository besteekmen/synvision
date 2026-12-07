# SynVision — Development Environment Setup

This guide documents the local development environment used for SynVision, an experimental project on agentic synthetic data generation for computer vision. It provides the setup steps needed to reproduce the development environment, run GPU-accelerated Python code and work with Jupyter notebooks in Visual Studio Code.

The environment was successfully tested on 7 December 2026. No cloud GPU is required for this setup.

## 1. Development environment

| Component | Configuration used |
| --- | --- |
| Host operating system | Windows 11 |
| Linux environment | Ubuntu 24.04.4 LTS (WSL2) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8 GB (8188 MiB reported) |
| NVIDIA driver | 596.36 |
| Driver-supported CUDA version | 13.2 |
| WSL system RAM | 7.6 GiB |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 |
| PyTorch CUDA runtime | CUDA 12.8 |
| Package and environment manager | uv 0.12.19 |
| IDE | Visual Studio Code 1.146.0 |
| Version control | Git 2.43.0 and GitHub |

### Why this stack?

- **WSL2:** Provides a Linux development environment on Windows with access to the NVIDIA GPU. It also prepares the project for Linux-based cloud and container deployment.
- **VS Code:** A free IDE with Python, Jupyter, Git and WSL integration.
- **uv:** Manages project dependencies, Python virtual environments and a lockfile for reproducible installations.
- **PyTorch and CUDA:** Provide GPU-accelerated deep learning and inference.
- **Hugging Face Diffusers:** Provides pretrained diffusion pipelines for image generation and later controlled generation experiments.
- **Jupyter:** Supports incremental experiments, visualizations and research documentation.

## 2. Prerequisites

This guide assumes a Windows machine with WSL2, Ubuntu, a compatible NVIDIA Windows driver, VS Code, Git, Python 3.12 and uv already installed. These tools were already present on the original development machine; the initial setup did not require reinstalling them.

For a fresh machine, use the official installation guides before continuing:

- [Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install)
- [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [VS Code with WSL](https://code.visualstudio.com/docs/remote/wsl)
- [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

Run the remaining terminal commands in Ubuntu (WSL), not Windows PowerShell, unless stated otherwise.

## 3. Verify the existing environment

Open Ubuntu and run:

```bash
lsb_release -a
uname -r
nvidia-smi
python3 --version
git --version
uv --version
code --version
free -h
df -h /
```

| Command | Purpose |
| --- | --- |
| `lsb_release -a` | Identify the Ubuntu release. |
| `uname -r` | Confirm that the Linux kernel is running under WSL2. |
| `nvidia-smi` | Check GPU visibility, driver version and VRAM usage. |
| `python3 --version` | Check the system Python version. |
| `git --version` | Check that Git is installed. |
| `uv --version` | Check that uv is installed. |
| `code --version` | Check that the VS Code command-line launcher is available. |
| `free -h` | Check available system RAM and swap. |
| `df -h /` | Check available space on the Linux filesystem. |

The original machine reported an RTX 4060 Laptop GPU, 8188 MiB of VRAM and only 134 MiB in use at the time of the check. The kernel contained `microsoft-standard-WSL2`.

**CUDA note:** The CUDA version reported by `nvidia-smi` describes the driver's supported CUDA version, not the version of a locally installed CUDA Toolkit. PyTorch uses its own packaged CUDA runtime. For this setup, no separate CUDA Toolkit, cuDNN installation or Linux NVIDIA graphics driver was needed. WSL uses the NVIDIA driver installed on Windows.

**Storage note:** WSL's reported virtual disk capacity is not necessarily the actual free space on the Windows host. Model downloads consume host storage as the virtual disk grows.

## 4. Reproduce the existing repository (recommended for new contributors)

Once the repository has been published, contributors do not need to repeat its initialization or dependency installation history. Clone it and install the locked dependencies:

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/besteekmen/synvision.git
cd synvision
uv sync --locked
code .
```

`uv sync --locked` creates the project environment if needed and installs the dependencies recorded in `uv.lock`, without changing the lockfile. This is the preferred way to reproduce the published environment. The default development dependency group is included.

The locked configuration targets the NVIDIA CUDA environment described in this guide; exact compatibility on other operating systems or hardware has not been tested.

Continue with the VS Code configuration in Section 5.2, the verification commands in Section 8 and the notebook instructions in Section 12. Sections 5.1–11 also document how the original repository was created from scratch; do not repeat the initialization, dependency-add or Git creation steps in an existing clone.

## 5. Create the project and configure VS Code

### 5.1. Create the project directory (original setup)

```bash
mkdir -p ~/projects/synvision
cd ~/projects/synvision
pwd
code .
```

The original project was created at `/home/beste/projects/synvision`. Keeping source files inside the Linux filesystem rather than `/mnt/c/` helps avoid cross-filesystem overhead when using Linux development tools.

`code .` opens the current directory in VS Code through WSL.

### 5.2. Configure VS Code

Confirm that the bottom-left remote indicator displays `WSL: Ubuntu`.

Open Extensions with `Ctrl+Shift+X` and ensure the following extensions are available:

| Extension | Publisher | Purpose |
| --- | --- | --- |
| WSL | Microsoft | Connect VS Code to the Linux environment. |
| Python | Microsoft | Python development and interpreter selection. |
| Pylance | Microsoft | Python language analysis and completion. |
| Jupyter | Microsoft | Run and edit notebooks. |
| Ruff | Astral Software | Recommended linting and formatting integration. |

The WSL extension runs on the Windows side; install the Python, Jupyter and other workspace extensions in WSL when VS Code offers **Install in WSL: Ubuntu**.

Open the integrated terminal with `` Ctrl+` `` and verify that `pwd` points to the project directory. All subsequent commands can be run there.

## 6. Initialize the Python project

```bash
uv init --bare --python 3.12
uv python pin 3.12
uv venv --python 3.12
source .venv/bin/activate
```

| Command | Purpose |
| --- | --- |
| `uv init --bare --python 3.12` | Create minimal project metadata in `pyproject.toml` without application boilerplate. |
| `uv python pin 3.12` | Record the intended Python minor version in `.python-version`. |
| `uv venv --python 3.12` | Create the isolated `.venv` environment. |
| `source .venv/bin/activate` | Activate the environment for ordinary shell commands. |

Verify the interpreter:

```bash
which python
python --version
cat pyproject.toml
```

Original interpreter output:

```text
/home/beste/projects/synvision/.venv/bin/python
Python 3.12.3
```

In VS Code, press `Ctrl+Shift+P`, select **Python: Select Interpreter**, and choose the interpreter at `.venv/bin/python` in the project directory.

Activation is convenient for interactive work but is not required when using `uv run`, which automatically runs commands in the project environment.

## 7. Install project dependencies

### 7.1. Install CUDA-enabled PyTorch

```bash
UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 uv add torch torchvision --index pytorch-cu128=https://download.pytorch.org/whl/cu128
```

This is the installation command that succeeded on the original machine. The timeout and retry settings allow for slow downloads of large GPU dependencies.

`uv add` installs the packages and records them in `pyproject.toml` and `uv.lock`. `torchvision` provides image processing utilities and computer vision functionality.

The named index selects the official PyTorch CUDA 12.8 package repository. CUDA 12.8 is compatible with the original machine's newer NVIDIA driver; the runtime does not have to match the driver's maximum supported CUDA version.

After installation, edit the generated PyTorch index section in `pyproject.toml` to include `explicit = true`:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

This restricts the named index to packages explicitly assigned to it, allowing ordinary dependencies to be resolved through standard PyPI.

### 7.2. Install generative AI libraries

```bash
uv add diffusers transformers accelerate safetensors huggingface-hub sentencepiece
```

| Package | Purpose |
| --- | --- |
| `diffusers` | Pretrained diffusion pipelines and schedulers. |
| `transformers` | Text and vision encoders and tokenizers. |
| `accelerate` | Memory-aware inference and model offloading. |
| `safetensors` | Loading model weights in the safetensors format. |
| `huggingface-hub` | Downloading model files from Hugging Face. |
| `sentencepiece` | Tokenization for models that require it. |

### 7.3. Install data processing and visualization libraries

```bash
uv add numpy pandas pillow matplotlib
```

| Package | Purpose |
| --- | --- |
| `numpy` | Numerical operations and arrays. |
| `pandas` | Experiment metadata, timings and benchmark tables. |
| `pillow` | Image loading, processing and saving. |
| `matplotlib` | Visualization of images and experimental results. |

### 7.4. Install development dependencies

```bash
uv add --dev ipykernel ruff pytest
```

`ipykernel` enables notebook execution in VS Code, `ruff` provides linting and formatting, and `pytest` supports automated tests. The `--dev` flag places these packages in a separate development dependency group rather than the runtime dependency list. A full standalone Jupyter installation was not needed.

These commands install libraries, not pretrained diffusion model weights. The model will be selected and downloaded during the generation experiment.

## 8. Verify the environment

### 8.1. Check CUDA availability

```bash
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Observed output:

```text
2.11.0+cu128
True
```

### 8.2. Test actual GPU computation

```bash
uv run python - <<'PY'
import torch

print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
print("BF16 supported:", torch.cuda.is_bf16_supported())

properties = torch.cuda.get_device_properties(0)
print(f"Total VRAM: {properties.total_memory / 1024**3:.2f} GiB")

x = torch.randn(1024, 1024, device="cuda")
y = torch.randn(1024, 1024, device="cuda")
z = x @ y
torch.cuda.synchronize()

print("Result shape:", z.shape)
print("Result device:", z.device)
print("GPU computation successful!")
PY
```

This test allocates tensors directly on the GPU, performs matrix multiplication and waits for CUDA operations to finish. It verifies actual GPU computation rather than only device detection. The test passed on the original machine.

### 8.3. Check package imports

```bash
uv run python - <<'PY'
import torch
import diffusers
import transformers
import accelerate
import safetensors
import huggingface_hub
import sentencepiece
import numpy
import pandas
import PIL
import matplotlib
import ipykernel

print("PyTorch:", torch.__version__)
print("Diffusers:", diffusers.__version__)
print("Transformers:", transformers.__version__)
print("Accelerate:", accelerate.__version__)
print("CUDA available:", torch.cuda.is_available())
print("\nAll imports successful!")
PY
```

All imports succeeded during the original setup. This is an environment smoke test; model-specific compatibility will be verified when loading the selected diffusion pipeline.

## 9. Dependency configuration and reproducibility

The following `pyproject.toml` was recorded after the successful initial installation:

```toml
[project]
name = "synvision"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "accelerate>=1.16.0",
    "diffusers>=0.43.0",
    "huggingface-hub>=2.6.0",
    "matplotlib>=3.11.2",
    "numpy>=2.5.4",
    "pandas>=3.1.2",
    "pillow>=13.0.0",
    "safetensors>=0.8.0",
    "sentencepiece>=0.2.3",
    "torch>=2.11.0",
    "torchvision>=0.26.0",
    "transformers>=5.26.0",
]

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[dependency-groups]
dev = [
    "ipykernel>=7.4.0",
    "pytest>=9.2.0",
    "ruff>=0.17.6",
]
```

The commands in Section 7 may resolve newer versions when repeated at a later date. The configuration above is a historical snapshot, not a substitute for the lockfile.

| File | Role |
| --- | --- |
| `pyproject.toml` | Declares project metadata, dependencies and package sources. |
| `uv.lock` | Records resolved versions and package sources for reproducible installations. |
| `.python-version` | Specifies the intended Python version (`3.12`). |
| `.venv/` | Contains the local installed environment; excluded from Git. |

Commit the first three files to version control. Do not commit `.venv/`. For exact dependency reproduction, use the lockfile from the relevant project commit rather than rerunning `uv add`.

## 10. Prepare the repository structure

### 10.1. Create directories and files

```bash
mkdir -p notebooks
mkdir -p src/synvision
mkdir -p configs
mkdir -p outputs/module01/images
mkdir -p docs
mkdir -p tests

touch src/synvision/__init__.py
touch README.md
touch .gitignore
touch docs/setup.md
```

Intended initial structure (including the notebook created in Section 12):

```text
synvision/
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── README.md
├── configs/
├── docs/
│   └── setup.md
├── notebooks/
│   └── module01_generation.ipynb
├── outputs/
│   └── module01/
│       └── images/
├── src/
│   └── synvision/
│       └── __init__.py
└── tests/
```

Notebooks contain experiments; reusable code can later move into `src/synvision/`. Configuration, documentation, generated samples and automated tests each have their own location. The initial layout does not yet constitute an installed Python package; packaging can be configured when reusable modules are implemented.

Git does not track empty directories, so some directories will only appear on GitHub after files are added to them.

### 10.2. Configure `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
build/
dist/

# Virtual environments
.venv/
venv/

# Jupyter
.ipynb_checkpoints/

# Development tools
.pytest_cache/
.ruff_cache/
.mypy_cache/
.coverage
.vscode/
.idea/

# Environment variables and secrets
.env
.env.*
!.env.example
*.pem
*.key

# Model weights and checkpoints
models/
checkpoints/
*.safetensors
*.ckpt
*.pt
*.pth
*.onnx

# Downloaded datasets
data/
datasets/

# Large generated artifacts
*.mp4
*.avi
*.mov

# Operating system files
.DS_Store
Thumbs.db
```

Keep the small Module 1 image samples and benchmark results under `outputs/` in Git. Large generated datasets should be excluded as the project grows. Review notebook outputs and staged files for credentials or private data before pushing publicly.

### 10.3. Prepare the README

The initial `README.md` describes the project objective, research motivation, planned roadmap, technology stack, local environment, basic installation commands and acknowledgement of the DataTalksClub course. Planned features are explicitly distinguished from completed work.

## 11. Set up Git and GitHub

These steps document the original repository creation. Contributors cloning the existing repository should skip them.

### 11.1. Initialize the local repository

```bash
git init -b main
git config user.name
git config user.email
```

Use an existing Git identity or configure a repository-specific name and GitHub email if needed. A GitHub noreply address can be used to keep a personal email private.

### 11.2. Create the initial commit

```bash
git status --short
git add .
git diff --cached --stat
git commit -m "chore: initialize SynVision project and development environment"
```

Before committing, confirm that `.venv/`, credentials and large model files are not staged. The commit records the initial reproducible development environment.

### 11.3. Create the remote repository

The original repository was created at [GitHub — New repository](https://github.com/new) using the following settings:

| Setting | Value |
| --- | --- |
| Repository | `besteekmen/synvision` |
| Visibility | Public |
| Default branch | `main` (from local push) |
| Initialize with README | No |
| Add .gitignore | No |
| Add license | No, at initial creation |

Description:

> Agentic synthetic data generation and evaluation for computer vision, focusing on industrial defect detection and cost-efficient GPU inference.

The remote was initialized empty because the local repository already contained a README and an initial commit. A code license may be added separately; model and dataset licenses must also be respected.

### 11.4. Connect and push

```bash
git remote add origin https://github.com/besteekmen/synvision.git
git remote -v
git push -u origin main
```

The `-u` flag establishes the upstream branch so subsequent commits can be pushed with `git push`.

Suggested repository topics: `computer-vision`, `synthetic-data`, `generative-ai`, `diffusion-models`, `defect-detection`, `pytorch`, `gpu-inference`, `ai-agents`, `anomaly-detection`, `datatalksclub`.

## 12. Configure and verify the Jupyter notebook

Create `notebooks/module01_generation.ipynb` in VS Code (or open the existing file in a clone). Click **Select Kernel → Python Environments** and select the project's `.venv/bin/python` interpreter.

Run the following cell:

```python
import sys
import torch

print("Python executable:", sys.executable)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
```

Observed output on the original machine:

```text
Python executable: /home/beste/projects/synvision/.venv/bin/python
PyTorch version: 2.11.0+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

This verifies that VS Code's notebook kernel uses the correct virtual environment and has access to the local GPU.

## 13. Routine development workflow

After the initial setup, open the project and synchronize dependencies as needed:

```bash
cd ~/projects/synvision
uv sync --locked
code .
```

Useful commands:

| Command | Purpose |
| --- | --- |
| `uv run python script.py` | Run a Python script in the project environment. |
| `uv add <package>` | Add a runtime dependency and update the lockfile. |
| `uv add --dev <package>` | Add a development dependency. |
| `uv run ruff check .` | Run lint checks. |
| `uv run ruff format .` | Format Python code. |
| `uv run pytest` | Run tests once they have been implemented. |
| `git status` | Review local changes. |
| `git log --oneline -5` | Inspect recent commits. |

For the setup documentation itself, save this file as `docs/setup.md`, then commit it along with the intended changes:

```bash
git add docs/setup.md
git commit -m "docs: document local GPU development setup"
git push
```

## 14. Setup completion checklist

- [x] Ubuntu and WSL2 verified.
- [x] NVIDIA GPU visible inside WSL.
- [x] VS Code and Python environment configured.
- [x] Isolated uv project environment created.
- [x] CUDA-enabled PyTorch installed.
- [x] GPU matrix multiplication test passed.
- [x] Required Python package imports passed.
- [x] Local project structure and Git repository prepared.
- [x] GitHub repository setup completed.
- [x] Jupyter notebook kernel verified with CUDA.

The environment is ready for Module 1. Pretrained diffusion model selection, downloading weights, image generation, inference benchmarking and cost analysis are separate experimental steps and are not covered by this setup guide.

## References

- [DataTalksClub — Production AI Agents for Media Generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation)
- [PyTorch installation guide](https://pytorch.org/get-started/locally/)
- [uv — PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [uv — Projects](https://docs.astral.sh/uv/guides/projects/)
- [Hugging Face Diffusers documentation](https://huggingface.co/docs/diffusers/index)
- [GitHub — Adding locally hosted code to GitHub](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
