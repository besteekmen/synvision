# SynVision

**Agentic Synthetic Data Generation for Computer Vision**

SynVision is an experimental project exploring the use of generative AI to address data scarcity in computer vision, with an initial focus on industrial defect detection.

The project aims to develop a reproducible and cost-efficient pipeline for generating, evaluating, and curating synthetic visual data.

## Research Motivation

Collecting representative samples of rare defects can be expensive and time-consuming. Synthetic data generation offers an alternative approach, but its effectiveness depends on realism, diversity, and relevance to downstream computer vision tasks.

The main research question is:

> Can quality-controlled, diffusion-generated synthetic data improve computer vision performance when real defective samples are scarce?

## Project Roadmap

- [ ] Reproducible diffusion-based image generation
- [ ] GPU inference benchmarking and cost analysis
- [ ] Controlled defect generation
- [ ] Synthetic image quality and diversity evaluation
- [ ] Agentic generation and refinement workflows
- [ ] Production deployment and monitoring
- [ ] Downstream computer vision evaluation

## Technology Stack

- Python 3.12
- PyTorch and CUDA
- Hugging Face Diffusers
- Hugging Face Transformers
- Jupyter Notebooks
- uv

## Local Development Environment

- Windows 11 with Ubuntu 24.04 (WSL2)
- NVIDIA GeForce RTX 4060 — 8 GB VRAM
- Visual Studio Code

## Getting Started

Install the project dependencies:

```bash
uv sync
```

Verify CUDA availability:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

For detailed environment setup, dependency installation,
and GPU configuration instructions, see the
[Development Environment Setup Guide](docs/setup.md).

## Acknowledgements

This project is being developed alongside the [Production AI Agents for Media Generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) course by DataTalksClub, with additional research-oriented extensions planned.