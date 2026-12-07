# SynVision

**Agentic Synthetic Data Generation for Computer Vision**

SynVision is an experimental project exploring the use of generative AI to address data scarcity in computer vision, with an initial focus on industrial defect detection.

The project aims to develop a reproducible and cost-efficient pipeline for generating, evaluating, and curating synthetic visual data.

## Research Motivation

Collecting representative samples of rare defects can be expensive and time-consuming. Synthetic data generation offers an alternative approach, but its effectiveness depends on realism, diversity, and relevance to downstream computer vision tasks.

The main research question is:

> Can quality-controlled, diffusion-generated synthetic data improve computer vision performance when real defective samples are scarce?

## Project Roadmap

- [x] Reproducible diffusion-based image generation
- [x] GPU inference benchmarking and cost analysis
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

## Module 1 — Synthetic Image Generation and GPU Benchmarking

The first experiment establishes a text-to-image generation baseline for industrial defect synthesis using Stable Diffusion v1.5.

### Experimental Results

| Metric | Result |
|---|---|
| Model | Stable Diffusion v1.5 |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| Resolution | 512 × 512 |
| Generation attempts | 10 |
| Median generation time | 3.63 seconds |
| Peak allocated VRAM | 3.18 GiB |
| Projected cost per generation at N = 1,000 | ~$0.00075 |
| Execution | Local GPU |

The cost is a cloud-equivalent estimate based on Nebius preemptible L40S pricing, rather than an actual cloud charge.

### Generated Samples

![Synthetic industrial surface generation](outputs/module01/generated_samples.png)

### Key Findings

While the model successfully generated metallic textures, defect-specific prompt adherence and visual consistency remained limited. One output was also rejected by the built-in safety checker.

These findings motivate further investigation into controlled generation, image-conditioned inpainting, automated quality assessment and regeneration strategies.

### Experiment Resources

- [Experiment notebook](notebooks/module01_generation.ipynb)
- [Generation manifest](outputs/module01/generation_manifest.json)
- [Inference metrics](outputs/module01/metrics.csv)
- [Run metadata](outputs/module01/run_metadata.json)
- [Cost projection](outputs/module01/cost_projection.csv)
- [Development environment setup](docs/setup.md)

## Acknowledgements

This project is being developed alongside the [Production AI Agents for Media Generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) course by DataTalksClub, with additional research-oriented extensions planned.