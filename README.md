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
- [x] Local and cloud GPU inference benchmarking
- [x] Generation cost analysis and workload scalability
- [ ] Controlled defect generation
- [ ] Synthetic image quality and diversity evaluation
- [ ] Agentic generation and refinement workflows
- [ ] Production deployment and monitoring
- [ ] Downstream computer vision evaluation

## Technology Stack

- Python
- PyTorch and CUDA
- Hugging Face Diffusers
- Hugging Face Transformers
- Pandas and Matplotlib
- Jupyter Notebooks
- uv
- Nebius AI Cloud

## Execution Environments

The project currently supports local GPU experimentation and has been benchmarked on cloud GPU infrastructure.

| Component | Local Environment | Cloud Environment |
|---|---|---|
| Platform | Ubuntu 24.04 (WSL2) | Nebius DevLab |
| GPU | NVIDIA RTX 4060 Laptop | NVIDIA L40S |
| GPU memory | 8 GB | 48 GB |
| Python | 3.12.3 | 3.13.18 |
| PyTorch | 2.11.0 | 2.13.0 |
| CUDA runtime | 12.8 | 13.0 |
| Development interface | Visual Studio Code | JupyterLab |

## Getting Started

Install the project dependencies:

```bash
uv sync
```

Verify CUDA availability:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

For detailed local environment setup, dependency installation, and GPU configuration instructions, see the [Development Environment Setup Guide](docs/setup.md).

The cloud experiment was executed using the official GPU environment provided by the Production AI Agents for Media Generation course on Nebius DevLab.

## Module 1 — Synthetic Image Generation and GPU Benchmarking

The first experiment establishes a text-to-image generation baseline for industrial defect synthesis using Stable Diffusion v1.5.

The same generation workload was executed locally and on Nebius to compare inference performance, infrastructure overhead, generation costs, and qualitative results.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Model | Stable Diffusion v1.5 |
| Precision | FP16 |
| Resolution | 512 × 512 |
| Scheduler | PNDMScheduler |
| Inference steps | 30 |
| Guidance scale | 7.5 |
| Generation attempts | 10 per environment |
| Random seeds | 42–51 |
| Generation strategy | Sequential |

The generated samples cover five industrial surface categories:

- Defect-free
- Fine scratch
- Deep scratch
- Dent
- Corrosion

Both experiments use the same pretrained model revision, prompts, negative prompts, seeds, and inference settings.

### Performance Results

| Metric | Local RTX 4060 Laptop | Nebius L40S |
|---|---:|---:|
| Model preparation | 255.73 s | 47.86 s |
| CUDA initialization | 1.1929 s | 0.1169 s |
| Model loading | 23.2083 s | 0.9769 s |
| Median generation latency | 3.63 s | 0.8591 s |
| Peak allocated VRAM | 3.18 GiB | 3.18 GiB |
| Generation attempts | 10 | 10 |
| Safety-filtered outputs | 1 | 1 |

The Nebius L40S achieved approximately **4.23× faster median generation**, corresponding to a **76.3% reduction in generation latency** under the tested configurations.

Differences in software versions, CPU, storage, and network conditions mean that these measurements represent an execution environment comparison rather than an isolated GPU benchmark.

#### Generation Latency

**Local RTX 4060 Laptop**

![Local generation latency](outputs/module01/generation_latency.png)

**Nebius L40S**

![Nebius generation latency](outputs/module01_nebius/generation_latency.png)

### Generated Samples

#### Local Experiment

![Local synthetic industrial surface generation](outputs/module01/generated_samples.png)

#### Nebius Experiment

![Cloud synthetic industrial surface generation](outputs/module01_nebius/generated_samples.png)

Both experiments produced visually plausible metallic textures. However, the model frequently generated repetitive grooves, ridges, and structural boundaries rather than the intended localized surface defects.

One output in each experiment was replaced with a black image by the built-in safety checker. These outputs were retained to document the limitations of the baseline generation process.

### Cloud Infrastructure Overhead

The cloud experiment also measured infrastructure startup and model preparation overhead.

| Measurement | Duration |
|---|---:|
| DevLab infrastructure startup | 543.60 s |
| JupyterLab accessibility from creation | 642.83 s |
| Model preparation | 47.86 s |
| CUDA initialization | 0.1169 s |
| Model loading | 0.9769 s |

Although cloud inference was substantially faster, infrastructure provisioning introduced a significant fixed overhead. This highlights the importance of workload size when evaluating cloud generation efficiency.

### Cost Analysis

The Nebius experiment was conducted in the `eu-north1` region on December 11, 2026, using a regular DevLab compute rate of **$1.56 per hour**.

Two cost scenarios were evaluated:

- **Cached model:** Includes infrastructure startup, CUDA initialization, and model loading.
- **Cold start:** Additionally includes the initial model download.

| Generation attempts | Cached cost/attempt | Cold-start cost/attempt |
|---:|---:|---:|
| 10 | $0.023976 | $0.026050 |
| 100 | $0.002733 | $0.002940 |
| 1,000 | $0.000608 | $0.000629 |
| 10,000 | $0.000396 | $0.000398 |

The projected cold-start compute cost for 1,000 generation attempts is approximately **$0.629 in total**, or **$0.000629 per attempt**.

![Nebius generation cost amortization](outputs/module01_nebius/cost_projection.png)

As generation volume increases, the fixed startup overhead is distributed across more generation attempts, reducing the projected cost per attempt.

These projections exclude interactive environment setup, idle time, storage, and other charges. They represent modeled compute costs rather than the actual cloud invoice.

The original local experiment also includes a cloud-equivalent cost estimate based on preemptible L40S pricing. Since the two estimates use different pricing and execution assumptions, they should not be interpreted as a direct comparison of actual costs.

### Key Findings

- Cloud GPU execution substantially reduces generation latency.
- Infrastructure startup overhead becomes less significant as generation volume increases.
- Faster inference does not resolve limitations in defect-specific prompt adherence or visual consistency.
- General-purpose text-to-image models provide limited control over localized industrial defects.
- Generated images require quality assessment and label validation before they can be used as labeled training data.

These findings motivate further investigation into controlled generation, image-conditioned inpainting, automated quality assessment, and agentic generation and refinement strategies.

### Experiment Resources

#### Local GPU Experiment

- [Experiment notebook](notebooks/module01_generation.ipynb)
- [Generation manifest](outputs/module01/generation_manifest.json)
- [Inference metrics](outputs/module01/metrics.csv)
- [Run metadata](outputs/module01/run_metadata.json)
- [Cost projection](outputs/module01/cost_projection.csv)
- [All experiment outputs](outputs/module01/)

#### Nebius Cloud GPU Experiment

- [Experiment notebook](notebooks/module01_nebius.ipynb)
- [Generation manifest](outputs/module01_nebius/generation_manifest.json)
- [Inference metrics](outputs/module01_nebius/metrics.csv)
- [Run metadata](outputs/module01_nebius/run_metadata.json)
- [Model preparation metadata](outputs/module01_nebius/model_preparation.json)
- [Cost projection](outputs/module01_nebius/cost_projection.csv)
- [Cost metadata](outputs/module01_nebius/cost_metadata.json)
- [All experiment outputs](outputs/module01_nebius/)

#### Additional Documentation

- [Detailed local vs. cloud benchmark comparison](docs/comparison.md)
- [Development environment setup](docs/setup.md)

## Future Research Directions

The baseline experiments highlight several directions for subsequent SynVision development:

- Mask-guided inpainting for localized defect synthesis.
- Image-conditioned generation to preserve material and surface characteristics.
- Automated evaluation of image quality, diversity, and defect relevance.
- Agentic workflows for generation, validation, and selective regeneration.
- Cost-aware generation strategies and efficient GPU utilization.
- Evaluation of synthetic data through downstream defect detection and classification tasks.

The long-term objective is to investigate not only whether synthetic industrial images can be generated efficiently, but also whether they provide measurable benefits for computer vision systems under limited real-data conditions.

## Acknowledgements

This project is being developed alongside the [Production AI Agents for Media Generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) course by DataTalksClub, with additional research-oriented extensions planned.

The cloud GPU benchmark was conducted using Nebius AI Cloud.