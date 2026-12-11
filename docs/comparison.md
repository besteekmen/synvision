# Module 1 — Local vs. Cloud Generation Benchmark

## Objective

Compare the computational performance of Stable Diffusion v1.5 for synthetic industrial defect image generation across a local consumer GPU and a cloud-based NVIDIA L40S GPU.

Both experiments use the same pretrained model revision, prompts, seeds and inference settings.

## 1. Experimental Configuration

| Parameter | Local | Nebius |
|---|---|---|
| Execution environment | WSL2 | DevLab |
| GPU | RTX 4060 Laptop | NVIDIA L40S |
| Nominal GPU memory | 8 GB | 48 GB |
| Python | 3.12.3 | 3.13.18 |
| PyTorch | 2.11.0 | 2.13.0 |
| CUDA runtime | 12.8 | 13.0 |
| Precision | FP16 | FP16 |
| Resolution | 512 × 512 | 512 × 512 |
| Inference steps | 30 | 30 |
| Guidance scale | 7.5 | 7.5 |
| Generation attempts | 10 | 10 |
| Seeds | 42–51 | 42–51 |

## 2. Performance Results

| Metric | Local | Nebius | Observed speedup |
|---|---:|---:|---:|
| Model preparation | 255.73 s | 47.86 s | 5.34× |
| CUDA initialization | 1.1929 s | 0.1169 s | 10.20× |
| Model loading | 23.2083 s | 0.9769 s | 23.76× |
| Median generation latency | 3.63 s | 0.8591 s | 4.23× |
| Peak allocated VRAM | 3.18 GiB | 3.18 GiB | — |
| Safety-filtered outputs | 1 | 1 | — |

The L40S achieved approximately 76% lower median generation latency than the local RTX 4060 Laptop GPU.

However, differences in software versions, CPU, storage and network conditions mean that these measurements represent an end-to-end environment comparison rather than an isolated GPU benchmark.

## 3. Cloud Startup Overhead

| Measurement | Duration |
|---|---:|
| DevLab provisioning and startup | 543.60 s |
| JupyterLab accessibility | 642.83 s |
| Model preparation | 47.86 s |
| CUDA initialization | 0.1169 s |
| Model loading | 0.9769 s |

Although cloud inference is significantly faster, infrastructure startup introduces substantial fixed overhead. This is particularly relevant for small generation workloads.

## 4. Cost Analysis

The Nebius experiment was conducted in the eu-north1 region on December 11, 2026, using a regular DevLab compute rate of $1.56 per hour.

| Generation attempts | Cached model | Cold start |
|---:|---:|---:|
| 10 | $0.023976 | $0.026050 |
| 100 | $0.002733 | $0.002940 |
| 1,000 | $0.000608 | $0.000629 |
| 10,000 | $0.000396 | $0.000398 |

All values represent projected compute cost per generation attempt.

The cold-start scenario includes the initial model download, while the cached-model scenario assumes that the model weights are already available.

These projections exclude interactive setup, idle time, storage and other charges. They do not represent the actual cloud invoice.

## 5. Qualitative Results

Both experiments produced plausible metallic textures but demonstrated limited control over the intended defect categories.

Common limitations include:

- Repetitive grooves and ridges instead of flat metallic surfaces.
- Insufficient distinction between scratches, dents and corrosion.
- Structural boundaries incorrectly representing localized defects.
- One safety-filtered output in each experiment.

Faster inference does not resolve these limitations. Generated images require additional validation before they can be used as labeled training data.

## 6. Reproducibility

### Local experiment

- [Notebook](../notebooks/module01_generation.ipynb)
- [Experiment outputs](../outputs/module01/)

### Nebius experiment

- [Notebook](../notebooks/module01_nebius.ipynb)
- [Experiment outputs](../outputs/module01_nebius/)

## 7. Conclusion

The Nebius L40S demonstrated substantially faster inference while maintaining similar allocated GPU memory requirements.

However, generation quality and semantic control remain the primary limitations for synthetic industrial defect generation. Future SynVision experiments will therefore focus on improving defect controllability, validating generated labels and assessing downstream computer vision performance.

Cloud execution provides a scalable infrastructure for these experiments, while local execution remains useful for development and small-scale prototyping.