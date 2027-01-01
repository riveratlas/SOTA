# State-of-the-Art AI & Machine Learning Models (River Atlas Hub)

[![Validate Catalog](https://github.com/riveratlas/SOTA/actions/workflows/validate.yml/badge.svg)](https://github.com/riveratlas/SOTA/actions/workflows/validate.yml)
[![arXiv Research Radar](https://github.com/riveratlas/SOTA/actions/workflows/arxiv-radar.yml/badge.svg)](https://github.com/riveratlas/SOTA/actions/workflows/arxiv-radar.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981)](LICENSE)

> **Central cross-domain hub of [River Atlas](https://github.com/riveratlas)** — linking six structured domain catalogs with verified primary papers, official codebases, an automated daily [**arXiv Research Radar (`RADAR.md`)**](RADAR.md), machine-readable `catalog.json` datasets, and [`atlas-kit`](https://github.com/riveratlas/atlas-kit) validation tooling.

[Organization](https://github.com/riveratlas) · [atlas-kit CLI](https://github.com/riveratlas/atlas-kit) · [Computer Vision](https://github.com/riveratlas/Computer-Vision) · [NLP](https://github.com/riveratlas/Natural-Language-Processing) · [Generative](https://github.com/riveratlas/Generative-Models) · [Multimodal](https://github.com/riveratlas/Multimodal-Models) · [RL](https://github.com/riveratlas/Reinforcement-Learning) · [Speech](https://github.com/riveratlas/Speech-Recognition)

---

## Domain Catalogs

| Domain | Repository | Highlighted Landmark Models | Machine-Readable Data |
|---|---|---|---|
| **Computer Vision** | [`riveratlas/Computer-Vision`](https://github.com/riveratlas/Computer-Vision) | ViT, EfficientNet, DETR, Mask R-CNN, SAM, MAE, MoCo | `catalog.json` |
| **Natural Language Processing** | [`riveratlas/Natural-Language-Processing`](https://github.com/riveratlas/Natural-Language-Processing) | Transformer, BERT, RoBERTa, T5, BART, GPT-3, GPT-4, DPR, ColBERT, mT5, XLM-R | `catalog.json` |
| **Generative Models** | [`riveratlas/Generative-Models`](https://github.com/riveratlas/Generative-Models) | StyleGAN, BigGAN, CycleGAN, VQ-VAE, NVAE, DDPM, Latent Diffusion, Imagen, WaveNet, LLaMA | `catalog.json` |
| **Multimodal Models** | [`riveratlas/Multimodal-Models`](https://github.com/riveratlas/Multimodal-Models) | CLIP, ALBEF, AV-HuBERT, DALL-E 2, BLIP, Flamingo, CoCa | `catalog.json` |
| **Reinforcement Learning** | [`riveratlas/Reinforcement-Learning`](https://github.com/riveratlas/Reinforcement-Learning) | DQN, Double/Dueling DQN, REINFORCE, PPO, A3C/A2C, SAC, MBPO, RND, MADDPG, HIRO, GAIL, MAML | `catalog.json` |
| **Speech Recognition** | [`riveratlas/Speech-Recognition`](https://github.com/riveratlas/Speech-Recognition) | Conformer, wav2vec 2.0, Deep Speech 2, HuBERT, RNN-Transducer, Whisper | `catalog.json` |

---

## Cross-Domain Landmark Reference

| Model | Domain | Year | Organization | Primary Paper | Official Code / Release |
|---|---|---:|---|---|---|
| **Transformer** | NLP | 2017 | Google Brain / Research | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | [tensorflow/tensor2tensor](https://github.com/tensorflow/tensor2tensor) |
| **PPO** | Reinforcement Learning | 2017 | OpenAI | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) | [openai/baselines](https://github.com/openai/baselines) |
| **BERT** | NLP | 2018 | Google AI Language | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) | [google-research/bert](https://github.com/google-research/bert) |
| **EfficientNet** | Computer Vision | 2019 | Google Research | [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | [tensorflow/tpu](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet) |
| **Vision Transformer (ViT)** | Computer Vision | 2020 | Google Research | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) | [google-research/vision_transformer](https://github.com/google-research/vision_transformer) |
| **CLIP** | Multimodal | 2021 | OpenAI | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) | [openai/CLIP](https://github.com/openai/CLIP) |
| **Latent Diffusion (Stable Diffusion)** | Generative | 2021 | LMU Munich / Runway / Stability | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) | [CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion) |
| **Whisper** | Speech Recognition | 2022 | OpenAI | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) | [openai/whisper](https://github.com/openai/whisper) |
| **Segment Anything (SAM)** | Computer Vision | 2023 | Meta AI Research | [arXiv:2304.02643](https://arxiv.org/abs/2304.02643) | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) |
| **GPT-4** | NLP / Multimodal | 2023 | OpenAI | [arXiv:2303.08774](https://arxiv.org/abs/2303.08774) | — |

---

## Programmatic Access

Every catalog in River Atlas ships with a validated [`catalog.json`](catalog.json) file compatible with [`riveratlas/atlas-kit`](https://github.com/riveratlas/atlas-kit):

```bash
pip install "git+https://github.com/riveratlas/atlas-kit.git"
atlas-kit validate catalog.json
atlas-kit query catalog.json --since 2020 --format markdown
atlas-kit export catalog.json --format bibtex -o sota.bib
```

---

## Contributing & License

Contributions follow the organization-wide [Contributing Guidelines](https://github.com/riveratlas/.github/blob/main/CONTRIBUTING.md). All paper links and claims must come directly from primary publications or official repositories.

Licensed under the [MIT License](LICENSE).
