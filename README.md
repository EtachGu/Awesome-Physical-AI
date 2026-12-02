# Awesome Physical AI
[![Awesome](https://awesome.re/badge.svg)](https://awesome.re) [![GitHub stars](https://img.shields.io/github/stars/EtachGu/Awesome-Physical-AI?style=social)](https://github.com/EtachGu/Awesome-Physical-AI/stargazers) 

This repository provides a curated list of academic papers and resources on **Physical AI** — focusing on Foundation models, Vision-Language-Action (VLA) models, World models, Embodied AI and Resources of Relation Research and Application .

Contributions are welcome! Please feel free to submit pull requests or reach out via email to add papers!
If you find this repository useful, please consider citing and giving this list a star ⭐. Feel free to share it with others!

---

## Table of Contents

- [Foundations](#foundations)
  - [Vision-Language Backbones](#vision-language-backbones)
  - [Visual Representations](#visual-representations)
- [VLA Architectures](#vla-architectures)
  - [End-to-End VLAs](#end-to-end-vlas)
  - [Modular VLAs](#modular-vlas)
  - [Compact & Efficient VLAs](#compact--efficient-vlas)
- [Action Representation & Policy Decoding](#action-representation--policy-decoding)
  - [Action Tokenization & Representation Formats](#action-tokenization--representation-formats)
  - [Autoregressive & Discrete Decoding](#autoregressive--discrete-decoding)
  - [Discrete Diffusion VLAs](#discrete-diffusion-vlas)
  - [Continuous Diffusion & Flow Matching Policies](#continuous-diffusion--flow-matching-policies)
- [World Models](#world-models)
  - [JEPA & Latent Prediction](#jepa--latent-prediction)
  - [Generative World Models](#generative-world-models)
  - [Embodied World Models](#embodied-world-models)
- [Reasoning & Planning](#reasoning--planning)
  - [Chain-of-Thought & Deliberation](#chain-of-thought--deliberation)
  - [Error Detection & Recovery](#error-detection--recovery)
- [Learning Paradigms](#learning-paradigms)
  - [Imitation Learning](#imitation-learning)
  - [Reinforcement Learning & Reward Design](#reinforcement-learning--reward-design)
- [Data Curation & Synthesis](#data-curation--synthesis)
- [Scaling & Generalization](#scaling--generalization)
  - [Scaling Laws](#scaling-laws)
  - [Cross-Embodiment Transfer](#cross-embodiment-transfer)
  - [Open-Vocabulary Generalization](#open-vocabulary-generalization)
- [Deployment](#deployment)
  - [Quantization & Compression](#quantization--compression)
  - [Real-Time Control](#real-time-control)
- [Safety & Alignment](#safety--alignment)
- [Lifelong Learning](#lifelong-learning)
- [Applications](#applications)
  - [Humanoid Robots](#humanoid-robots)
  - [Manipulation](#manipulation)
  - [Navigation](#navigation)
- [Sim-to-Real Transfer](#sim-to-real-transfer)
- [Surveys](#surveys)
- [Resources](#resources)
  - [Datasets & Benchmarks](#datasets--benchmarks)
  - [Simulation Platforms](#simulation-platforms)
- [Companies & Projects](#companies--projects)
- [Related Works](#related-works)

---

## Foundations

> Core perception and representation models that serve as the bedrock for Physical AI systems.

### Vision-Language Backbones

> Foundational VLMs aligning vision and language, widely used as pretrained backbones for robotics.

- **CLIP**: "Learning Transferable Visual Models From Natural Language Supervision", *ICML 2021*. [[Paper](https://arxiv.org/abs/2103.00020)] [[Code](https://github.com/openai/CLIP)]
- **SigLIP**: "Sigmoid Loss for Language Image Pre-Training", *ICCV 2023*. [[Paper](https://arxiv.org/abs/2303.15343)]
- **PaLI-X**: "PaLI-X: On Scaling up a Multilingual Vision and Language Model", *CVPR 2024*. [[Paper](https://arxiv.org/abs/2305.18565)]
- **LLaVA**: "Visual Instruction Tuning", *NeurIPS 2023*. [[Paper](https://arxiv.org/abs/2304.08485)] [[Project](https://llava-vl.github.io/)]
- **Prismatic VLMs**: "Investigating the Design Space of Visually-Conditioned Language Models", *ICML 2024*. [[Paper](https://arxiv.org/abs/2402.07865)] [[Code](https://github.com/TRI-ML/prismatic-vlms)]

### Visual Representations

> Self-supervised encoders and dense perception models for robotic state estimation.

- **DINOv2**: "Learning Robust Visual Features without Supervision", *arXiv, Apr 2023*. [[Paper](https://arxiv.org/abs/2304.07193)] [[Code](https://github.com/facebookresearch/dinov2)]
- **SAM**: "Segment Anything", *ICCV 2023*. [[Paper](https://arxiv.org/abs/2304.02643)] [[Project](https://segment-anything.com/)]
- **R3M**: "A Universal Visual Representation for Robot Manipulation", *CoRL 2022*. [[Paper](https://arxiv.org/abs/2203.12601)] [[Code](https://github.com/facebookresearch/r3m)]
- **MVP**: "Masked Visual Pre-training for Motor Control", *arXiv, Mar 2022*. [[Paper](https://arxiv.org/abs/2203.06173)] [[Project](https://tetexiao.com/projects/mvp)]
- **Grounding DINO**: "Marrying DINO with Grounded Pre-Training for Open-Set Object Detection", *ECCV 2024*. [[Paper](https://arxiv.org/abs/2303.05499)] [[Code](https://github.com/IDEA-Research/GroundingDINO)]

---

## VLA Architectures

### End-to-End VLAs

> Monolithic models processing vision, language, and actions in a unified architecture (often as interleaved tokens).

- **RT-1**: "Robotics Transformer for Real-World Control at Scale", *RSS 2023*. [[Paper](https://arxiv.org/abs/2212.06817)] [[Project](https://robotics-transformer1.github.io/)]
- **RT-2**: "Vision-Language-Action Models Transfer Web Knowledge to Robotic Control", *CoRL 2023*. [[Paper](https://arxiv.org/abs/2307.15818)] [[Project](https://robotics-transformer2.github.io/)]
- **OpenVLA**: "An Open-Source Vision-Language-Action Model", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2406.09246)] [[Project](https://openvla.github.io/)] [[Code](https://github.com/openvla/openvla)]
- **PaLM-E**: "An Embodied Multimodal Language Model", *ICML 2023*. [[Paper](https://arxiv.org/abs/2303.03378)] [[Project](https://palm-e.github.io/)]
- **VIMA**: "General Robot Manipulation with Multimodal Prompts", *ICML 2023*. [[Paper](https://arxiv.org/abs/2210.03094)] [[Project](https://vima.cs.stanford.edu/)]
- **Gato**: "A Generalist Agent", *TMLR 2022*. [[Paper](https://arxiv.org/abs/2205.06175)]
- **RoboFlamingo**: "Vision-Language Foundation Models as Effective Robot Imitators", *ICLR 2024*. [[Paper](https://arxiv.org/abs/2311.01378)]
- **Magma**: "A Foundation Model for Multimodal AI Agents", *arXiv, Feb 2025*. [[Paper](https://arxiv.org/abs/2502.13130)] [[Code](https://github.com/microsoft/Magma)]
- **RoboVLMs**: "Towards Generalist Robot Policies", *arXiv, Dec 2024*. [[Paper](https://arxiv.org/abs/2412.14058)]
- **π0.5 / π0.6**: *Physical Intelligence, 2025*. [[Paper](https://arxiv.org/abs/2504.16054)] [[Blog](https://www.pi.website/blog/pi05)] *(See also: Continuous Policies for flow-matching core)*
- **GR-3**: *ByteDance Seed, Jul 2025*. [[Paper](https://arxiv.org/abs/2507.15493)]
- **UniVLA**: "Unified Vision-Language-Action Model", *arXiv, Jun 2025*. [[Paper](https://arxiv.org/abs/2506.19850)] [[Code](https://github.com/baaivision/UniVLA)]
- **SpatialVLA**: "Exploring Spatial Representations for Visual-Language-Action Model", *arXiv, Jan 2025*. [[Paper](https://arxiv.org/abs/2501.15830)]
- **GraspVLA**: "A Grasping Foundation Model Pre-trained on Billion-scale Synthetic Action Data", *CoRL 2025*. [[Paper](https://arxiv.org/abs/2505.03233)]
- **VLA-0**: "Building State-of-the-Art VLAs with Zero Modification", *NVIDIA, 2025*. [[Paper](https://arxiv.org/abs/2510.13054)]
- **ThinkAct**: "Vision-Language-Action Reasoning via Reinforced Visual Latent Planning", *NeurIPS 2025*. [[Paper](https://arxiv.org/abs/2507.16815)]
- **OmniVLA**: "Physically-Grounded Multimodal VLA with Unified Multi-Sensor Perception", *Microsoft, 2025*. [[Paper](https://arxiv.org/abs/2511.01210)]
- **RoboBrain**: "A Unified Brain Model for Robotic Manipulation", *CVPR 2025*. [[Paper](https://arxiv.org/abs/2502.21257)]
- **DexGraspVLA**: "Towards General Dexterous Grasping", *PsiBot, 2025*. [[Paper](https://arxiv.org/abs/2502.20900)]
- **Motus**: "A Unified Latent Action World Model", *arXiv, Dec 2024*. [[Paper](https://arxiv.org/abs/2512.13030)]
- **InternVLA-A1/M1**: *InternRobotics, 2025-2026*. [[Paper](https://arxiv.org/abs/2601.02456)] [[Paper](https://arxiv.org/abs/2510.13778)]
- **FLOWER**: "Flow-based VLA for CALVIN Benchmark", *arXiv, 2025*.
- **EO-1**: "EmbodiedOneVision: Interleaved Vision-Text-Action Pretraining", *arXiv, Aug 2025*. [[Paper](https://arxiv.org/abs/2508.21112)]
- **LingBot-VLA**: "A Pragmatic VLA Foundation Model", *Ant Group, Jan 2026*. [[Paper](https://arxiv.org/abs/2601.18692)]

### Modular VLAs

> Decoupling high-level semantic reasoning (VLM) from low-level motor execution (specialized policies).

- **CogACT**: "Synergizing Cognition and Action", *arXiv, Nov 2024*. [[Paper](https://arxiv.org/abs/2411.19650)]
- **Gemini Robotics**: "Bringing AI into the Physical World", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.20020)] *(See also: CoT section for thinking)*
- **Helix**: "A Vision-Language-Action Model for Generalist Humanoid Control", *arXiv, Apr 2025*.
- **SayCan**: "Do As I Can, Not As I Say", *CoRL 2022*. [[Paper](https://arxiv.org/abs/2204.01691)]
- **Code as Policies**: "Language Model Programs for Embodied Control", *arXiv, Sep 2022*. [[Paper](https://arxiv.org/abs/2209.07753)]
- **Inner Monologue**: "Embodied Reasoning through Planning with Language Models", *CoRL 2022*. [[Paper](https://arxiv.org/abs/2207.05608)]
- **HybridVLA**: "Collaborative Diffusion and Autoregression", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.10631)]
- **OpenHelix**: "Open-Source Dual-System VLA Model", *arXiv, May 2025*. [[Paper](https://arxiv.org/abs/2505.03912)]
- **OneTwoVLA**: "Unified VLA with Adaptive Reasoning", *arXiv, May 2025*. [[Paper](https://arxiv.org/abs/2505.11917)]
- **DualVLA**: "Partial Decoupling of Reasoning and Action", *arXiv, Nov 2025*. [[Paper](https://arxiv.org/abs/2511.22134)]

### Compact & Efficient VLAs

> Lightweight architectures for edge deployment and fast inference.

- **TinyVLA**: "Towards Fast, Data-Efficient Vision-Language-Action Models", *arXiv, Apr 2025*. [[Paper](https://arxiv.org/abs/2409.12514)]
- **SmolVLA**: "A Small Vision-Language-Action Model", *arXiv, Jun 2025*. [[Paper](https://huggingface.co/blog/smolvla)] [[Code](https://github.com/huggingface/lerobot)]
- **BitVLA**: "1-bit Vision-Language-Action Models", *arXiv, Jun 2025*. [[Paper](https://arxiv.org/abs/2506.07530)]
- **MoLe-VLA**: "Dynamic Layer-skipping via Mixture-of-Layers", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.20384)]
- **NORA / NORA-1.5**: "Small Open-Sourced Generalist VLA", *arXiv, 2025*. [[Paper](https://arxiv.org/abs/2504.19854)] [[Paper](https://arxiv.org/abs/2511.14659)]
- **DynamicVLA**: "Compact 0.4B VLA for Dynamic Object Manipulation", *arXiv, Jan 2026*. [[Paper](https://arxiv.org/abs/2601.22153)]

---

## Action Representation & Policy Decoding

> **Note**: This section is split to clearly distinguish **how actions are formatted (Representation)** from **how policies generate them (Decoding/Architecture)**.

### Action Tokenization & Representation Formats

> Converting continuous motor commands into structured formats (discrete tokens, chunks, or latent codes).

- **FAST**: "Efficient Action Tokenization via Frequency-Space Compression", *arXiv, Jan 2025*. [[Paper](https://arxiv.org/abs/2501.09747)]
- **FASTer**: "Learnable Action Tokenizer with RVQ and Frequency L1 Loss", *ICLR 2026 Submission*.
- **OmniSAT**: "B-Spline-based Compact Action Tokenization", *ICLR 2026 Submission*.
- **ACT**: "Action Chunking with Transformers for Bimanual Manipulation", *RSS 2023*. [[Paper](https://arxiv.org/abs/2304.13705)] [[Code](https://github.com/tonyzhaozh/act)]
- **VQ-VLA**: "Scaling Vector-Quantized Action Tokenizers", *ICCV 2025*. [[Paper](https://arxiv.org/abs/2507.01016)]
- **Behavior Transformers**: "Cloning k Modes with One Stone", *NeurIPS 2022*. [[Paper](https://arxiv.org/abs/2206.11251)]

### Autoregressive & Discrete Decoding

> VLAs that generate discrete action tokens sequentially (next-token prediction).

- *Note: Most End-to-End VLAs (RT-2, OpenVLA, UniVLA) fall into this category by default. Key innovations in this sub-area include:*
- **GR-1 / GR-2**: "Generative Video-Language-Action Models", *ICLR 2024 / arXiv 2024*. [[Paper](https://arxiv.org/abs/2312.13139)] [[Paper](https://arxiv.org/abs/2410.06158)]
- **LAPA**: "Latent Action Pretraining from Videos", *arXiv, Oct 2024*. [[Paper](https://arxiv.org/abs/2410.11758)]
- **Actions as Language**: "Fine-Tuning VLMs into VLAs Without Catastrophic Forgetting", *ICLR 2026 Submission*.

### Discrete Diffusion VLAs

> Using discrete diffusion models to generate action tokens in parallel, speeding up inference over AR.

- **Discrete Diffusion VLA**: "Bringing Discrete Diffusion to Action Decoding", *arXiv, Aug 2025*. [[Paper](https://arxiv.org/abs/2508.20072)]
- **dVLA**: "Diffusion VLA with Multimodal Chain-of-Thought", *ICLR 2026 Submission*.
- **DIVA**: "Discrete Diffusion for Parallelized Action Generation", *ICLR 2026 Submission*.
- **Unified Diffusion VLA**: "Joint Discrete Denoising for Frames and Actions", *ICLR 2026 Submission*.
- **LLaDA-VLA**: "Vision Language Diffusion Action Models", *arXiv, Sep 2025*. [[Paper](https://arxiv.org/abs/2506.14932)]

### Continuous Diffusion & Flow Matching Policies

> Generating continuous trajectories (rather than discrete tokens) via diffusion or flow matching for high-frequency, dexterous control.

- **π₀ (pi-zero)**: "A Vision-Language-Action Flow Model", *arXiv, Oct 2024*. [[Paper](https://arxiv.org/abs/2410.24164)]
- **Diffusion Policy**: "Visuomotor Policy Learning via Action Diffusion", *RSS 2023*. [[Paper](https://arxiv.org/abs/2303.04137)] [[Code](https://github.com/real-stanford/diffusion_policy)]
- **Octo**: "An Open-Source Generalist Robot Policy", *RSS 2024*. [[Paper](https://arxiv.org/abs/2405.12213)]
- **RDT-1B**: "A Diffusion Foundation Model for Bimanual Manipulation", *arXiv, Oct 2024*. [[Paper](https://arxiv.org/abs/2410.07864)]
- **DexVLA**: "VLM with Plug-In Diffusion Expert", *arXiv, Feb 2025*. [[Paper](https://arxiv.org/abs/2502.05855)]
- **Consistency Policy**: "Accelerated Visuomotor Policies via Consistency Distillation", *RSS 2024*. [[Paper](https://arxiv.org/abs/2405.07503)]
- **Dita**: "Scaling Diffusion Transformer for Generalist Policy", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2410.15959v4)]
- **Streaming Flow Policy**: "Simplifying diffusion/flow-matching policies", *CoRL 2025 Oral*. [[Paper](https://arxiv.org/abs/2505.21851)]
- **ManiFlow**: "General Robot Policy via Consistency Flow Training", *CoRL 2025*. [[Paper](https://arxiv.org/abs/2509.01819)]
- **GPC**: "Test-time Distribution-level Composition of Flow/Diffusion Policies", *arXiv, Oct 2025*. [[Paper](https://arxiv.org/abs/2510.01068)]

---

## World Models

> Internal models of the environment that enable prediction, planning, and simulation in the mind of the agent. *(Moved before Reasoning to support "Simulate then Reason" flow)*

### JEPA & Latent Prediction

> Predicting abstract latent states (not pixels) for efficient world modeling.

- "A Path Towards Autonomous Machine Intelligence", *Meta AI, Jun 2022*. [[Paper](https://openreview.net/pdf?id=BZ5a1r-kVsf)]
- **I-JEPA / V-JEPA**: "Joint-Embedding Predictive Architecture", *CVPR 2023 / arXiv 2024*. [[Paper](https://arxiv.org/abs/2301.08243)] [[Paper](https://arxiv.org/abs/2402.03014)]
- **V-JEPA 2**: "Self-Supervised Video Models Enable Understanding, Prediction and Planning", *Meta, Jun 2025*. [[Paper](https://arxiv.org/abs/2506.09985)]

### Generative World Models

> Generating pixels, video, or interactive 3D environments.

- **World Models**: *NeurIPS 2018*. [[Paper](https://arxiv.org/abs/1803.10122)]
- **DreamerV3**: "Mastering Diverse Domains through World Models", *arXiv, Jan 2023*. [[Paper](https://arxiv.org/abs/2301.04104)]
- **Genie / Genie 2**: "Generative Interactive Environments", *ICML 2024 / DeepMind 2024*. [[Paper](https://arxiv.org/abs/2402.15391)] [[Blog](https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/)]
- **Sora**: "Video Generation Models as World Simulators", *OpenAI, Feb 2024*. [[Blog](https://openai.com/research/video-generation-models-as-world-simulators)]
- **DIAMOND**: "Diffusion for World Modeling", *NeurIPS 2024*. [[Paper](https://arxiv.org/abs/2405.12399)]
- **Cosmos-Predict2.5**: "World Simulation with Video Foundation Models", *NVIDIA, Oct 2025*. [[Paper](https://arxiv.org/abs/2511.00062)]

### Embodied World Models

> World models specifically tailored for robotic manipulation and physical reasoning.

- **Structured World Models**: "Structured World Models from Human Videos", *RSS 2023*. [[Paper](https://arxiv.org/abs/2308.10901)]
- **WHALE**: "Towards Generalizable World Models for Embodied Decision-making", *arXiv, Nov 2024*. [[Paper](https://arxiv.org/abs/2411.05619)]
- **UniSim**: "Learning Interactive Real-World Simulators", *ICLR 2024*. [[Paper](https://arxiv.org/abs/2310.06114)]
- **PointWorld**: "Scaling 3D World Models for In-The-Wild Manipulation", *arXiv, Jan 2026*. [[Paper](https://arxiv.org/abs/2601.03782)]
- **DreamDojo**: "Generalist Robot World Model from Large-Scale Human Videos", *arXiv, Feb 2026*. [[Paper](https://arxiv.org/abs/2602.06949)]

---

## Reasoning & Planning

### Chain-of-Thought & Deliberation

> Explicit "thinking" processes before acting, including value-guided search and spatial reasoning.

- **Hume**: "Introducing System-2 Thinking in Visual-Language-Action Model", *arXiv, May 2025*. [[Paper](https://arxiv.org/abs/2505.21432)]
- **Embodied-CoT**: "Robotic Control via Embodied Chain-of-Thought Reasoning", *arXiv, Jul 2024*. [[Paper](https://arxiv.org/abs/2407.08693)]
- **ReAct**: "Synergizing Reasoning and Acting in Language Models", *ICLR 2023*. [[Paper](https://arxiv.org/abs/2210.03629)]
- **ReKep**: "Spatio-Temporal Reasoning of Relational Keypoint Constraints", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2409.01652)]
- **TraceVLA**: "Visual Trace Prompting Enhances Spatial-Temporal Awareness", *arXiv, Dec 2024*. [[Paper](https://arxiv.org/abs/2412.10345)]
- **Cosmos-Reason1**: "From Physical Common Sense To Embodied Reasoning", *NVIDIA, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.15558)]
- **IPR-1**: "Interactive Physical Reasoner", *CVPR 2026*. [[Paper](https://arxiv.org/abs/2511.15407)]
- **MEM**: "Multi-Scale Embodied Memory for Long-Horizon Tasks", *Physical Intel, Mar 2026*. [[Paper](https://arxiv.org/abs/2603.03596)]
- **InstructVLA**: "Instruction Tuning: From Understanding to Manipulation", *arXiv, Jul 2025*. [[Paper](https://arxiv.org/abs/2507.17520)]

### Error Detection & Recovery

> Real-time failure detection and correction.

- **DoReMi**: "Detecting and Recovering from Plan-Execution Misalignment", *arXiv, Jul 2023*. [[Paper](https://arxiv.org/abs/2307.00329)]
- **Code-as-Monitor**: "Constraint-aware Visual Programming for Failure Detection", *CVPR 2025*. [[Paper](https://arxiv.org/abs/2412.04455)]
- **AHA**: "Detecting and Reasoning over Failures", *arXiv, Oct 2024*.

---

## Learning Paradigms

### Imitation Learning

> Behavioral cloning and learning from demonstrations (human or robot).

- **CLIPort**: "What and Where Pathways for Manipulation", *CoRL 2021*. [[Paper](https://arxiv.org/abs/2109.12098)]
- **MimicPlay**: "Long-Horizon Imitation Learning by Watching Human Play", *CoRL 2023*. [[Paper](https://arxiv.org/abs/2302.12422)]
- **RVT / RVT-2**: "Robotic View Transformer", *CoRL 2023 / RSS 2024*. [[Paper](https://arxiv.org/abs/2306.14896)] [[Paper](https://arxiv.org/abs/2406.08545)]
- **Perceiver-Actor**: "Multi-Task Transformer for Manipulation", *CoRL 2022*. [[Paper](https://arxiv.org/abs/2209.05451)]
- **Phantom**: "Training Robots Without Robots Using Only Human Videos", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.00779)]
- **ZeroMimic**: "Distilling Skills from Web Videos", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.23877)]
- **DataMIL**: "Selecting Data for Imitation Learning", *arXiv, May 2025*. [[Paper](https://arxiv.org/abs/2505.09603)]

### Reinforcement Learning & Reward Design

> Optimizing policies via trial-and-error, including automated reward generation from language models. *(Reward Design merged here)*

- **CO-RFT**: "Chunked Offline Reinforcement Learning Fine-Tuning", *arXiv, 2026*.
- **FLaRe**: "Achieving Masterful Policies with Large-Scale RL Fine-Tuning", *arXiv, Sep 2024*. [[Paper](https://arxiv.org/abs/2409.16578)]
- **RL4VLA**: "What Can RL Bring to VLA Generalization?", *NeurIPS 2025*.
- **VLA-RL**: "Towards Masterful Manipulation with Scalable RL", *arXiv, May 2025*. [[Paper](https://arxiv.org/abs/2505.18719)]
- **RoboMonkey**: "Scaling Test-Time Sampling and Verification", *CoRL 2025*. [[Paper](https://arxiv.org/abs/2506.17811)]
- **Embodied-R1**: "Reinforced Embodied Reasoning", *arXiv, Aug 2025*. [[Paper](https://arxiv.org/abs/2508.13998)]
- **Residual RL for VLAs**: "Self-Improvement via Residual RL", *ICLR 2026 Submission*.
- **Text2Reward**: "Automated Dense Reward Function Generation", *arXiv, Sep 2023*. [[Paper](https://arxiv.org/abs/2309.11489)] *(Reward Design)*
- **Language to Rewards**: "Robotic Skill Synthesis via Rewards", *CoRL 2023*. [[Paper](https://arxiv.org/abs/2306.08647)] *(Reward Design)*

---

## Data Curation & Synthesis

> *(New Section)* Generating, augmenting, and curating robotic datasets using foundation models to enable scaling.

- **GenSim / GenSim2**: "Procedural Task Generation for Robot Learning", *arXiv, 2023*. [[Paper](https://arxiv.org/abs/2310.01361)]
- **RoboGen**: "A Generative and Self-Guided Robotic Agent", *arXiv, Nov 2023*. [[Paper](https://arxiv.org/abs/2311.01455)]
- **AutoRT**: "Embodied Foundation Models for Large Scale Orchestration", *ICRA 2024*. [[Paper](https://arxiv.org/abs/2401.12963)]
- **RE3SIM**: "Generating High-Fidelity Simulation Data via 3D-Photorealistic Real-to-Sim", *arXiv, Feb 2025*. [[Paper](https://arxiv.org/abs/2502.08645)]

---

## Scaling & Generalization

### Scaling Laws

> Mathematical relationships governing model/data scale and performance.

- "Neural Scaling Laws for Embodied AI", *arXiv, May 2024*. [[Paper](https://arxiv.org/abs/2405.14005)]
- "Data Scaling Laws in Imitation Learning", *arXiv, Oct 2024*. [[Paper](https://arxiv.org/abs/2410.18647)]
- **EgoScale**: "Scaling Dexterous Manipulation with Egocentric Human Data", *arXiv, Feb 2026*. [[Paper](https://arxiv.org/abs/2602.16710)]

### Cross-Embodiment Transfer

> Single policies generalizing across diverse robot morphologies.

- **RT-X**: "Open X-Embodiment Dataset and RT-X Models", *ICRA 2024*. [[Paper](https://arxiv.org/abs/2310.08864)]
- **GENBOT-1K**: "Training on ~1000 Robot Bodies", *arXiv, 2025*.
- **Crossformer**: "One Policy for Manipulation, Navigation, Locomotion", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2408.11812)]
- **HPT**: "Heterogeneous Pre-trained Transformers", *NeurIPS 2024*. [[Paper](https://arxiv.org/abs/2409.20537)]
- **X-VLA**: "Soft-Prompted Transformer for Cross-Embodiment", *arXiv, Oct 2025*. [[Paper](https://arxiv.org/abs/2510.10274)]
- **HiMoE-VLA**: "Hierarchical Mixture-of-Experts for Embodiment Adaptation", *arXiv, Dec 2025*. [[Paper](https://arxiv.org/abs/2512.05693)]
- **Being-H0.5**: "Human-Centric VLA for Cross-Embodiment", *arXiv, Jan 2026*. [[Paper](https://arxiv.org/abs/2601.12993)]

### Open-Vocabulary Generalization

> Handling novel visual appearances, objects, and semantic concepts unseen during training.

- **MOO**: "Open-World Object Manipulation", *CoRL 2023*. [[Paper](https://arxiv.org/abs/2303.00905)]
- **VoxPoser**: "Composable 3D Value Maps from Language", *CoRL 2023*. [[Paper](https://arxiv.org/abs/2307.05973)]
- **RoboPoint**: "Spatial Affordance Prediction", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2406.10721)]
- **CLIP-Fields**: "Weakly Supervised Semantic Fields", *RSS 2023*. [[Paper](https://arxiv.org/abs/2210.05663)]
- **VLMaps**: "Visual Language Maps for Navigation", *ICRA 2023*. [[Paper](https://arxiv.org/abs/2210.05714)]

---

## Deployment

### Quantization & Compression

> Low-bit quantization and model pruning for edge robots.

- **BitVLA**: "1-bit Vision-Language-Action Models", *arXiv, 2025*.
- **DeeR-VLA**: "Dynamic Inference for Efficient Robot Execution", *arXiv, Nov 2024*. [[Paper](https://arxiv.org/abs/2411.02359)]
- **AutoQVLA**: "Channel-Aware Quantization for OpenVLA", *ICLR 2026 Submission*.
- **HyperVLA**: "Hypernetworks for Efficient Inference", *ICLR 2026 Submission*.
- **SpecPrune-VLA**: "Action-Aware Self-Speculative Pruning", *arXiv, Sep 2025*. [[Paper](https://arxiv.org/abs/2509.05614)]

### Real-Time Control

> Bridging high-latency AI inference with low-latency physical control loops.

- **Real-Time Chunking**: "Asynchronous Execution for Robot Control", *Physical Intel, 2025*. [[Paper](https://arxiv.org/abs/2506.07339)]
- **A2C2**: "Asynchronous Action Chunk Correction", *arXiv, 2025*.

---

## Safety & Alignment

> Guardrails, ethics, and robustness against adversarial inputs.

- **Robot Constitution**: "Data-driven Natural Language Rules", *Gemini Robotics, 2025*. [[Paper](https://arxiv.org/abs/2503.20020)]
- **RoboPAIR**: "Jailbreaking LLM-Controlled Robots", *ICRA 2025*. [[Paper](https://arxiv.org/abs/2410.13691)]
- **RoboGuard**: "Safety Guardrails for LLM-Enabled Robots", *arXiv, Apr 2025*.
- "Robots Enact Malignant Stereotypes", *FAccT 2022*. [[Paper](https://arxiv.org/abs/2207.11569)]
- "Highlighting Safety Concerns of Deploying VLMs in Robotics", *arXiv, Feb 2024*. [[Paper](https://arxiv.org/abs/2402.10340)]

---

## Lifelong Learning

> Continuous adaptation and skill accumulation without catastrophic forgetting.

- **Voyager**: "An Open-Ended Embodied Agent with LLMs", *arXiv, May 2023*. [[Paper](https://arxiv.org/abs/2305.16291)]
- **RoboCat**: "A Self-Improving Generalist Agent", *arXiv, Jun 2023*. [[Paper](https://arxiv.org/abs/2306.11706)]
- **JARVIS-1**: "Open-World Multi-task Agents with Memory-Augmented LLMs", *arXiv, Nov 2023*. [[Paper](https://arxiv.org/abs/2311.05997)]
- **LOTUS**: "Continual Imitation Learning via Unsupervised Skill Discovery", *arXiv, Dec 2024*.

---

## Applications

### Humanoid Robots

- **GR00T N1**: "An Open Foundation Model for Humanoid Robots", *NVIDIA, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.14734)]
- **HumanPlus**: "Humanoid Shadowing and Imitation from Humans", *arXiv, Jun 2024*. [[Paper](https://arxiv.org/abs/2406.10454)]
- **OmniH2O**: "Universal Human-to-Humanoid Teleoperation", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2406.08858)]
- **WholeBodyVLA**: "Unified Latent VLA for Loco-Manipulation", *ICLR 2026*. [[Paper](https://arxiv.org/abs/2512.11047)]

### Manipulation

- **Manipulate-Anything**: "Automating Real-World Robots using VLMs", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2406.18915)]
- **A3VLM**: "Actionable Articulation-Aware Vision Language Model", *CoRL 2024*. [[Paper](https://arxiv.org/abs/2406.07549)]
- **LaN-Grasp**: "Language-Driven Grasp Detection", *CVPR 2024*. [[Paper](https://arxiv.org/abs/2311.09876)]

### Navigation

- **LM-Nav**: "Robotic Navigation with Large Pre-Trained Models", *CoRL 2022*. [[Paper](https://arxiv.org/abs/2207.04429)]
- **NaVILA**: "Legged Robot VLA for Navigation", *arXiv, Dec 2024*. [[Paper](https://arxiv.org/abs/2412.04453)]
- **NaVid**: "Video-based VLM for Vision-and-Language Navigation", *RSS 2024*. [[Paper](https://arxiv.org/abs/2402.15852)]
- **CoW**: "CLIP on Wheels: Zero-Shot Object Navigation", *ICRA 2023*. [[Paper](https://arxiv.org/abs/2203.10421)]
- **WMNav**: "Integrating VLMs into World Models for Navigation", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.02247)]
- **InternNav**: "Dual-System Foundation Model for VLN", *arXiv, Dec 2025*. [[Paper](https://arxiv.org/abs/2512.08186)]
- **OmniVLA-Nav**: "Omni-Modal VLA for Robot Navigation", *arXiv, Sep 2025*. [[Paper](https://arxiv.org/abs/2509.19480)]

---

## Sim-to-Real Transfer

> Bridging the gap between simulation training and real-world deployment.

- **RE3SIM**: "High-Fidelity Real-to-Sim Data Generation", *arXiv, Feb 2025*. [[Paper](https://arxiv.org/abs/2502.08645)]
- **Real2Render2Real**: "Scaling Robot Data Without Dynamics Simulation", *arXiv, May 2025*. [[Paper](https://arxiv.org/abs/2505.09601)]
- **RSR Loop**: "Real-Sim-Real Loop with Differentiable Simulation", *arXiv, Mar 2025*. [[Paper](https://arxiv.org/abs/2503.10118)]
- "Sim-to-Real Reinforcement Learning for Vision-Based Dexterous Manipulation", *arXiv, Feb 2025*. [[Paper](https://arxiv.org/abs/2502.20396)]

---

## Surveys

- **Foundation Models in Robotics**: *IJRR 2025*. [[Paper](https://arxiv.org/abs/2312.07843)]
- **VLA Anatomy Survey**: "From Modules to Milestones", *arXiv, Dec 2025*. [[Paper](https://arxiv.org/abs/2512.11362)]
- **Pure VLA Survey**: "Comprehensive Taxonomy", *arXiv, Sep 2025*. [[Paper](https://arxiv.org/abs/2509.19012)]
- **World Models for Embodied AI**: *arXiv, Oct 2025*. [[Paper](https://arxiv.org/abs/2510.16732)]
- **Diffusion Policy Survey**: *TechRxiv 2025*. [[Paper](https://doi.org/10.36227/techrxiv.174378343.39356214/v1)]
- **Action Tokenization Survey**: "VLA Survey: An Action Tokenization Perspective", *arXiv, Jul 2025*. [[Paper](https://arxiv.org/abs/2507.01925)]
- **VLA Post-Training**: "Post-Training and Human Motor Learning", *arXiv, Jun 2025*. [[Paper](https://arxiv.org/abs/2506.20966)]
- **Embodied AI Safety**: *arXiv 2026*. [[Paper](https://arxiv.org/abs/2605.02900)]

---

## Resources

### Datasets & Benchmarks

| Dataset | Scale | Focus |
|---------|-------|-------|
| Open X-Embodiment | 1M+ trajectories | Cross-embodiment |
| DROID | 76K trajectories | In-the-wild manipulation |
| BridgeData V2 | Multi-task | Few-shot transfer |
| LIBERO | 130 tasks | Lifelong learning |
| SIMPLER | Sim-to-real | Policy evaluation |
| CALVIN | Long-horizon | Language-conditioned |
| RLBench | 100 tasks | Manipulation benchmark |
| RoboCasa | Large-scale | Household tasks |
| VLABench | Long-horizon | Reasoning benchmark |
| RoboMIND | Multi-embodiment | Intelligence benchmark |
| EWMBench | World model eval | Scene/motion/semantic |
| ManipBench | VLM evaluation | Low-level manipulation |

### Simulation Platforms

| Platform | Focus |
|----------|-------|
| ManiSkill3 | GPU-parallelized robotics |
| Genesis | Differentiable physics |
| Isaac Lab / Isaac Sim | NVIDIA robotics simulation |
| OmniGibson | High-fidelity home simulation |
| Habitat 2.0 | Navigation & rearrangement |
| BEHAVIOR-1K | 1,000 everyday activities |

---

## Companies & Projects

| Company | Focus |
|---------|-------|
| Physical Intelligence (π) | General-purpose robot foundation models |
| Google DeepMind | RT, Gemini Robotics, Genie |
| OpenAI | CLIP, GPT-4V, Sora |
| Meta AI (FAIR) | JEPA, DINOv2, SAM |
| World Labs | Spatial intelligence & world models |
| NVIDIA | GR00T, Isaac Sim, Cosmos |
| Hugging Face | LeRobot, SmolVLA |
| Covariant | Industrial robotics AI |
| Skild AI | General-purpose robot brain |
| Figure AI / 1X / Tesla | Humanoid robots |

---

## Related Works

- [Awesome Embodied AI](https://github.com/fendouai/awesome-embodied-ai) - Bilingual robotics and embodied AI resource guide covering hardware, software, models, datasets, and benchmarks.
- [Awesome World Models](https://github.com/knightnemo/Awesome-World-Models)
- [Awesome-VLA-Robotics](https://github.com/Jiaaqiliu/Awesome-VLA-Robotics)
- [Awesome-Robotics-Foundation-Models](https://github.com/robotics-survey/Awesome-Robotics-Foundation-Models)
- [Awesome-LLM-Robotics](https://github.com/GT-RIPL/Awesome-LLM-Robotics)

---

## Citation

```bibtex
@misc{awesome-physical-ai,
    title = {Awesome Physical AI},
    author = {Evan},
    journal = {GitHub repository},
    url = {https://github.com/EtachGu/Awesome-Physical-AI},
    year = {2026},
}
