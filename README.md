# Presentations

A collection of presentations on various ML subjects/papers.
Mostly for internal lab meetings.

## 2026
- [PhD Viva](<26-11-05 PhD Viva>)
    - A short presentation for my PhD viva, covering topics from my thesis.
    - _PhD viva presentation_
- [ML for Weather Forecasting](<26-07-07 ML for Weather Forecasting>)
    - A presentation on recent advances in ML for weather forecasting (specifically, [SEEDS](https://arxiv.org/pdf/2306.14066), [GenCast](https://www.nature.com/articles/s41586-024-08252-9), and [FGN](https://arxiv.org/pdf/2506.10772)).
    - _Lab meeting presentation_
- [PhD Internships](<26-07-02 PhD Internships>)
    - A presentation on my PhD internship experience.
    - _Compass Away Day 2026 talk_
- [Efficient Benchmarking (mini)](<26-06-15 Efficient Benchmarking (mini)>)
    - An 8 min presentation on my paper [Efficient Benchmarking Is Just Feature Selection and Multiple Regression](https://arxiv.org/pdf/2605.25773).
    - _Short talk at the [Informed AI Summer School 2026](https://informed-ai.net/event/summer-school-2026/)_
- [Efficient Benchmarking](<26-06-03 Efficient Benchmarking>)
    - A ~45 min presentation on my paper [Efficient Benchmarking Is Just Feature Selection and Multiple Regression](https://arxiv.org/pdf/2605.25773).
    - _Cohere reading group_
- [Measuring All The Noises of LLM Evals](<26-01-14 Measuring All The Noises of LLM Evals>)
    - A presentation on the paper [Measuring All The Noises of LLM Evals](https://arxiv.org/pdf/2512.21326)
    - _Cohere reading group_

## 2025
- [Limitations of Discrete Diffusion Models](<25-12-09 Limitations of Discrete Diffusion Models>)
    - A presentation on the benchmark [ParallelBench](https://arxiv.org/pdf/2510.04767) and the blog [Understanding the Limitations of Diffusion LLMs through a Probabilistic Perspective](https://www.notion.so/Understanding-the-Limitations-of-Diffusion-LLMs-through-a-Probabilistic-Perspective-2ae0ba07baa88053b838d5bf0b0aad41).
    - _Lab meeting presentation_
- [Alan & Bayesian Evals](<25-11-10 Alan & Bayesian Evals>)
    - An overview of the first two projects of my PhD: Alan (massively parallel probabilistic programming) & Bayesian Evals (uncertainty quantification for LLM evals).
    - _Interview presentation for Cohere Internship_
- [UQ for LLM Evals](<25-10-21 UQ for LLM Evals>)
    - A presentation on the paper [Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/pdf/2503.01747). Slightly altered version of the 5-min talk in [Don't Use The CLT](<25-05-26 Dont Use The CLT>). 
    - _Lightning talk at the 2025 [Compass Conference](https://www.bristol.ac.uk/cdt/compass/compass-annual-conference/)_
- [Sampling from MDMs](<25-09-30 Sampling from MDMs>)
    - Recap on Masked Diffusion Models (MDMs; see previous presentation on [Large Language Diffusion Models](<25-02-25 Large Language Diffusion Models>)) and review of a few recently proposed sampling methods (e.g. [Top Probability-Margin](https://arxiv.org/pdf/2502.06768) and [Entropy Bounded Sampling](https://arxiv.org/pdf/2505.24857)).
    - _Lab meeting presentation_
- [Q-SFT](<25-08-12 Q-SFT>)
    - A presentation on the paper [Q-SFT: Q-Learning for Language Models via Supervised Fine-Tuning](https://arxiv.org/pdf/2411.05193) which introduces Q-SFT, an offline RL method for finetuning language models utilising their pretrained logits.
    - _Lab meeting presentation_
- [Don't Use The CLT](<25-05-26 Dont Use The CLT>)
    - A presentation on my ICML 2025 Spotlight paper [Position: Don't use the CLT in LLM evals with fewer than a few hundred datapoints](https://arxiv.org/pdf/2503.01747), which shows better methods for constructing error bars on LLM evals and analyses the CLT's failures when its assumptions aren't met.
    - _External and internal lab meeting presentation_
    - Also includes a 5-minute version for the ICML website.
- [Large Language Diffusion Models](<25-02-25 Large Language Diffusion Models>)
    - A presentation on the paper [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) which introduces a scalable (8B parameter) LLM based on Discrete Diffusion Models (DDMs).
    - _Lab meeting presentation_

## 2024
- [Bayesian Evals](<24-12-17 Bayesian Evals>)
    - Explores recent developments in the standardisation and uncertainty quantification of evals (see e.g. [Anthropic's error bar paper](https://arxiv.org/pdf/2411.00640), Desi Ivanova's [blog](https://substack.com/home/post/p-152149873) [posts](https://substack.com/home/post/p-150508215)). Used as an introduction to current work on Bayesian evals.
    - _Lab meeting presentation_
- [Finetuning LLMs](<24-10-22 Finetuning LLMs>)
    - A short talk entitled _"How YOU -- yes, YOU! -- can train an LLM"_ which covers the basics of finetuning large language models, specifically using LoRA, and why a Bayesian approach might be useful. Largely based on my Compass Student Blog post: [Bayesian LLM Finetuning](https://compass.blogs.bristol.ac.uk/2024/08/28/student-perspectives-bayesian-llm-finetuning/).
    - _Lightning talk at the 2024 [Compass Conference](https://www.bristol.ac.uk/cdt/compass/compass-annual-conference/)_
- [Why Linearised Laplace is Better](<24-10-08 Why Linearised Laplace is Better>)
    - Covers the paper [Reparameterization invariance in approximate Bayesian inference](https://arxiv.org/abs/2406.03334) which explains why the massive number of reparameterisations available in Bayesian Neural Networks leads to the Linearised Laplace approximation underfitting less than the Laplace approximation. The paper also introduces 'Laplace Diffusion' as a reparameterisation-invariant approximation for non-linearised BNNs.
    - _Lab meeting presentation_
- [Transformer Neural Processes](<24-07-30 Transformer Neural Processes>)
    - Covers the paper [Transformer Neural Processes: Uncertainty-Aware Meta Learning Via Sequence Modeling](https://arxiv.org/abs/2207.04179).
    - _Lab meeting presentation_
- [MP-VI](<24-07-05 MP-VI>)
    - An introduction to massively parallel inference (see: [alan](https://github.com/alan-ppl/alan) and [Tensor Monte Carlo](https://arxiv.org/abs/1806.08593)) and variational inference more generally.
    - _Compass Seminar presentation_
- [KANs (Kolmogorov-Arnold Networks)](<24-05-28 KANs (Kolmogorov-Arnold Networks)>)
    - Presents [Kolmogorov-Arnold Networks (KANs)](https://arxiv.org/abs/2404.19756), a novel neural network architecture to rival MLPs.
    - _Lab meeting presentation_
- [Sequential Bayes for Continual Learning](<24-02-20 Sequential Bayes for Continual Learning>)
    - Discusses the use of sequential Bayesian inference in continual learning scenarios, specifically via the [ProtoCL](https://arxiv.org/abs/2301.01828) algorithm.
    - _Lab meeting presentation_

## 2023
- [SBI](<23-11-07 SBI>)
    - An overview of neural simulation-based inference methods. Largely based on the paper [The frontier of simulation-based inference](https://arxiv.org/pdf/1911.01429).
    - _Lab meeting presentation_
- [ML vs RWS](<23-08-09 ML vs RWS>)
    - Compares [QEM](https://arxiv.org/pdf/2503.08264) (AMP-IS) and [(massively parallel) Reweighted Wake-Sleep (RWS)](https://arxiv.org/pdf/2305.11022) for Bayesian inference.
    - _Internal presentation_
- [VOD (Variational Open-Domain Q&A)](<23-08-08 VOD (Variational Open-Domain Q&A)>)
    - Presents the paper [Variational Open-Domain Question Answering](https://arxiv.org/pdf/2210.06345) which uses Rényi divergence variational inference for RAG in open-domain question answering.
    - _Lab meeting presentation_
- [AMP-IS Exploration](<23-08-02 AMP-IS Exploration>)
    - Discusses the AMP-IS algorithm (later renamed [QEM](https://arxiv.org/pdf/2503.08264)) for efficient massively-parallel Bayesian inference with [alan](https://github.com/alan-ppl/alan).
    - _Internal presentation_
- [Adaptive MCMC (mini)](<23-06-15 Adaptive MCMC (mini)>)
    - Introduction to Adaptive Markov Chain Monte Carlo methods for efficient sampling.
    - _Internal presentation_
- [Audio Diffusion](<23-05-02 Audio Diffusion>)
    - Diffusion-based neural vocoders for high-quality audio generation, with a focus on [WaveGrad](https://arxiv.org/abs/2009.00713) and [DiffWave](https://arxiv.org/abs/2009.09761).
    - _Lab meeting presentation_
- [Self-Tuning Spectral Clustering](<23-02-24 Self-Tuning Spectral Clustering>)
    - Discusses the paper [Self-Tuning Spectral Clustering](https://proceedings.neurips.cc/paper_files/paper/2004/file/40173ea48d9567f1f393b20c855bb40b-Paper.pdf) which introduces a novel spectral clustering algorithm that automatically tunes the number of clusters and kernel bandwidth.
    - _Presentation for [Compass CDT](https://www.bristol.ac.uk/cdt/compass/) first-year Statistical Methods 2 module_

## 2022
- [HMMs (Bootcamp)](<22-12-07 HMMs (Bootcamp)>)
    - An introductory presentation on Hidden Markov Models and the forward-backward and Baum-Welch algorithms.
    - _Presentation for [Compass CDT](https://www.bristol.ac.uk/cdt/compass/) first-year Bootcamp module_
