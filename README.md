# llm-serving-lab

This repository is designed for serving LLMs on a hardware-agnostic and cloud-provider-agnostic architecture. The serving interface, benchmark method, and deployment manifests stay portable as the underlying GPU, cluster, or cloud provider changes. Every number comes from a run committed under `bench/results/`.

**Selected Engine (`c <= 4`, RTX 3060 12GB):** `vLLM` (4-bit AWQ) — best all-around performance up to 4 concurrent requests (`451 tok/s` batch, #1 `shared_prefix` at `374 tok/s`), zero host friction, and native LoRA/RL rollout readiness (see `bench/results/report.html`).
