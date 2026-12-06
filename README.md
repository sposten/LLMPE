# LLMPE — The "Pro Enough" Guide to Building LLMs

A friendly, practical, zero-gatekeeping guide to how large language models work and how to build one yourself, for students and young engineers.

## Files in This Repository

- **[`pro-enough-building-llms-guide.md`](pro-enough-building-llms-guide.md)** — Full Markdown source (with Mermaid diagrams, tables, code and exercises).
- **[`pro-enough-building-llms-guide.html`](pro-enough-building-llms-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-building-llms-guide.pdf`](pro-enough-building-llms-guide.pdf)** — Ready-to-share PDF version.

## What's Inside

1. **Part 1: The Foundations** — What an LLM is and why build one, a 90-second history (n-grams, word2vec, RNN/LSTM, "Attention Is All You Need," GPT/BERT, scaling, ChatGPT, open weights, reasoning models), setup with uv and PyTorch (CUDA/MPS/CPU), and the minimum math: vectors and matmul, softmax and cross-entropy, gradients and backprop.
2. **Part 2: The Core Mental Models** — PyTorch tensors and autograd, a first training loop with AdamW and warmup/cosine schedules, tokenization (characters vs. words vs. BPE, a toy BPE, training a real tokenizer), embeddings, self-attention, multi-head attention and causal masking, MLPs/residuals/RMSNorm, positions (learned and RoPE), and the decoder-only transformer with next-token prediction.
3. **Part 3: Hands-On** — Build a ~12M-parameter GPT from scratch (tokenizer, model, training loop, sampling) on public-domain Shakespeare, read the results, LoRA fine-tune SmolLM2-360M-Instruct with TRL/PEFT, then merge, convert to GGUF, quantize to Q4_K_M and run it in llama.cpp and Ollama.
4. **Part 4: How the Big Ones Are Made** — Data sourcing, licensing and consent; cleaning, dedup, filtering, mixtures and contamination; scaling laws (Kaplan, Chinchilla); hardware and memory math; mixed precision, gradient accumulation and checkpointing; distributed training (DDP, FSDP/ZeRO, tensor and pipeline parallel); stability and monitoring; evaluation.
5. **Part 5: After Pretraining** — SFT and instruction tuning, RLHF, DPO, RL with verifiable rewards and reasoning models, constitutional/AI feedback, LoRA and QLoRA in depth, inference (KV cache, quantization, llama.cpp/vLLM/Ollama), MoE/long context/multimodal, safety and responsible release, and a troubleshooting playbook.
6. **Appendix A:** The "Pro Enough" LLM Cheat Sheet, grouped by job.
7. **Appendix B:** A–Z Glossary.
8. **Appendix C:** Where to Learn More (books, docs, courses, communities and labs).

## Read It Online

The latest edition of this guide, and the rest of the series, is free at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-building-llms-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py ~/Claude/LLMPE/pro-enough-building-llms-guide.md
```

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
