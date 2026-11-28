# 🦉 Nio Owl (`vMicroLM Atlas`) — Grounded World Knowledge, Analysis & Storytelling

[![License: BSL 1.1](https://img.shields.io/badge/License-BSL%201.1-blue.svg)](LICENSE)
[![Engine: nio-xs](https://img.shields.io/badge/Engine-nio--xs-orange.svg)](https://github.com/nio-labs/nio-xs)
[![Models: v0.8.0](https://img.shields.io/badge/Models-v0.8.0-emerald.svg)](https://github.com/nio-labs/nio-xs-models/releases/tag/v0.8.0)

> **Tiny Brain, Pluggable Library.**  
> **Nio Owl** brings grounded encyclopedia lookup, deterministic CSV/financial analysis, and multi-chapter storytelling to CPU-only laptops using **`~180–650 MB` RAM** inside [`nio-xs`](https://github.com/nio-labs/nio-xs).

---

## 🧬 The `vMicroLM Atlas` Architecture

| Tier | Command | Base Model | Disk Size | Est. RAM | Best For |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`Owl Pro`** *(Planned)* | `nioxs owl --pro` | `Qwen2.5-1.5B-Instruct` (`IQ3_XXS` CUDA `imatrix`) + 4 Folios | `~750–800 MB` + Folios | `~1.1–1.3 GB` | Deep reading comprehension (`TriviaQA` escalation), rich multi-chapter novels, complex financial analysis |
| **`Owl`** | `nioxs owl` | `Qwen2.5-0.5B-Instruct` (`IQ3_XXS` CUDA `imatrix`) + 4 Folios | `318.2 MB` + Folios | `~580–680 MB` | Multi-chapter stories/novels, grounded QA, financial CSV analysis |
| **`Owl XS`** | `nioxs owl-xs` | `SmolLM2-135M-Instruct` (`Q4_K_M`) + 4 Folios | `101 MB` + Folios | `~180–300 MB` | Ultra-light kids stories, passage QA, financial summaries |

### Modular Voice Folios (`v0.8.0` — `6` Folios × `0.5B` & `135M`)
- **`folio-kids`:** Warm, playful children's storytelling (`TinyStories`, `4,000` rows — `0.5B`: `2.638` PPL).
- **`folio-encyclopedia`:** Passage-grounded QA + Fact Guard (`SQuAD v2`, `4,000` rows) + `atlas-core` (`286,081` SimpleWiki articles) + auto Web Scout fallback.
- **`folio-finance`:** Financial & CSV commentary paired with Owl's **Deterministic Rust Math/CSV Guard** (`financial-qa-10K`, `4,000` rows — `73.20%` numeric recall).
- **`folio-analyst`:** Structured executive/research briefs & trade-offs (`alpaca-cleaned`, `4,000` rows — `0.5B`: **`2.855` PPL**, `135M`: **`3.780` PPL**).
- **`folio-novel`:** Vivid long-form & multi-chapter fiction paired with **Story Bible + persistent `llama-server` streaming** (`writingprompts`, `4,000` rows — `0.5B`: `18.050` PPL, `13.8%` rep).
- **`folio-romance`:** Emotionally grounded dialogue & relationship arcs (`writingprompts` disjoint split, `4,000` rows — `0.5B`: **`17.683` PPL**, `135M`: **`19.454` PPL**).

---

## 📊 Verified Benchmarks (`Owl 0.5B IQ3_XXS` & `Owl XS 135M`)

| Benchmark / Dataset | `Owl XS (135M)` | `Owl (0.5B IQ3_XXS)` | Notes |
| :--- | :---: | :---: | :--- |
| **TriviaQA (`200` val, Zero-Shot)** | — | **`18.00%`** (`36/200`) | Static weights alone |
| **TriviaQA (`158` val, Atlas-Grounded)** | — | **`37.97%`** (`60/158`) | **`2.1×` jump** with `folio-encyclopedia` + passage |
| **10-K Financial QA (`virattt/financial-qa-10K`)** | `86.7%` num recall (`4.127` PPL) | **`73.20%`** (`71/97` num recall, `2.986` PPL) | Paired with Rust Math/CSV Guard |
| **SQuAD v2 (`200` val, Answerable QA)** | **`82.4%`** (`14/17`) | `70.6%` (`12/17`) | `atlas-core` Fact Guard handles abstention |
| **TinyStories (`200` val, `folio-kids`)** | `3.649` PPL | **`2.638` PPL** | `-75.9%` PPL vs base `0.5B` |
| **WritingPrompts (`200` val, `folio-novel`)** | `20.525` PPL (`83.4%` rep) | **`18.050` PPL (`13.8%` rep)** | `0.5B` eliminates `135M` greedy collapse |

---

## ⚡ Quick Start

```bash
# Install nioxs
curl -fsSL https://raw.githubusercontent.com/nio-labs/nio-xs/main/install.sh | bash

# Pull Owl (0.5B IQ3_XXS) or Owl XS (135M)
nioxs pull owl
nioxs pull owl-xs

# Multi-chapter kids story (Story Bible + live streaming)
nioxs owl --chapters 5 "Write a 5-chapter bedtime story about a young owl and a tiny fox in Whispering Woods."

# Novel / romance scene
nioxs owl --novel "Write a tender scene between two old friends meeting at a rainy train station."

# Financial CSV analysis (Deterministic Rust Math Guard)
nioxs owl --finance "Summarize this quarterly data: Quarter,Revenue,COGS,OpEx | Q1,100M,40M,35M | Q2,120M,45M,38M | Q3,115M,50M,40M"
```

---

## 📜 License
- **Nio Owl (`nio-owl`) & Model Weights (`nio-xs-models`):** Licensed under [**Business Source License 1.1 (`BSL 1.1`)**](LICENSE).
- **Engine (`nio-xs`):** Licensed under the **MIT License**.
