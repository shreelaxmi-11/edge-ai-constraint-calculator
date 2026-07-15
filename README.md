# Edge AI Constraint Calculator

> Can this model run on this device? And what are the tradeoffs?

A command-line tool for PMs and engineers deciding whether an on-device AI feature is feasible — before writing a single line of product code.

```
╔══════════════════════════════════════════════════════════╗
║  Edge AI Constraint Calculator                           ║
╚══════════════════════════════════════════════════════════╝

  Model:   Llama 3 8B Instruct
  Device:  Samsung Galaxy S24 (12GB)
  Quant:   INT4

──────────────────────────────────────────────────────────

  MEMORY
    Model footprint:        4.9 GB
    With runtime overhead:  5.9 GB  (+20% for KV cache / activations)
    OS baseline:           ~2.0 GB
    Available RAM:         10.0 GB
    Headroom after model:   4.1 GB  (4198 MB)
    Status:                 ✅ Fits comfortably

  PERFORMANCE  (estimated from M3 Pro baseline, scaled by NPU TOPS)
    Generation speed:      ~34 tok/s
    Speed rating:           ✅ Fast — streams readably
    Time to first token:   ~258 ms
    TTFT rating:            ✅ Responsive

  POWER
    Est. battery / query:  ~2.0 mAh

──────────────────────────────────────────────────────────

  VERDICT
    ✅ VIABLE — ship on-device

  RECOMMENDATION
    Fits comfortably on Samsung Galaxy S24. No memory recovery needed.

  USE CASES
    Long-form generation, complex reasoning, document analysis

  RUNTIME
    MLX (Apple) / LiteRT (Android)
```

---

## Why this exists

Most on-device AI feasibility analysis happens informally — an engineer checks if a model fits, the PM guesses at latency. This tool makes those decisions explicit and reproducible.

The memory estimates are grounded in real benchmark data from an M3 Pro (MLX 0.32.0). The memory recovery thresholds come from Samsung's ML-based memory recovery system for Galaxy S24 (patent WO 2025/063733 A1), which defines exactly when OS-level memory recovery is needed to create NPU headroom for GenAI workloads.

---

## Install

No dependencies beyond Python 3.8+.

```bash
git clone https://github.com/shreelaxmi-11/edge-ai-constraint-calculator.git
cd edge-ai-constraint-calculator
python3 calculator.py --help
```

---

## Usage

### Single device analysis
```bash
python3 calculator.py --model llama3-8b --device galaxy-s24 --quant int4
python3 calculator.py --model phi3.5-mini --device iphone-16-pro --quant int4
python3 calculator.py --model whisper-small --device pixel-9 --quant fp16
```

### Compare across all devices
```bash
python3 calculator.py --compare --model llama3-8b --quant int4
```

Output:
```
  Device Compatibility Matrix — Llama 3 8B Instruct (INT4)

  Device                           RAM   Headroom      Speed  Status
────────────────────────────────────────────────────────────────────────
  MacBook Pro M3 Pro (18GB)        18GB     10.2GB   28 tok/s  ✅ Viable
  MacBook Pro M4 Pro (24GB)        24GB     16.2GB   59 tok/s  ✅ Viable
  iPhone 16 Pro (8GB)               8GB      0.3GB   39 tok/s  ⚠️  Tight
  iPhone 16 (8GB)                   8GB      0.3GB   37 tok/s  ⚠️  Tight
  Samsung Galaxy S25 Ultra (12GB)  12GB      4.1GB   51 tok/s  ✅ Viable
  Samsung Galaxy S24 (12GB)        12GB      4.1GB   34 tok/s  ✅ Viable
  Google Pixel 9 Pro (16GB)        16GB      8.1GB   45 tok/s  ✅ Viable
  Samsung Galaxy A55 (8GB)          8GB      0.3GB   14 tok/s  ⚠️  Tight
```

### List all models and devices
```bash
python3 calculator.py --list-models
python3 calculator.py --list-devices
```

---

## What it calculates

| Output | Method |
|--------|--------|
| Memory fit | Model size × 1.2 overhead vs available RAM |
| Generation speed | M3 Pro measured baseline × device NPU TOPS ratio |
| TTFT estimate | Baseline TTFT / device speed multiplier |
| Battery per query | Model size × empirical drain coefficient |
| FCA recommendation | Headroom < 500MB on Android → memory recovery needed |

**Performance estimates are approximations.** They scale from real measured MLX benchmarks on M3 Pro (see [on-device-ai-benchmarks](https://github.com/shreelaxmi-11/on-device-ai-benchmarks)). Different chip architectures, memory bandwidth, and software stacks mean real-device numbers will vary. Use these for go/no-go decisions and device tier planning — not for marketing copy.

---

## Supported models

| Key | Model | INT4 size |
|-----|-------|-----------|
| `llama3.2-3b` | Llama 3.2 3B Instruct | 1.7 GB |
| `phi3.5-mini` | Phi-3.5 Mini Instruct | 2.0 GB |
| `mistral-7b` | Mistral 7B Instruct v0.3 | 3.8 GB |
| `llama3-8b` | Llama 3 8B Instruct | 4.9 GB |
| `gemma2-2b` | Gemma 2 2B | 1.5 GB |
| `gemma2-9b` | Gemma 2 9B | 5.0 GB |
| `whisper-small` | Whisper Small (STT) | 0.5 GB |
| `whisper-large-v3` | Whisper Large v3 (STT) | 1.6 GB |

---

## Supported devices

Apple Silicon, iPhone, Samsung Galaxy, Google Pixel — run `--list-devices` for the full list.

---

## Background

Built by [Shreelaxmi Ganesh](https://github.com/shreelaxmi-11).

At Samsung Research, I drove product strategy for File Cache Reclamation (FCA) — an ML-based memory recovery engine that creates NPU headroom for GenAI workloads on Galaxy S24 (patent WO 2025/063733 A1). The FCA thresholds in this calculator (50–115MB per reclaim event, 500MB headroom trigger) come directly from that system.

The performance baselines come from real MLX benchmarks on my M3 Pro: [on-device-ai-benchmarks](https://github.com/shreelaxmi-11/on-device-ai-benchmarks).

---

## Related

- [on-device-ai-benchmarks](https://github.com/shreelaxmi-11/on-device-ai-benchmarks) — raw benchmark data this calculator is built on
- [on-device-ai-prd-templates](https://github.com/shreelaxmi-11/on-device-ai-prd-templates) — PRD templates for on-device AI features
