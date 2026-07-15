"""
Edge AI Constraint Calculator
==============================
Answers the PM question: can this model run on this device, and what are the tradeoffs?

Usage:
    python3 calculator.py --model llama3-8b --device galaxy-s24 --quant int4
    python3 calculator.py --list-models
    python3 calculator.py --list-devices
    python3 calculator.py --compare --model llama3-8b --quant int4

Built on real M3 Pro benchmark data (MLX 0.32.0) and Samsung FCA patent numbers
(WO 2025/063733 A1) for memory recovery estimates.
"""

import argparse
import sys

# ── Device Database ────────────────────────────────────────────────────────────
# RAM = total device RAM in GB
# os_baseline = estimated OS + background process memory floor
# npu_tops = NPU TOPS rating
# tier = product tier (used for recommendation framing)
# baseline_multiplier = speed multiplier relative to M3 Pro (18 TOPS ANE)

DEVICES = {
    # Apple
    "m3-pro-18gb": {
        "name": "MacBook Pro M3 Pro (18GB)",
        "ram_gb": 18, "os_baseline_gb": 2.5, "npu_tops": 18,
        "baseline_multiplier": 1.0,  # our measured baseline
        "tier": "pro", "platform": "apple",
    },
    "m4-pro": {
        "name": "MacBook Pro M4 Pro (24GB)",
        "ram_gb": 24, "os_baseline_gb": 2.5, "npu_tops": 38,
        "baseline_multiplier": 2.1,
        "tier": "pro", "platform": "apple",
    },
    "iphone-16-pro": {
        "name": "iPhone 16 Pro (8GB)",
        "ram_gb": 8, "os_baseline_gb": 1.8, "npu_tops": 38,
        "baseline_multiplier": 1.4,
        "tier": "flagship", "platform": "apple",
    },
    "iphone-16": {
        "name": "iPhone 16 (8GB)",
        "ram_gb": 8, "os_baseline_gb": 1.8, "npu_tops": 35,
        "baseline_multiplier": 1.3,
        "tier": "flagship", "platform": "apple",
    },
    "iphone-15-pro": {
        "name": "iPhone 15 Pro (8GB)",
        "ram_gb": 8, "os_baseline_gb": 1.8, "npu_tops": 35,
        "baseline_multiplier": 1.2,
        "tier": "flagship", "platform": "apple",
    },
    "iphone-15": {
        "name": "iPhone 15 (6GB)",
        "ram_gb": 6, "os_baseline_gb": 1.5, "npu_tops": 17,
        "baseline_multiplier": 0.6,
        "tier": "mid", "platform": "apple",
    },
    # Samsung
    "galaxy-s25-ultra": {
        "name": "Samsung Galaxy S25 Ultra (12GB)",
        "ram_gb": 12, "os_baseline_gb": 2.0, "npu_tops": 50,
        "baseline_multiplier": 1.8,
        "tier": "flagship", "platform": "android",
    },
    "galaxy-s25": {
        "name": "Samsung Galaxy S25 (12GB)",
        "ram_gb": 12, "os_baseline_gb": 2.0, "npu_tops": 45,
        "baseline_multiplier": 1.6,
        "tier": "flagship", "platform": "android",
    },
    "galaxy-s24": {
        "name": "Samsung Galaxy S24 (12GB)",
        "ram_gb": 12, "os_baseline_gb": 2.0, "npu_tops": 35,
        "baseline_multiplier": 1.2,
        "tier": "flagship", "platform": "android",
    },
    "galaxy-s24-fe": {
        "name": "Samsung Galaxy S24 FE (8GB)",
        "ram_gb": 8, "os_baseline_gb": 1.8, "npu_tops": 24,
        "baseline_multiplier": 0.8,
        "tier": "mid", "platform": "android",
    },
    "galaxy-a55": {
        "name": "Samsung Galaxy A55 (8GB)",
        "ram_gb": 8, "os_baseline_gb": 1.8, "npu_tops": 14,
        "baseline_multiplier": 0.5,
        "tier": "budget", "platform": "android",
    },
    # Google
    "pixel-9-pro": {
        "name": "Google Pixel 9 Pro (16GB)",
        "ram_gb": 16, "os_baseline_gb": 2.2, "npu_tops": 45,
        "baseline_multiplier": 1.6,
        "tier": "flagship", "platform": "android",
    },
    "pixel-9": {
        "name": "Google Pixel 9 (12GB)",
        "ram_gb": 12, "os_baseline_gb": 2.0, "npu_tops": 45,
        "baseline_multiplier": 1.5,
        "tier": "flagship", "platform": "android",
    },
    "pixel-8a": {
        "name": "Google Pixel 8a (8GB)",
        "ram_gb": 8, "os_baseline_gb": 1.8, "npu_tops": 35,
        "baseline_multiplier": 1.1,
        "tier": "mid", "platform": "android",
    },
}

# ── Model Database ─────────────────────────────────────────────────────────────
# memory_int4/int8/fp16 = model footprint in GB at that quantization
# m3pro_tps_int4 = measured generation speed on M3 Pro at INT4 (our benchmarks)
# params_b = parameter count in billions
# runtime = recommended inference runtime

MODELS = {
    "llama3.2-3b": {
        "name": "Llama 3.2 3B Instruct",
        "params_b": 3,
        "memory_int4": 1.7, "memory_int8": 3.2, "memory_fp16": 6.0,
        "m3pro_tps_int4": 61.4, "m3pro_tps_int8": 38.0, "m3pro_tps_fp16": 20.0,
        "ttft_base_ms": 180,
        "runtime": "MLX (Apple) / LiteRT (Android)",
        "use_cases": "Chat, summarization, extraction, RAG retrieval",
    },
    "phi3.5-mini": {
        "name": "Phi-3.5 Mini Instruct (3.8B)",
        "params_b": 3.8,
        "memory_int4": 2.0, "memory_int8": 3.8, "memory_fp16": 7.2,
        "m3pro_tps_int4": 51.1, "m3pro_tps_int8": 32.0, "m3pro_tps_fp16": 17.0,
        "ttft_base_ms": 195,
        "runtime": "MLX (Apple) / LiteRT (Android)",
        "use_cases": "Code completion, reasoning, instruction following",
    },
    "mistral-7b": {
        "name": "Mistral 7B Instruct v0.3",
        "params_b": 7,
        "memory_int4": 3.8, "memory_int8": 7.2, "memory_fp16": 14.0,
        "m3pro_tps_int4": 29.0, "m3pro_tps_int8": 18.0, "m3pro_tps_fp16": 9.0,
        "ttft_base_ms": 295,
        "runtime": "MLX (Apple) / LiteRT (Android)",
        "use_cases": "Long-form generation, complex reasoning, document analysis",
    },
    "llama3-8b": {
        "name": "Llama 3 8B Instruct",
        "params_b": 8,
        "memory_int4": 4.9, "memory_int8": 8.2, "memory_fp16": 16.0,
        "m3pro_tps_int4": 28.2, "m3pro_tps_int8": 17.0, "m3pro_tps_fp16": 8.5,
        "ttft_base_ms": 310,
        "runtime": "MLX (Apple) / LiteRT (Android)",
        "use_cases": "General purpose, strong reasoning, instruction following",
    },
    "gemma2-2b": {
        "name": "Gemma 2 2B",
        "params_b": 2,
        "memory_int4": 1.5, "memory_int8": 2.5, "memory_fp16": 4.5,
        "m3pro_tps_int4": 70.0, "m3pro_tps_int8": 44.0, "m3pro_tps_fp16": 23.0,
        "ttft_base_ms": 160,
        "runtime": "LiteRT (Android) / MLX (Apple)",
        "use_cases": "On-device chat, classification, lightweight generation",
    },
    "gemma2-9b": {
        "name": "Gemma 2 9B",
        "params_b": 9,
        "memory_int4": 5.0, "memory_int8": 9.0, "memory_fp16": 18.0,
        "m3pro_tps_int4": 25.0, "m3pro_tps_int8": 15.0, "m3pro_tps_fp16": 7.5,
        "ttft_base_ms": 340,
        "runtime": "MLX (Apple) / LiteRT (Android)",
        "use_cases": "High quality generation, strong reasoning",
    },
    "whisper-small": {
        "name": "Whisper Small (Speech-to-Text)",
        "params_b": 0.24,
        "memory_int4": 0.5, "memory_int8": 0.9, "memory_fp16": 0.9,
        "m3pro_tps_int4": None, "m3pro_tps_int8": None, "m3pro_tps_fp16": None,
        "ttft_base_ms": 80,
        "runtime": "MLX Whisper (Apple) / LiteRT (Android)",
        "use_cases": "Real-time transcription, voice input, dictation",
    },
    "whisper-large-v3": {
        "name": "Whisper Large v3 (Speech-to-Text)",
        "params_b": 1.55,
        "memory_int4": 1.6, "memory_int8": 3.1, "memory_fp16": 6.2,
        "m3pro_tps_int4": None, "m3pro_tps_int8": None, "m3pro_tps_fp16": None,
        "ttft_base_ms": 200,
        "runtime": "MLX Whisper (Apple) / LiteRT (Android)",
        "use_cases": "High accuracy transcription, multilingual speech",
    },
}

QUANT_KEYS = {"int4": "memory_int4", "int8": "memory_int8", "fp16": "memory_fp16"}
TPS_KEYS = {"int4": "m3pro_tps_int4", "int8": "m3pro_tps_int8", "fp16": "m3pro_tps_fp16"}

# Runtime overhead on top of model weights
RUNTIME_OVERHEAD_MULTIPLIER = 1.20  # 20% for KV cache, activations, runtime buffers

# Battery drain: mAh per GB of model processed (rough estimate)
BATTERY_MAH_PER_GB_PER_QUERY = 0.4

# FCA thresholds from Samsung patent WO 2025/063733 A1
FCA_MIN_RECLAIM_MB = 1
FCA_TARGET_RECLAIM_MB = (50, 115)  # per event
FCA_HEADROOM_TRIGGER_MB = 500  # below this, recommend FCA


# ── Core Calculator ────────────────────────────────────────────────────────────

def calculate(model_key: str, device_key: str, quant: str) -> dict:
    model = MODELS[model_key]
    device = DEVICES[device_key]

    quant_mem_key = QUANT_KEYS[quant]
    tps_key = TPS_KEYS[quant]

    model_gb = model[quant_mem_key]
    model_with_overhead_gb = model_gb * RUNTIME_OVERHEAD_MULTIPLIER
    os_gb = device["os_baseline_gb"]
    available_gb = device["ram_gb"] - os_gb
    headroom_gb = available_gb - model_with_overhead_gb
    headroom_mb = headroom_gb * 1024

    # Memory verdict
    if headroom_gb >= 2.0:
        memory_status = "✅ Fits comfortably"
        memory_color = "green"
    elif headroom_gb >= 0.5:
        memory_status = "⚠️  Fits — tight headroom"
        memory_color = "yellow"
    elif headroom_gb >= 0:
        memory_status = "🔴 Fits — critically tight"
        memory_color = "red"
    else:
        memory_status = "❌ Does not fit"
        memory_color = "red"

    fits = headroom_gb >= 0

    # Speed estimate
    base_tps = model[tps_key]
    if base_tps is not None:
        estimated_tps = base_tps * device["baseline_multiplier"]
        ttft_ms = model["ttft_base_ms"] / device["baseline_multiplier"]

        if estimated_tps >= 30:
            speed_status = "✅ Fast — streams readably"
        elif estimated_tps >= 15:
            speed_status = "⚠️  Moderate — acceptable for short responses"
        else:
            speed_status = "🔴 Slow — consider smaller model or higher quantization"

        if ttft_ms < 300:
            ttft_status = "✅ Responsive"
        elif ttft_ms < 700:
            ttft_status = "⚠️  Perceptible delay — add loading indicator"
        else:
            ttft_status = "🔴 Slow — needs spinner + message"
    else:
        estimated_tps = None
        ttft_ms = model["ttft_base_ms"] / device["baseline_multiplier"]
        speed_status = "N/A (audio model — see real-time factor)"
        ttft_status = "✅ Responsive" if ttft_ms < 300 else "⚠️  Perceptible"

    # Battery
    battery_mah = model_gb * BATTERY_MAH_PER_GB_PER_QUERY

    # FCA recommendation (Android only, tight headroom)
    fca_needed = False
    fca_note = None
    if device["platform"] == "android" and fits and headroom_mb < FCA_HEADROOM_TRIGGER_MB:
        fca_needed = True
        fca_note = (
            f"Memory headroom ({headroom_mb:.0f}MB) is below 500MB threshold. "
            f"OS-level memory recovery (FCA-style, {FCA_TARGET_RECLAIM_MB[0]}–{FCA_TARGET_RECLAIM_MB[1]}MB per event) "
            f"recommended before inference to avoid NPU allocation failures."
        )

    # Overall verdict
    if not fits:
        verdict = "❌ NOT VIABLE — model exceeds available memory"
        recommendation = f"Switch to a smaller model or higher quantization. Try: Llama 3.2 3B (INT4) at 1.7GB."
    elif headroom_gb < 0.5:
        verdict = "🔴 HIGH RISK — ship only with memory recovery guardrails"
        recommendation = "Implement FCA-style memory reclamation before inference. Add OOM fallback to cloud."
    elif estimated_tps is not None and estimated_tps < 15:
        verdict = "⚠️  MARGINAL — fits in memory but generation speed is poor"
        recommendation = "Consider INT4 quantization or a smaller model for better UX."
    elif fits and (estimated_tps is None or estimated_tps >= 30):
        verdict = "✅ VIABLE — ship on-device"
        recommendation = f"Fits comfortably on {device['name']}. No memory recovery needed."
    else:
        verdict = "⚠️  VIABLE WITH CAVEATS — test on minimum spec device"
        recommendation = "Acceptable on flagship. Validate on Tier 2 devices before full rollout."

    return {
        "model": model,
        "device": device,
        "quant": quant,
        "model_gb": model_gb,
        "model_with_overhead_gb": model_with_overhead_gb,
        "os_gb": os_gb,
        "available_gb": available_gb,
        "headroom_gb": headroom_gb,
        "headroom_mb": headroom_mb,
        "fits": fits,
        "memory_status": memory_status,
        "estimated_tps": estimated_tps,
        "ttft_ms": ttft_ms,
        "speed_status": speed_status,
        "ttft_status": ttft_status,
        "battery_mah": battery_mah,
        "fca_needed": fca_needed,
        "fca_note": fca_note,
        "verdict": verdict,
        "recommendation": recommendation,
    }


def print_result(r: dict):
    SEP = "─" * 58
    model = r["model"]
    device = r["device"]

    print(f"\n╔{'═' * 58}╗")
    print(f"║  Edge AI Constraint Calculator{' ' * 27}║")
    print(f"╚{'═' * 58}╝")
    print(f"\n  Model:   {model['name']}")
    print(f"  Device:  {device['name']}")
    print(f"  Quant:   {r['quant'].upper()}")
    print(f"\n{SEP}")

    print(f"\n  MEMORY")
    print(f"    Model footprint:        {r['model_gb']:.1f} GB")
    print(f"    With runtime overhead:  {r['model_with_overhead_gb']:.1f} GB  (+20% for KV cache / activations)")
    print(f"    OS baseline:           ~{r['os_gb']:.1f} GB")
    print(f"    Available RAM:          {r['available_gb']:.1f} GB")
    print(f"    Headroom after model:   {r['headroom_gb']:.1f} GB  ({r['headroom_mb']:.0f} MB)")
    print(f"    Status:                 {r['memory_status']}")

    print(f"\n{SEP}")
    print(f"\n  PERFORMANCE  (estimated from M3 Pro baseline, scaled by NPU TOPS)")

    if r["estimated_tps"] is not None:
        print(f"    Generation speed:      ~{r['estimated_tps']:.0f} tok/s")
        print(f"    Speed rating:           {r['speed_status']}")
    else:
        print(f"    Generation speed:       N/A (audio/speech model)")

    print(f"    Time to first token:   ~{r['ttft_ms']:.0f} ms")
    print(f"    TTFT rating:            {r['ttft_status']}")

    print(f"\n{SEP}")
    print(f"\n  POWER")
    print(f"    Est. battery / query:  ~{r['battery_mah']:.1f} mAh")
    print(f"    (Based on model size; actual varies by generation length)")

    if r["fca_needed"]:
        print(f"\n{SEP}")
        print(f"\n  ⚠️  MEMORY RECOVERY RECOMMENDED (Android)")
        print(f"    {r['fca_note']}")
        print(f"    Ref: Samsung patent WO 2025/063733 A1 — ML-based on-device memory recovery")

    print(f"\n{SEP}")
    print(f"\n  VERDICT")
    print(f"    {r['verdict']}")
    print(f"\n  RECOMMENDATION")
    print(f"    {r['recommendation']}")
    print(f"\n  USE CASES")
    print(f"    {model['use_cases']}")
    print(f"\n  RUNTIME")
    print(f"    {model['runtime']}")
    print(f"\n{SEP}\n")


def print_compare(model_key: str, quant: str):
    """Compare a model across all major device tiers."""
    model = MODELS[model_key]
    quant_mem_key = QUANT_KEYS[quant]
    tps_key = TPS_KEYS[quant]
    model_gb = model[quant_mem_key]

    SEP = "─" * 72
    print(f"\n╔{'═' * 72}╗")
    print(f"║  Device Compatibility Matrix — {model['name']} ({quant.upper()}){' ' * (72 - 34 - len(model['name']) - len(quant))}║")
    print(f"╚{'═' * 72}╝\n")
    print(f"  {'Device':<32} {'RAM':>5} {'Headroom':>10} {'Speed':>10}  {'Status'}")
    print(SEP)

    for device_key, device in DEVICES.items():
        available = device["ram_gb"] - device["os_baseline_gb"]
        headroom = available - (model_gb * RUNTIME_OVERHEAD_MULTIPLIER)
        base_tps = model[tps_key]
        tps = f"{base_tps * device['baseline_multiplier']:.0f} tok/s" if base_tps else "N/A"

        if headroom >= 2.0:
            status = "✅ Viable"
        elif headroom >= 0.5:
            status = "⚠️  Tight"
        elif headroom >= 0:
            status = "🔴 Critical"
        else:
            status = "❌ No fit"

        print(f"  {device['name']:<32} {device['ram_gb']:>4}GB {headroom:>8.1f}GB {tps:>10}  {status}")

    print(SEP)
    print(f"\n  Model footprint: {model_gb:.1f}GB + 20% overhead = {model_gb * RUNTIME_OVERHEAD_MULTIPLIER:.1f}GB required\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Edge AI Constraint Calculator — on-device AI feasibility analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 calculator.py --model llama3-8b --device galaxy-s24 --quant int4
  python3 calculator.py --model phi3.5-mini --device iphone-16-pro --quant int4
  python3 calculator.py --compare --model llama3-8b --quant int4
  python3 calculator.py --list-models
  python3 calculator.py --list-devices
        """
    )
    parser.add_argument("--model", type=str, help="Model key (use --list-models to see options)")
    parser.add_argument("--device", type=str, help="Device key (use --list-devices to see options)")
    parser.add_argument("--quant", type=str, default="int4", choices=["int4", "int8", "fp16"],
                        help="Quantization level (default: int4)")
    parser.add_argument("--compare", action="store_true",
                        help="Compare model across all devices instead of single device analysis")
    parser.add_argument("--list-models", action="store_true", help="List all available models")
    parser.add_argument("--list-devices", action="store_true", help="List all available devices")

    args = parser.parse_args()

    if args.list_models:
        print("\n  Available models:\n")
        for key, m in MODELS.items():
            print(f"  {key:<20} {m['name']}")
        print()
        return

    if args.list_devices:
        print("\n  Available devices:\n")
        for key, d in DEVICES.items():
            print(f"  {key:<22} {d['name']}")
        print()
        return

    if not args.model:
        parser.print_help()
        return

    if args.model not in MODELS:
        print(f"\n  ❌ Unknown model '{args.model}'. Run --list-models to see options.\n")
        sys.exit(1)

    if args.compare:
        print_compare(args.model, args.quant)
        return

    if not args.device:
        print(f"\n  ❌ --device is required (or use --compare for all devices). Run --list-devices.\n")
        sys.exit(1)

    if args.device not in DEVICES:
        print(f"\n  ❌ Unknown device '{args.device}'. Run --list-devices to see options.\n")
        sys.exit(1)

    result = calculate(args.model, args.device, args.quant)
    print_result(result)


if __name__ == "__main__":
    main()
