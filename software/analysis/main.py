"""
main.py
-------
Central orchestration entry-point for the Swin Transformer Tiny PTQ pipeline.

Pipeline stages (executed sequentially)
----------------------------------------
1.  Setup           — device / seed configuration (via config.py)
2.  Data Loading    — CIFAR-10 train + val DataLoaders
3.  Model Init      — Swin-Tiny with ImageNet weights, CIFAR-10 head
4.  Fine-Tuning     — Warm-up + cosine LR schedule
5.  Profiling       — Forward-hook activation statistics collection
6.  PTQ Simulation  — SQNR / MSE evaluation of 6 quantization techniques
7.  Recommendations — Heuristic bit-width selection
8.  Report          — Markdown report generation

Run
---
    python main.py
"""

import warnings

import torch

warnings.filterwarnings("ignore")

# ── Local modules ──────────────────────────────────────────────────────────
from config import (
    DEVICE,
    RANDOM_SEED,
    CALIB_BATCHES,
    BATCH_VAL,
    REPORT_PATH,
)
from data_loader   import build_loaders
from model         import build_model
from engine        import run_finetuning
from profiler      import SwinProfiler
from quant_ops     import run_ptq_simulation
from recommender   import build_recommendations
from reporter      import write_report


def main() -> None:
    """Execute the full Swin-PTQ analysis pipeline."""

    torch.manual_seed(RANDOM_SEED)
    print(f"Using device: {DEVICE}")
    print("=" * 60)

    # ── Stage 1: Data Loading ──────────────────────────────────────────
    print("\n[Stage 1] Loading CIFAR-10 data...")
    train_loader, val_loader = build_loaders()

    # ── Stage 2: Model Initialisation ─────────────────────────────────
    print("\n[Stage 2] Initialising Swin Transformer Tiny...")
    model = build_model()

    # ── Stage 3: Fine-Tuning ───────────────────────────────────────────
    print("\n[Stage 3] Fine-tuning on CIFAR-10...")
    best_val_acc, history = run_finetuning(model, train_loader, val_loader)

    # ── Stage 4: Profiling ─────────────────────────────────────────────
    print("\n[Stage 4] Registering forward hooks and running calibration...")
    profiler = SwinProfiler(model)
    profiler.register_hooks()
    profiler.run_calibration(val_loader)

    # ── Stage 5: Aggregate statistics ─────────────────────────────────
    print("\n[Stage 5] Aggregating activation and weight statistics...")
    agg = profiler.aggregate()

    # Quick sample print
    for k in list(agg.keys())[:4]:
        s = agg[k]
        print(
            f"{k}:\n"
            f"  act  min={s['act_min']:.4f}  max={s['act_max']:.4f}  "
            f"std={s['act_std']:.4f}  dyn_range={s['dyn_range']:.4f}"
        )
        if s["w_min"] is not None:
            print(
                f"  wgt  min={s['w_min']:.4f}  max={s['w_max']:.4f}  "
                f"std={s['w_std']:.4f}"
            )
        print()

    # ── Stage 6: PTQ Simulation ────────────────────────────────────────
    print("\n[Stage 6] Running PTQ simulation (6 techniques × 3 bit-widths)...")
    ptq_results = run_ptq_simulation(profiler.module_registry, agg)

    # ── Stage 7: Bit-width Recommendations ────────────────────────────
    print("\n[Stage 7] Computing bit-width recommendations...")
    recommendations = build_recommendations(
        profiler.module_registry, ptq_results, agg
    )

    # ── Stage 8: Hook cleanup ──────────────────────────────────────────
    print("\n[Stage 8] Removing forward hooks...")
    profiler.remove_hooks()

    # ── Stage 9: Report Generation ─────────────────────────────────────
    print("\n[Stage 9] Writing Markdown report...")
    write_report(
        model=model,
        agg=agg,
        ptq_results=ptq_results,
        recommendations=recommendations,
        module_registry=profiler.module_registry,
        best_val_acc=best_val_acc,
        calib_batches=CALIB_BATCHES,
        batch_val=BATCH_VAL,
        report_path=REPORT_PATH,
    )

    # ── Summary ────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("Pipeline complete.")
    print(f"  Best val accuracy   : {best_val_acc:.4f}")
    print(f"  Sub-modules profiled: {len(agg)}")
    print(f"  Report saved to     : {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
