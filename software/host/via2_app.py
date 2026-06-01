#!/usr/bin/env python3
"""Application-level ViA2 classification API.

This wraps the lower-level pieces behind one call:

    image -> PatchEmbed -> FPGA/backend orchestration -> final classifier
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import via2_classify
import via2_orchestrator
import via2_preprocess
from via2_profiles import ModelProfile, get_profile, profile_names


HOST_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ClassifyRequest:
    image: Path
    profile_name: str = "cifar10"
    backend: str = "command"
    board_command: str | None = None
    port: str | None = None
    response_timeout: float = 600.0
    write_timeout: float = 300.0
    chunk_size: int = 1024
    board_session_dir: Path | None = None
    keep_board_payloads: bool = False
    board_timeout: float = 3600.0
    progress_every: int = 0
    topk: int = 5
    labels: Path | None = None
    vector_root: Path | None = None
    reference_root: Path | None = None
    checkpoint: Path | None = None
    trace: Path | None = None
    output_final: Path | None = None
    mock_mmap: bool = False
    boundary_mode: str = "torch"
    boundary_precision: str | None = None
    patch_precision: str | None = None
    quiet: bool = False
    verify: bool = False
    no_accel: bool = False


def _quote(path: Path) -> str:
    return f'"{path}"'


def _default_board_command(
    port: str,
    response_timeout: float,
    write_timeout: float,
    chunk_size: int,
) -> str:
    runner = HOST_DIR / "zedboard_runner.py"
    return (
        f"{_quote(Path(sys.executable))} -B {_quote(runner)} "
        f"--port {port} "
        f"--response-timeout {response_timeout:g} "
        f"--write-timeout {write_timeout:g} "
        f"--chunk-size {chunk_size}"
    )


def _mock_board_command() -> str:
    runner = HOST_DIR / "mock_board_runner.py"
    return f"{_quote(Path(sys.executable))} -B {_quote(runner)}"


def _make_backend(request: ClassifyRequest):
    backend_name = request.backend.lower()
    if backend_name == "golden":
        return via2_orchestrator.GoldenVectorBackend(validate_inputs=False)

    if backend_name == "mock":
        command = _mock_board_command()
    elif backend_name == "command":
        if request.board_command:
            command = request.board_command
        elif request.port:
            command = _default_board_command(
                request.port,
                request.response_timeout,
                request.write_timeout,
                request.chunk_size,
            )
        else:
            raise ValueError("--backend command requires --port or --board-command")
    elif backend_name == "local":
        import via2_local_backend
        return via2_local_backend.LocalLinuxBackend(
            mock_mmap=request.mock_mmap,
            quiet=request.quiet,
        )
    else:
        raise ValueError(f"unsupported backend: {request.backend}")

    return via2_orchestrator.CommandBackend(
        command=command,
        session_dir=request.board_session_dir,
        keep_payloads=request.keep_board_payloads,
        timeout_s=request.board_timeout,
    )


def _profile_paths(
    profile: ModelProfile,
    request: ClassifyRequest,
) -> tuple[Path, Path, Path, Path | None]:
    vector_root = (request.vector_root or profile.vector_root).resolve()
    reference_root = (
        request.reference_root.resolve()
        if request.reference_root is not None
        else via2_orchestrator.default_reference_root(vector_root)
    )
    checkpoint = (request.checkpoint or profile.checkpoint).resolve()
    trace = (request.trace or profile.trace).resolve()
    return vector_root, checkpoint, trace, reference_root


_cached_state = None
_cached_checkpoint = None

def _get_state(checkpoint: Path) -> dict[str, Any]:
    global _cached_state, _cached_checkpoint
    if _cached_state is None or _cached_checkpoint != checkpoint:
        import via2_boundary
        print(f"[via2_app] Loading weights from {checkpoint}...")
        _cached_state = via2_boundary.load_state_dict(checkpoint)
        _cached_checkpoint = checkpoint
    return _cached_state


_cached_backend = None
_cached_backend_key = None
_cached_backend_preloaded_key = None

def _make_backend_key(request: ClassifyRequest, vector_root: Path) -> tuple[Any, ...]:
    return (
        str(vector_root),
        request.backend.lower(),
        request.board_command,
        request.port,
        request.response_timeout,
        request.write_timeout,
        request.chunk_size,
        str(request.board_session_dir) if request.board_session_dir is not None else None,
        request.keep_board_payloads,
        request.board_timeout,
        request.mock_mmap,
        request.quiet,
    )


def _mark_backend_preloaded(backend_key: tuple[Any, ...]) -> None:
    global _cached_backend_preloaded_key
    _cached_backend_preloaded_key = backend_key


def _get_backend(
    request: ClassifyRequest,
    vector_root: Path,
    *,
    preload: bool = True,
) -> Any:
    global _cached_backend, _cached_backend_key, _cached_backend_preloaded_key
    backend_key = _make_backend_key(request, vector_root)
    if _cached_backend is None or _cached_backend_key != backend_key:
        _cached_backend = _make_backend(request)
        _cached_backend_key = backend_key
        _cached_backend_preloaded_key = None
    if (
        preload
        and hasattr(_cached_backend, 'preload_all_blocks')
        and _cached_backend_preloaded_key != backend_key
    ):
        _cached_backend.preload_all_blocks(vector_root)
        _mark_backend_preloaded(backend_key)
    return _cached_backend


def classify_image(
    request: ClassifyRequest,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    profile = get_profile(request.profile_name)
    vector_root, checkpoint, trace, reference_root = _profile_paths(profile, request)
    image = request.image.resolve()
    warnings: list[str] = []
    timings: dict[str, float] = {}

    if request.backend.lower() in {"golden", "mock"}:
        warnings.append(
            f"backend '{request.backend}' is protocol/golden emulation; "
            "classification is not image-faithful unless the backend computes real windows."
        )

    start_total = time.monotonic()

    start = time.monotonic()
    if request.no_accel:
        try:
            import via2_accel_wrapper
            via2_accel_wrapper._available = False
            print("[via2_app] C accelerator disabled (--no-accel)")
        except ImportError:
            pass

    state = _get_state(checkpoint)
    backend_key = _make_backend_key(request, vector_root)
    backend = _get_backend(request, vector_root, preload=False)
    if hasattr(backend, 'quiet'):
        backend.quiet = request.quiet
    preload_thread = None
    preload_errors: list[BaseException] = []
    global _cached_backend_preloaded_key
    if (
        hasattr(backend, 'preload_all_blocks')
        and _cached_backend_preloaded_key != backend_key
    ):
        def _preload() -> None:
            try:
                backend.preload_all_blocks(vector_root)
            except BaseException as exc:
                preload_errors.append(exc)
            else:
                _mark_backend_preloaded(backend_key)

        preload_thread = threading.Thread(target=_preload, daemon=True)
        preload_thread.start()
    timings["setup_s"] = time.monotonic() - start

    import via2_preprocess
    start = time.monotonic()
    image_tensor = via2_preprocess.image_to_tensor(
        image,
        img_size=profile.image_size,
        mean_values=profile.mean,
        std_values=profile.std,
    )
    timings["image_s"] = time.monotonic() - start

    start = time.monotonic()
    initial_activation = via2_preprocess.patch_embed_activation(
        image_tensor=image_tensor,
        state=state,
        trace_path=trace,
        patch_precision=(
            "exact"
            if request.verify and request.patch_precision is None
            else request.patch_precision
        ),
    )
    timings["patch_embed_s"] = time.monotonic() - start
    timings["preprocess_s"] = timings["image_s"] + timings["patch_embed_s"]

    # Wait for preload to finish (usually already done by now)
    if preload_thread is not None:
        t_preload_start = time.monotonic()
        preload_thread.join()
        t_preload_wait = time.monotonic() - t_preload_start
        timings["preload_s"] = t_preload_wait  # time we had to wait after preprocess
        if preload_errors:
            raise preload_errors[0]
    if not request.quiet:
        for warning in warnings:
            print(f"[via2_app] warning: {warning}")

    boundary = via2_orchestrator.BoundaryRunner(
        mode=request.boundary_mode,
        vector_root=vector_root,
        trace_path=trace,
        state=state,
        reference_root=reference_root,
        apply_fixups=False,
        verify_expected=False,
        boundary_precision=(
            "exact"
            if request.verify and request.boundary_precision is None
            else request.boundary_precision
        ),
    )

    if hasattr(backend, 'reset_timing'):
        backend.reset_timing()

    start = time.monotonic()
    final = via2_orchestrator.run_model(
        vector_root=vector_root,
        backend=backend,
        boundary=boundary,
        stop_stage=None,
        stop_block=None,
        stop_window=None,
        strict_vectors=request.verify,
        verify_expected=request.verify,
        progress_every=request.progress_every,
        initial_activation=initial_activation,
        reference_root=reference_root,
        progress_callback=progress_callback,
        verbose=not request.quiet,
    )
    timings["orchestrate_s"] = time.monotonic() - start

    if not request.quiet and hasattr(backend, 'print_timing_summary'):
        backend.print_timing_summary()

    if request.output_final is not None:
        request.output_final.parent.mkdir(parents=True, exist_ok=True)
        request.output_final.write_bytes(final)
        print(f"[via2_app] wrote final activation: {request.output_final}")

    labels = (
        via2_classify.load_labels(request.labels)
        if request.labels is not None
        else list(profile.labels)
    )
    start = time.monotonic()
    classification = via2_classify.classify_activation(
        activation=final,
        manifest=via2_classify.final_block_manifest(vector_root),
        state=state,
        labels=labels,
        topk=request.topk,
    )
    timings["classify_s"] = time.monotonic() - start
    timings["total_s"] = time.monotonic() - start_total

    return {
        "status": "ok",
        "profile": {
            "name": profile.name,
            "display_name": profile.display_name,
            "num_classes": profile.num_classes,
            "image_size": profile.image_size,
            "stage0_shape": list(profile.stage0_shape),
            "final_shape": list(profile.final_shape),
        },
        "backend": backend.name,
        "image": str(image),
        "final_activation_bytes": len(final),
        "classification": classification,
        "timings": timings,
        "warnings": warnings,
    }


def print_app_result(result: dict[str, Any]) -> None:
    classification = result["classification"]
    via2_classify.print_result(classification)
    timings = result["timings"]
    print(
        "[via2_app] timings "
        f"setup={timings['setup_s']:.2f}s "
        f"image={timings['image_s']:.2f}s "
        f"patch={timings['patch_embed_s']:.2f}s "
        + (f"preload={timings['preload_s']:.2f}s " if 'preload_s' in timings else "")
        + f"orchestrate={timings['orchestrate_s']:.2f}s "
        f"classify={timings['classify_s']:.2f}s "
        f"total={timings['total_s']:.2f}s"
    )
    print(
        "[via2_app] *** DONE *** "
        f"profile={result['profile']['name']} backend={result['backend']} "
        f"final_bytes={result['final_activation_bytes']}"
    )


def _repeat_summary(results: list[dict[str, Any]]) -> dict[str, float | int]:
    warm_results = results[1:] if len(results) > 1 else results
    warm_timings = [result["timings"] for result in warm_results]

    def avg(field: str) -> float:
        return sum(float(t[field]) for t in warm_timings) / len(warm_timings)

    totals = [float(t["total_s"]) for t in warm_timings]
    return {
        "runs": len(results),
        "warm_runs": len(warm_results),
        "avg_setup_s": avg("setup_s"),
        "avg_image_s": avg("image_s"),
        "avg_patch_embed_s": avg("patch_embed_s"),
        "avg_preprocess_s": avg("preprocess_s"),
        "avg_orchestrate_s": avg("orchestrate_s"),
        "avg_classify_s": avg("classify_s"),
        "avg_total_s": avg("total_s"),
        "best_total_s": min(totals),
        "worst_total_s": max(totals),
    }


def _add_classify_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--profile", choices=profile_names(), default="cifar10")
    parser.add_argument(
        "--backend",
        choices=("command", "mock", "golden", "local"),
        default="command",
        help="Use command/port for real FPGA runs. mock/golden are protocol checks only. local runs directly on the Zedboard.",
    )
    parser.add_argument("--port", help="UART port for the default Zedboard runner.")
    parser.add_argument(
        "--board-command",
        help="Custom command backend runner prefix; overrides --port.",
    )
    parser.add_argument("--response-timeout", type=float, default=600.0)
    parser.add_argument("--write-timeout", type=float, default=300.0)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--board-session-dir", type=Path)
    parser.add_argument("--keep-board-payloads", action="store_true")
    parser.add_argument("--board-timeout", type=float, default=3600.0)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--vector-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output-final", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help=(
            "Run classify multiple times in one process. The first run warms "
            "weights, mmap, and preloaded block caches; the summary averages "
            "runs 2..N when N > 1."
        ),
    )
    parser.add_argument("--mock-mmap", action="store_true", help="Use mock memory mapping for local testing")
    parser.add_argument("--boundary-mode", choices=("torch", "expected"), default="torch",
                        help="'torch' computes boundaries with numpy/C. 'expected' reads golden vectors from disk.")
    parser.add_argument(
        "--boundary-precision",
        choices=("exact", "fast"),
        help=(
            "Use exact double-precision boundary math or faster float32 "
            "boundary math. Can also be set with VIA2_BOUNDARY_PRECISION."
        ),
    )
    parser.add_argument(
        "--patch-precision",
        choices=("exact", "fast"),
        help=(
            "Use exact double-precision PatchEmbed quantization or faster "
            "float32 PatchEmbed. Can also be set with VIA2_PATCH_PRECISION."
        ),
    )
    parser.add_argument("--verify", action="store_true",
                        help="Verify each FPGA window output against golden vectors.")
    parser.add_argument("--no-accel", action="store_true",
                        help="Disable C accelerator, use numpy fallback for boundaries and PatchEmbed.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-stage/backend timing logs during classify.")


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_parser = subparsers.add_parser("classify")
    _add_classify_args(classify_parser)

    profiles_parser = subparsers.add_parser("profiles")
    profiles_parser.set_defaults(command="profiles")

    args = parser.parse_args()

    if args.command == "profiles":
        for name in profile_names():
            profile = get_profile(name)
            print(
                f"{profile.name}: {profile.display_name} "
                f"classes={profile.num_classes} image={profile.image_size}"
            )
        return 0

    if args.command != "classify":
        parser.error(f"unsupported command: {args.command}")
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")

    request = ClassifyRequest(
        image=args.image,
        profile_name=args.profile,
        backend=args.backend,
        board_command=args.board_command,
        port=args.port,
        response_timeout=args.response_timeout,
        write_timeout=args.write_timeout,
        chunk_size=args.chunk_size,
        board_session_dir=args.board_session_dir,
        keep_board_payloads=args.keep_board_payloads,
        board_timeout=args.board_timeout,
        progress_every=args.progress_every,
        topk=args.topk,
        labels=args.labels,
        vector_root=args.vector_root,
        reference_root=args.reference_root,
        checkpoint=args.checkpoint,
        trace=args.trace,
        output_final=args.output_final,
        mock_mmap=args.mock_mmap,
        boundary_mode=args.boundary_mode,
        boundary_precision=args.boundary_precision,
        patch_precision=args.patch_precision,
        quiet=args.quiet,
        verify=args.verify,
        no_accel=args.no_accel,
    )

    results: list[dict[str, Any]] = []
    for run_idx in range(args.repeat):
        if args.repeat > 1:
            print(f"[via2_app] repeat {run_idx + 1}/{args.repeat}")
        result = classify_image(request)
        print_app_result(result)
        results.append(result)

    result = results[0] if args.repeat == 1 else {
        "status": "ok",
        "repeat": args.repeat,
        "runs": results,
        "summary": _repeat_summary(results),
    }
    if args.repeat > 1:
        summary = result["summary"]
        print(
            "[via2_app] repeat summary "
            f"warm_runs={summary['warm_runs']} "
            f"avg_total={summary['avg_total_s']:.3f}s "
            f"best_total={summary['best_total_s']:.3f}s "
            f"avg_orchestrate={summary['avg_orchestrate_s']:.3f}s"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[via2_app] wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
