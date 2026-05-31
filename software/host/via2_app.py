#!/usr/bin/env python3
"""Application-level ViA2 classification API.

This wraps the lower-level pieces behind one call:

    image -> PatchEmbed -> FPGA/backend orchestration -> final classifier
"""

from __future__ import annotations

import argparse
import json
import sys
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
    progress_every: int = 1
    topk: int = 5
    labels: Path | None = None
    vector_root: Path | None = None
    checkpoint: Path | None = None
    trace: Path | None = None
    output_final: Path | None = None
    mock_mmap: bool = False
    boundary_mode: str = "torch"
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
        return via2_local_backend.LocalLinuxBackend(mock_mmap=request.mock_mmap)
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
) -> tuple[Path, Path, Path]:
    vector_root = (request.vector_root or profile.vector_root).resolve()
    checkpoint = (request.checkpoint or profile.checkpoint).resolve()
    trace = (request.trace or profile.trace).resolve()
    return vector_root, checkpoint, trace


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
_cached_vector_root = None

def _get_backend(request: ClassifyRequest, vector_root: Path) -> Any:
    global _cached_backend, _cached_vector_root
    if _cached_backend is None or _cached_vector_root != vector_root:
        _cached_backend = _make_backend(request)
        if hasattr(_cached_backend, 'preload_all_blocks'):
            _cached_backend.preload_all_blocks(vector_root)
        _cached_vector_root = vector_root
    return _cached_backend


def classify_image(
    request: ClassifyRequest,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    profile = get_profile(request.profile_name)
    vector_root, checkpoint, trace = _profile_paths(profile, request)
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
    backend = _get_backend(request, vector_root)
    preload_thread = None

    import via2_preprocess
    image_tensor = via2_preprocess.image_to_tensor(
        image,
        img_size=profile.image_size,
        mean_values=profile.mean,
        std_values=profile.std,
    )
    initial_activation = via2_preprocess.patch_embed_activation(
        image_tensor=image_tensor,
        state=state,
        trace_path=trace,
    )
    timings["preprocess_s"] = time.monotonic() - start

    # Wait for preload to finish (usually already done by now)
    if preload_thread is not None:
        t_preload_start = time.monotonic()
        preload_thread.join()
        t_preload_wait = time.monotonic() - t_preload_start
        timings["preload_s"] = t_preload_wait  # time we had to wait after preprocess
    for warning in warnings:
        print(f"[via2_app] warning: {warning}")

    boundary = via2_orchestrator.BoundaryRunner(
        mode=request.boundary_mode,
        vector_root=vector_root,
        trace_path=trace,
        state=state,
        apply_fixups=False,
        verify_expected=False,
    )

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
        progress_callback=progress_callback,
    )
    timings["orchestrate_s"] = time.monotonic() - start

    if hasattr(backend, 'print_timing_summary'):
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
        f"preprocess={timings['preprocess_s']:.2f}s "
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
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--vector-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output-final", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--mock-mmap", action="store_true", help="Use mock memory mapping for local testing")
    parser.add_argument("--boundary-mode", choices=("torch", "expected"), default="torch",
                        help="'torch' computes boundaries with numpy/C. 'expected' reads golden vectors from disk.")
    parser.add_argument("--verify", action="store_true",
                        help="Verify each FPGA window output against golden vectors.")
    parser.add_argument("--no-accel", action="store_true",
                        help="Disable C accelerator, use numpy fallback for boundaries and PatchEmbed.")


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
        checkpoint=args.checkpoint,
        trace=args.trace,
        output_final=args.output_final,
        mock_mmap=args.mock_mmap,
        boundary_mode=args.boundary_mode,
        verify=args.verify,
        no_accel=args.no_accel,
    )
    result = classify_image(request)
    print_app_result(result)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[via2_app] wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
