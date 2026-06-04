#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import pickle
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lut_2d_softmax import ApproximateSoftmax

try:
    import torchvision
    from torchvision import transforms
    from torchvision.models import Swin_T_Weights, swin_t
except ImportError:
    torchvision = None
    transforms = None
    Swin_T_Weights = None
    swin_t = None


DEFAULT_TRACE_PATH = REPO_ROOT / "software" / "modeling" / "quant_trace.pkl"
DEFAULT_DATA_ROOT = REPO_ROOT / "quantization" / "data"
DEFAULT_VECTOR_DIM = 49
DEFAULT_IMG_SIZE = 224


@dataclass
class ComparisonCase:
    name: str
    logits_fp: torch.Tensor
    logits_q: torch.Tensor | None = None
    qint_trace_entry: dict | None = None


class BitType:
    def __init__(self, bits: int, signed: bool, name: str | None = None):
        self.bits = bits
        self.signed = signed
        self.name = name or (("int" if signed else "uint") + str(bits))

    @property
    def lower_bound(self) -> int:
        return -(2 ** (self.bits - 1)) if self.signed else 0

    @property
    def upper_bound(self) -> int:
        return 2 ** (self.bits - 1) - 1 if self.signed else 2 ** self.bits - 1


BT_INT8 = BitType(8, True, "int8")


class MinMaxObserver:
    def __init__(self, mode: str = "per_tensor"):
        self.mode = mode
        self.min_val = None
        self.max_val = None
        self.eps = torch.finfo(torch.float32).eps

    def update(self, value: torch.Tensor) -> None:
        value = value.detach().float()
        if self.mode == "per_channel_weight":
            flat = value.reshape(value.shape[0], -1)
            cur_min = flat.min(dim=1).values
            cur_max = flat.max(dim=1).values
        else:
            cur_min = value.min().unsqueeze(0)
            cur_max = value.max().unsqueeze(0)

        self.min_val = cur_min if self.min_val is None else torch.min(self.min_val, cur_min)
        self.max_val = cur_max if self.max_val is None else torch.max(self.max_val, cur_max)

    def compute_scale_zp(self, bit_type: BitType) -> tuple[torch.Tensor, torch.Tensor]:
        qmin, qmax = bit_type.lower_bound, bit_type.upper_bound
        if self.mode == "per_channel_weight":
            abs_max = torch.max(-self.min_val, self.max_val)
            scale = (abs_max / float(qmax)).clamp(self.eps)
            zero_pt = torch.zeros_like(scale).long()
        else:
            scale = ((self.max_val - self.min_val) / float(qmax - qmin)).clamp(self.eps)
            zero_pt = (qmin - torch.round(self.min_val / scale)).clamp(qmin, qmax).long()
        return scale, zero_pt


class QIntSoftmax(nn.Module):
    _N_EXP = 23

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim
        self._obs = MinMaxObserver("per_tensor")
        self.s_x: torch.Tensor | None = None
        self.z_x: torch.Tensor | None = None
        self.q_ln2: int | None = None
        self.floor_factor = 30
        self._lut_exp: torch.Tensor | None = None
        self._q_bar_min: int | None = None
        self.calibrated = False

    def calibrate(self, x: torch.Tensor) -> None:
        self._obs.update(x)

    def freeze(self) -> None:
        self.s_x, self.z_x = self._obs.compute_scale_zp(BT_INT8)
        step = float(self.s_x.item())
        self.q_ln2 = int(math.floor(-math.log(2.0) / step))
        self._q_bar_min = self.floor_factor * self.q_ln2
        lut_size = self.floor_factor * abs(self.q_ln2) + 1

        lut = []
        for idx in range(lut_size):
            value = round(math.exp((self._q_bar_min + idx) * step) * (2 ** self._N_EXP))
            lut.append(value)

        self._lut_exp = torch.tensor(lut, dtype=torch.int64)
        self.calibrated = True

    @classmethod
    def from_trace_entry(cls, entry: dict) -> "QIntSoftmax":
        instance = cls(dim=-1)
        instance.s_x = torch.tensor(float(entry["scale_in"]), dtype=torch.float32)
        instance.z_x = torch.tensor(0, dtype=torch.long)
        instance.q_ln2 = int(entry["softmax_q_ln2"])
        instance.floor_factor = int(entry["softmax_floor_factor"])
        instance._q_bar_min = int(entry["softmax_q_bar_min"])
        instance._lut_exp = entry["softmax_lut_exp"]["data"].detach().clone().to(torch.int64)
        instance.calibrated = True
        return instance

    def forward(self, x: torch.Tensor, quant: bool = False):
        if not quant:
            return F.softmax(x.float(), dim=self.dim), None

        assert self.calibrated, "QIntSoftmax must be calibrated or restored from a trace entry."
        assert self._lut_exp is not None
        assert self._q_bar_min is not None

        q = x.long()
        q_max = q.amax(dim=self.dim, keepdim=True)
        q_bar = (q - q_max).clamp(self._q_bar_min, 0)

        lut_exp = self._lut_exp.to(x.device)
        idx = (q_bar - self._q_bar_min).clamp(0, lut_exp.numel() - 1)
        q_exp = lut_exp[idx]
        sums = q_exp.sum(dim=self.dim, keepdim=True)
        return q_exp, sums


def _tensor_data(summary: dict | None) -> torch.Tensor | None:
    if summary is None:
        return None
    data = summary.get("data")
    if data is None:
        return None
    return data.detach().clone()


def _compare_outputs(reference: torch.Tensor, candidate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ref_rows = reference.reshape(-1, reference.shape[-1]).float()
    cand_rows = candidate.reshape(-1, candidate.shape[-1]).float()
    cosine = F.cosine_similarity(ref_rows, cand_rows, dim=-1)
    mae = (ref_rows - cand_rows).abs().mean(dim=-1)
    return cosine, mae


def _format_vector(vector: torch.Tensor, limit: int = 16) -> str:
    flat = vector.detach().cpu().reshape(-1)
    elems = ", ".join(f"{float(value):.6f}" for value in flat[:limit])
    suffix = "" if flat.numel() <= limit else ", ..."
    return f"[{elems}{suffix}]"


def _format_int_vector(vector: torch.Tensor, limit: int = 16) -> str:
    flat = vector.detach().cpu().reshape(-1)
    elems = ", ".join(str(int(value)) for value in flat[:limit])
    suffix = "" if flat.numel() <= limit else ", ..."
    return f"[{elems}{suffix}]"


def _quantize_logits(logits_fp: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor) -> torch.Tensor:
    q = torch.round(logits_fp / scale.to(logits_fp.device)) + zero_point.to(logits_fp.device)
    return q.clamp(BT_INT8.lower_bound, BT_INT8.upper_bound).to(torch.int8)


def _pick_row(tensor: torch.Tensor, row_index: int) -> torch.Tensor:
    rows = tensor.reshape(-1, tensor.shape[-1])
    if row_index < 0 or row_index >= rows.shape[0]:
        raise IndexError(f"Row index {row_index} is out of range for {rows.shape[0]} rows.")
    return rows[row_index]


def _collect_trace_cases(trace_path: Path) -> list[ComparisonCase]:
    with trace_path.open("rb") as handle:
        payload = pickle.load(handle)

    cases: list[ComparisonCase] = []
    for module_name, entry in payload.get("trace", {}).items():
        if entry.get("module_type") != "QIntSoftmax":
            continue

        q_input = _tensor_data(entry.get("q_input"))
        if q_input is None:
            continue

        scale = float(entry["scale_in"])
        logits_fp = q_input.float() * scale
        cases.append(
            ComparisonCase(
                name=module_name,
                logits_fp=logits_fp,
                logits_q=q_input.to(torch.int8),
                qint_trace_entry=entry,
            )
        )

    return cases


@contextmanager
def _capture_softmax_inputs(expected_dim: int = DEFAULT_VECTOR_DIM):
    captured: list[torch.Tensor] = []
    original_softmax = F.softmax

    def patched_softmax(input, dim=None, _stacklevel=3, dtype=None):
        is_last_dim = dim is not None and (dim == -1 or dim == input.ndim - 1)
        if is_last_dim and input.ndim >= 4 and input.shape[-1] == input.shape[-2] == expected_dim:
            captured.append(input.detach().cpu())
        return original_softmax(input, dim=dim, dtype=dtype)

    F.softmax = patched_softmax
    try:
        yield captured
    finally:
        F.softmax = original_softmax


def _load_cifar_image(data_root: Path, image_index: int) -> tuple[torch.Tensor, str]:
    if torchvision is None or transforms is None:
        raise RuntimeError("torchvision is required for Swin capture mode.")

    transform = transforms.Compose([
        transforms.Resize(DEFAULT_IMG_SIZE),
        transforms.CenterCrop(DEFAULT_IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    dataset = torchvision.datasets.CIFAR10(root=data_root, train=False, download=False, transform=transform)
    image, label = dataset[image_index]
    return image.unsqueeze(0), f"CIFAR10[test][{image_index}] label={label}"


def _build_swin_model(device: torch.device) -> tuple[nn.Module, str]:
    if swin_t is None:
        raise RuntimeError("torchvision Swin-T is required for Swin capture mode.")

    try:
        model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        desc = "torchvision Swin-T IMAGENET1K_V1"
    except Exception as exc:
        model = swin_t(weights=None)
        desc = f"torchvision Swin-T random-init fallback ({exc})"

    model.eval().to(device)
    return model, desc


def _collect_swin_cases(device: torch.device, data_root: Path, image_index: int) -> tuple[list[ComparisonCase], str]:
    image, source_desc = _load_cifar_image(data_root, image_index)
    model, model_desc = _build_swin_model(device)
    with torch.no_grad():
        with _capture_softmax_inputs() as captured:
            model(image.to(device))

    if not captured:
        raise RuntimeError("No attention softmax inputs were captured from the Swin forward pass.")

    cases = [
        ComparisonCase(name=f"captured_softmax[{idx}]", logits_fp=logits)
        for idx, logits in enumerate(captured)
    ]
    return cases, f"{source_desc}; {model_desc}"


def _collect_synthetic_case(seed: int) -> tuple[list[ComparisonCase], str]:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(2, 4, DEFAULT_VECTOR_DIM, DEFAULT_VECTOR_DIM, generator=generator)
    return [ComparisonCase(name="synthetic_attention", logits_fp=logits)], f"synthetic seed={seed}"


def _collect_cases(args, device: torch.device) -> tuple[list[ComparisonCase], str]:
    trace_path = args.trace
    if args.source in {"auto", "trace"} and trace_path.exists():
        cases = _collect_trace_cases(trace_path)
        if cases:
            return cases, f"trace {trace_path}"
        if args.source == "trace":
            raise RuntimeError(f"Trace file {trace_path} contains no QIntSoftmax entries.")

    if args.source in {"auto", "swin"}:
        try:
            return _collect_swin_cases(device, args.data_root, args.image_index)
        except Exception as exc:
            if args.source == "swin":
                raise
            print(f"[warn] Falling back from Swin capture: {exc}")

    if args.source == "trace":
        raise RuntimeError(f"Trace file not found: {trace_path}")

    return _collect_synthetic_case(args.seed)


def _run_case(case: ComparisonCase) -> dict:
    approx = ApproximateSoftmax(vector_dim=case.logits_fp.shape[-1], exp_addr_width=8, sigma_addr1_width=8, sigma_addr2_width=14).eval()

    if case.qint_trace_entry is not None:
        qint_softmax = QIntSoftmax.from_trace_entry(case.qint_trace_entry)
        logits_q = case.logits_q
    else:
        qint_softmax = QIntSoftmax(dim=-1)
        qint_softmax.calibrate(case.logits_fp)
        qint_softmax.freeze()
        logits_q = _quantize_logits(case.logits_fp, qint_softmax.s_x, qint_softmax.z_x)

    assert logits_q is not None
    q_exp, sums = qint_softmax(logits_q, quant=True)
    qint_prob = q_exp.float() / sums.clamp(1).float()
    approx_prob = approx(case.logits_fp.float())
    ref_prob = torch.softmax(case.logits_fp.float(), dim=-1)

    cos_qint_vs_approx, mae_qint_vs_approx = _compare_outputs(qint_prob, approx_prob)
    cos_ref_vs_qint, mae_ref_vs_qint = _compare_outputs(ref_prob, qint_prob)
    cos_ref_vs_approx, mae_ref_vs_approx = _compare_outputs(ref_prob, approx_prob)

    return {
        "name": case.name,
        "logits_fp": case.logits_fp,
        "logits_q": logits_q,
        "approx_prob": approx_prob,
        "qint_prob": qint_prob,
        "ref_prob": ref_prob,
        "cos_qint_vs_approx": cos_qint_vs_approx,
        "mae_qint_vs_approx": mae_qint_vs_approx,
        "cos_ref_vs_qint": cos_ref_vs_qint,
        "mae_ref_vs_qint": mae_ref_vs_qint,
        "cos_ref_vs_approx": cos_ref_vs_approx,
        "mae_ref_vs_approx": mae_ref_vs_approx,
        "qint_scale": float(qint_softmax.s_x.item()) if qint_softmax.s_x is not None else None,
        "qint_zero_point": int(qint_softmax.z_x.item()) if qint_softmax.z_x is not None else None,
    }


def _print_summary(results: list[dict], source_desc: str) -> None:
    qint_vs_approx = torch.cat([item["cos_qint_vs_approx"] for item in results])
    ref_vs_qint = torch.cat([item["cos_ref_vs_qint"] for item in results])
    ref_vs_approx = torch.cat([item["cos_ref_vs_approx"] for item in results])
    mae_qint_vs_approx = torch.cat([item["mae_qint_vs_approx"] for item in results])

    print("=" * 72)
    print("QIntSoftmax vs ApproximateSoftmax")
    print("=" * 72)
    print(f"Source        : {source_desc}")
    print(f"Compared sets : {len(results)}")
    print(f"Compared rows : {sum(item['cos_qint_vs_approx'].numel() for item in results)}")
    print()
    print("Cosine similarity")
    print(f"  QInt vs Approx : mean={qint_vs_approx.mean().item():.6f} min={qint_vs_approx.min().item():.6f} max={qint_vs_approx.max().item():.6f}")
    print(f"  Ref  vs QInt   : mean={ref_vs_qint.mean().item():.6f} min={ref_vs_qint.min().item():.6f} max={ref_vs_qint.max().item():.6f}")
    print(f"  Ref  vs Approx : mean={ref_vs_approx.mean().item():.6f} min={ref_vs_approx.min().item():.6f} max={ref_vs_approx.max().item():.6f}")
    print()
    print("Mean absolute error per row")
    print(f"  QInt vs Approx : mean={mae_qint_vs_approx.mean().item():.6f} max={mae_qint_vs_approx.max().item():.6f}")


def _print_sample(result: dict, row_index: int) -> None:
    logits_fp_row = _pick_row(result["logits_fp"], row_index)
    logits_q_row = _pick_row(result["logits_q"], row_index)
    qint_row = _pick_row(result["qint_prob"], row_index)
    approx_row = _pick_row(result["approx_prob"], row_index)
    ref_row = _pick_row(result["ref_prob"], row_index)

    print()
    print("Sample row")
    print(f"  Case          : {result['name']}")
    print(f"  Row index     : {row_index}")
    print(f"  Vector length : {logits_fp_row.numel()}")
    print(f"  QInt scale    : {result['qint_scale']:.8f}" if result["qint_scale"] is not None else "  QInt scale    : n/a")
    print(f"  QInt zp       : {result['qint_zero_point']}" if result["qint_zero_point"] is not None else "  QInt zp       : n/a")
    print(f"  Input fp      : {_format_vector(logits_fp_row)}")
    print(f"  Input int8    : {_format_int_vector(logits_q_row)}")
    print(f"  QInt output   : {_format_vector(qint_row)}")
    print(f"  Approx output : {_format_vector(approx_row)}")
    print(f"  Ref output    : {_format_vector(ref_row)}")
    print(f"  Cos(QInt, Approx): {F.cosine_similarity(qint_row.unsqueeze(0), approx_row.unsqueeze(0)).item():.6f}")
    print(f"  Sum(QInt)        : {qint_row.sum().item():.6f}")
    print(f"  Sum(Approx)      : {approx_row.sum().item():.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare the notebook QIntSoftmax against the hardware-faithful 2D-LUT ApproximateSoftmax.")
    parser.add_argument("--source", choices=["auto", "trace", "swin", "synthetic"], default="auto", help="Input source: prefer quant_trace.pkl, capture live Swin logits, or use synthetic logits.")
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE_PATH, help="Path to quant_trace.pkl produced by software/modeling/quant_swin_hw.ipynb.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Root directory of CIFAR-10 data for Swin capture mode.")
    parser.add_argument("--image-index", type=int, default=0, help="CIFAR-10 test image index used in Swin capture mode.")
    parser.add_argument("--sample-case", type=int, default=0, help="Which compared tensor set to print as the sample case.")
    parser.add_argument("--sample-row", type=int, default=0, help="Which flattened row to print from the selected sample case.")
    parser.add_argument("--seed", type=int, default=20260515, help="Seed used for synthetic fallback mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cases, source_desc = _collect_cases(args, device)
    if not cases:
        raise RuntimeError("No comparison cases were collected.")

    results = [_run_case(case) for case in cases]
    _print_summary(results, source_desc)

    if args.sample_case < 0 or args.sample_case >= len(results):
        raise IndexError(f"Sample case index {args.sample_case} is out of range for {len(results)} cases.")
    _print_sample(results[args.sample_case], args.sample_row)


if __name__ == "__main__":
    main()