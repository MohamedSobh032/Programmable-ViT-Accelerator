import os, sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import swin_t, Swin_T_Weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lut_2d_softmax import ApproximateSoftmax

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR    = str(Path(__file__).resolve().parent.parent / "data")
CKPT_PATH   = str(Path(__file__).resolve().parent / "swin_t_cifar10_head.pt")
BATCH_SIZE  = 64 if DEVICE == "cuda" else 16
NUM_WORKERS = 4 if DEVICE == "cuda" else 2
FT_EPOCHS   = 5
FT_LR       = 1e-3

# max_sum must be >= 49. Using 64 for a small safety margin.
WINDOW_TOKENS = 49
APPROX_MAX_SUM = 64

_orig_F_softmax = F.softmax            # save the real implementation once
class _SoftmaxPatcher:

    mode: str = "real"                 # "real" | "approx" | "int8_real" | "int8_approx"
    approx_sm: nn.Module = None

    @staticmethod
    def _patched_softmax(input, dim=None, _stacklevel=3, dtype=None):
        is_last = dim is not None and (dim == -1 or dim == input.ndim - 1)
        mode = _SoftmaxPatcher.mode

        if not is_last or mode == "real":
            return _orig_F_softmax(input, dim=dim, dtype=dtype)

        x = input

        # Simulate INT8 quantisation of attention scores (per-row)
        if "int8" in mode:
            with torch.no_grad():
                vmax = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = vmax / 127.0
            x = torch.round(x / scale).clamp(-128, 127) * scale

        # Approximate or real softmax on (possibly quantised) input
        if "approx" in mode:
            return _SoftmaxPatcher.approx_sm(x)
        
        return _orig_F_softmax(x, dim=dim, dtype=dtype)


def install_patch():
    F.softmax = _SoftmaxPatcher._patched_softmax


def set_mode(mode: str, approx_sm: nn.Module = None):
    _SoftmaxPatcher.mode = mode
    if approx_sm is not None:
        _SoftmaxPatcher.approx_sm = approx_sm


def restore_patch():
    F.softmax = _orig_F_softmax


def get_cifar10_loaders():
    norm = transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize(232),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm,
    ])
    test_tf = transforms.Compose([
        transforms.Resize(232),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])
    train_ds = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=train_tf)
    test_ds = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    return train_loader, test_loader


def get_model():
    """Load Swin-T pretrained on ImageNet-1K, swap head for CIFAR-10."""
    model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
    in_feat = model.head.in_features          # 768
    model.head = nn.Linear(in_feat, 10)       # CIFAR-10 has 10 classes
    return model.to(DEVICE)


@torch.no_grad()
def extract_features(model, loader, device):
    """
    Forward all data through the frozen backbone (everything except
    model.head) and return (features, labels) tensors on CPU.
    """
    head_bak = model.head
    model.head = nn.Identity()
    model.eval()

    feats_list, labels_list = [], []
    n_batches = len(loader)
    for i, (imgs, lbls) in enumerate(loader):
        feats_list.append(model(imgs.to(device)).cpu())
        labels_list.append(lbls)
        if (i + 1) % 50 == 0 or i + 1 == n_batches:
            print(f"\rbatch {i+1}/{n_batches}", end="", flush=True)
    print()

    model.head = head_bak
    return torch.cat(feats_list), torch.cat(labels_list)


def finetune_head(model, train_feats, train_labels, device):
    """Train only model.head on pre-extracted features."""
    head = model.head.to(device)
    dataset = TensorDataset(train_feats, train_labels)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    opt = torch.optim.Adam(head.parameters(), lr=FT_LR)
    crit = nn.CrossEntropyLoss()

    head.train()
    for ep in range(1, FT_EPOCHS + 1):
        correct = total = 0
        loss_sum = 0.0
        for feat, lbl in loader:
            feat, lbl = feat.to(device), lbl.to(device)
            logits = head(feat)
            loss = crit(logits, lbl)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * lbl.size(0)
            correct += (logits.argmax(1) == lbl).sum().item()
            total += lbl.size(0)
        print(f"Epoch {ep}/{FT_EPOCHS} --> loss={loss_sum / total:.4f}  acc={100 * correct / total:.1f}%")
    head.eval()


@torch.no_grad()
def evaluate(model, test_loader, device):
    model.eval()
    correct = total = 0
    n_batches = len(test_loader)
    for i, (imgs, lbls) in enumerate(test_loader):
        imgs, lbls = imgs.to(device), lbls.to(device)
        preds = model(imgs).argmax(1)
        correct += (preds == lbls).sum().item()
        total += lbls.size(0)
        if (i + 1) % 25 == 0 or i + 1 == n_batches:
            print(f"\neval batch {i+1}/{n_batches}", end="", flush=True)
    print()
    return 100.0 * correct / total


def main():
    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True

    sep = "=" * 62
    print(sep)
    print("Swin-T x Approximate Softmax -- CIFAR-10 Comparison")
    print(sep)
    print(f"Device          : {DEVICE}")
    print(f"Batch size      : {BATCH_SIZE}")
    print(f"Fine-tune epochs: {FT_EPOCHS}")
    print(f"Approx LUT      : w=8, n_exp=512, n_sum=512, max_sum={APPROX_MAX_SUM}")
    print(sep)

    print("\n[1/4] Loading CIFAR-10")
    train_loader, test_loader = get_cifar10_loaders()
    print(f"  Train: {len(train_loader.dataset)} images")
    print(f"  Test : {len(test_loader.dataset)} images")

    print("\n[2/4] Preparing model")
    model = get_model()

    if os.path.exists(CKPT_PATH):
        print(f"Loading cached head weights: {CKPT_PATH}")
        state = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.head.load_state_dict(state)
    else:
        # Freeze backbone
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True

        print("Extracting backbone features (one-time)")
        feats, labels = extract_features(model, train_loader, DEVICE)

        print("Fine-tuning classification head ...")
        finetune_head(model, feats, labels, DEVICE)
        torch.save(model.head.state_dict(), CKPT_PATH)
        print(f"Saved head weights: {CKPT_PATH}")

    approx_sm = ApproximateSoftmax(w=8, input_range=12.0, n_exp=512, n_sum=512, max_sum=APPROX_MAX_SUM).to(DEVICE)
    install_patch()

    # Quick sanity check that patching works
    _test = torch.randn(2, 5, device=DEVICE)
    set_mode("approx", approx_sm)
    _out = F.softmax(_test, dim=-1)
    assert _out.shape == _test.shape, "Softmax patch failed!"
    set_mode("real")

    print(f"\n[3/4] Evaluating all configurations ...\n")
    modes = [
        ("real", "FP32 + real softmax"),
        ("approx", "FP32 + LUT approximate softmax"),
        ("int8_real", "INT8 + real softmax"),
        ("int8_approx", "INT8 + LUT approximate softmax"),
    ]

    results = {}
    for mode_key, label in modes:
        set_mode(mode_key, approx_sm)
        acc = evaluate(model, test_loader, DEVICE)
        results[mode_key] = acc
        print(f"{label}:{acc:6.2f}%\n")

    restore_patch()

    baseline = results["real"]
    print(f"\n[4/4]\n{sep}")
    print("COMPARISON REPORT")
    print(f"{sep}")
    print(f"{'Configuration':<42s} {'Accuracy':>9s} {'Δ vs base':>10s}")
    print(f"{'-' * 62}")
    for mode_key, label in modes:
        acc = results[mode_key]
        if mode_key == "real":
            delta_str = "  (base)"
        else:
            delta_str = f"{acc - baseline:+.2f}%"
        print(f"  {label:<42s} {acc:8.2f}%  {delta_str:>10s}")


if __name__ == "__main__":
    main()
