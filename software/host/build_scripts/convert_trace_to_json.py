import json
import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]

def to_primitive(obj):
    if isinstance(obj, dict):
        return {k: to_primitive(v) for k, v in obj.items()}
    elif isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    elif isinstance(obj, np.ndarray):
        return obj.item() if obj.size == 1 else obj.tolist()
    elif isinstance(obj, (int, float, str, bool)):
        return obj
    else:
        return obj

p = ROOT / "software" / "modeling" / "quant_trace.pkl"
if p.exists():
    data = pickle.loads(p.read_bytes())
    json_data = to_primitive(data)
    (ROOT / "software" / "modeling" / "quant_trace.json").write_text(json.dumps(json_data, indent=2))
    print("Converted quant_trace.pkl to quant_trace.json")
else:
    print(f"Could not find {p}")
