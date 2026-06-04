import json
import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]

def filter_tensors(obj, key_name=None):
    if isinstance(obj, dict):
        new_obj = {}
        for k, v in obj.items():
            filtered_v = filter_tensors(v, key_name=k)
            if filtered_v is not None:
                new_obj[k] = filtered_v
        return new_obj
    elif isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        elif key_name == "input_image":
            return obj.tolist()
        return None
    elif isinstance(obj, np.ndarray):
        if obj.size == 1:
            return obj.item()
        elif key_name == "input_image":
            return obj.tolist()
        return None
    elif isinstance(obj, (int, float, str, bool)):
        return obj
    elif isinstance(obj, list):
        if key_name == "input_image":
            return obj
        return None
    else:
        return None

p = ROOT / "software" / "modeling" / "quant_trace.pkl"
if p.exists():
    data = pickle.loads(p.read_bytes())
    json_data = filter_tensors(data)
    out_path = ROOT / "software" / "modeling" / "quant_trace.json"
    out_path.write_text(json.dumps(json_data, indent=2))
    print(f"Filtered quant_trace.json created! Size: {out_path.stat().st_size / 1024 / 1024:.2f} MB")
else:
    print(f"Could not find {p}")
