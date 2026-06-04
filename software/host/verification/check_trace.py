import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

pkl_path = ROOT / "software" / "modeling" / "quant_trace.pkl"
json_path = ROOT / "software" / "modeling" / "quant_trace.json"
slim_path = ROOT / "software" / "modeling" / "quant_trace_slim.json"

pkl = pickle.loads(pkl_path.read_bytes())["trace"]
jsn = json.loads(json_path.read_text())["trace"]

for stage in range(3):
    to_stage = stage + 1
    key = f"layers.{to_stage}.blocks.0.norm1"
    pk = pkl[key]
    jk = jsn[key]
    print(f"\n{key}:")
    for field in ["scale_in", "zp_in"]:
        pv = pk[field]
        jv = jk[field]
        match = "MATCH" if pv == jv else "DIFF"
        print(f"  {field}: pkl={repr(pv)}  json={repr(jv)}  {match}")
        if isinstance(pv, float) and pv != jv:
            print(f"    pkl={pv:.20e}  json={jv:.20e}")

# Also check slim trace
if slim_path.exists():
    slim = json.loads(slim_path.read_text())["trace"]
    print("\n\n=== Slim trace comparison ===")
    for stage in range(3):
        to_stage = stage + 1
        key = f"layers.{to_stage}.blocks.0.norm1"
        pk = pkl[key]
        sk = slim[key]
        print(f"\n{key}:")
        for field in ["scale_in", "zp_in"]:
            pv = pk[field]
            sv = sk[field]
            match = "MATCH" if pv == sv else "DIFF"
            print(f"  {field}: pkl={repr(pv)}  slim={repr(sv)}  {match}")
            if isinstance(pv, float) and pv != sv:
                print(f"    pkl={pv:.20e}  slim={sv:.20e}")

# Check global_output_scale/zp from block manifests
print("\n\n=== Block manifest params ===")
VECTOR_ROOT = ROOT / "software_verifications" / "top" / "full_swin_vectors"
for stage in range(3):
    blocks = sorted(VECTOR_ROOT.glob(f"s{stage}_b*"))
    last = blocks[-1]
    manifest = json.loads((last / "block_manifest.json").read_text())
    print(f"\n{last.name}:")
    print(f"  global_output_scale = {repr(manifest['global_output_scale'])}")
    print(f"  global_output_zero_point = {repr(manifest['global_output_zero_point'])}")
