import json, struct
import sys
from pathlib import Path
from safetensors.torch import load_file

model_dir = Path(sys.argv[1])

def read_header_manually(model_dir):
    with open(model_dir / "model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        print(f"{n=}")
        header = json.loads(f.read(n))

    for name, t in header.items():
        if name != "__metadata__":
            print(name, t["dtype"], t["shape"], t["data_offsets"])

def read_header(model_dir):
    sd = load_file(model_dir / "model.safetensors")          # device="cpu" domyślnie
    for name, t in sd.items():
        print(name, t.dtype, tuple(t.shape))

read_header(model_dir)
