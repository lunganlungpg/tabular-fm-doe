"""Write docs/weights.js for the browser version from src/priorfit/weights.npz."""

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from priorfit import transformer as N  # noqa: E402


def main():
    W = np.load(ROOT / "src/priorfit/weights.npz")
    data = b"".join(W[n].astype("<f2").tobytes() for n in N.shapes())
    head = {"d": N.WIDTH, "heads": N.HEADS, "layers": N.LAYERS, "parts": N.PARTS}
    head |= {"shapes": [[n, list(s)] for n, s in N.shapes().items()]}
    head["data"] = base64.b64encode(data).decode()
    (ROOT / "docs/weights.js").write_text("const WEIGHTS=" + json.dumps(head) + ";\n")


if __name__ == "__main__":
    main()
