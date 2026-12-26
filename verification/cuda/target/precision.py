"""Read-only CUDA test with the stored actor and a repeated initial frame.

Run from the release root with PYTHONPATH=.:vendor/CodefyUI/backend.
This isolates numerical variation without a simulator, training or graph edits.
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.nodes.utility.graph_model import build_graph_model
from flowrl import Config
from flowrl.hardware import cuda_image_precision
from flowrl.models import PolicyHead


HERE = Path(__file__).resolve().parent
GUI = HERE.parent / "gui"


@torch.inference_mode()
def check(checkpoint):
    graph = json.loads((GUI / "External_Simulator_RL_Demo.json").read_text())
    specs = {
        n["data"]["label"]: json.loads(n["data"]["params"]["layers"])
        for n in graph["nodes"]
        if n["type"] == "SequentialModel"
    }
    frame = GUI / "runs/20261226T101642Z-c537dc4b/first_frame.png"
    pixels = torch.from_numpy(np.array(Image.open(frame))).cuda().float() / 255
    frames = pixels[None, None, None].repeat(1, 24, 1, 1, 1)
    cfg = Config(device="cuda:0", model="gru", hidden=256)
    head = (
        PolicyHead(
            cfg,
            0,
            7,
            True,
            custom=build_graph_model(specs["Actor"]),
            encoder_net=build_graph_model(specs["CNN Encoder"]),
            image_sample=frames[:, 0],
        )
        .cuda()
        .eval()
    )
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    prefix = "module.0.module."
    head.load_state_dict({k.removeprefix(prefix): v for k, v in saved["actor"].items()})
    reset = torch.zeros(1, 24, 1, dtype=torch.bool, device="cuda")
    reset[:, ::12] = True
    memory = torch.zeros(1, 24, 256, device="cuda")
    blank = memory[..., :0]
    h = memory[:, 0]
    enc, live = [], []
    for i in range(24):
        enc.append(head.encode(frames[:, i]))
        h = head.embed(blank[:, i], h, reset[:, i], frames[:, i])
        live.append(h)
    z = torch.stack(enc, 1)
    steps = torch.stack(live, 1)
    batched = head.embed(blank, memory, reset, frames)
    # Reuse the same GRU with identical inputs, bypassing batched convolutions.
    cell = PolicyHead(cfg, 256, 7, True).cuda().eval()
    cell.cell = head.cell
    fixed = cell.embed(z, memory, reset)
    torch.testing.assert_close(steps, fixed, rtol=0, atol=0)
    torch.testing.assert_close(batched[:, 0], batched[:, 12], rtol=0, atol=0)
    print(checkpoint.name, "update", saved["update"])
    print("  max abs encoder difference", (head.encode(frames) - z).abs().max().item())
    error = (batched - steps).abs().max().item()
    print("  max abs memory difference", error)
    print("  max abs same-feature GRU difference", (fixed - steps).abs().max().item())
    print(
        "  max abs post-reset difference",
        (batched[:, 0] - batched[:, 12]).abs().max().item(),
    )
    return error


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name())
    conv = torch.backends.cudnn.conv
    old = conv.fp32_precision
    try:
        conv.fp32_precision = "tf32"
        print("Control", conv.fp32_precision)
        checkpoints = [
            GUI / "External_Simulator_RL_Demo.pt",
            HERE / "Window_Lower_Target.pt",
        ]
        for p in checkpoints:
            check(p)
        with cuda_image_precision() as actual:
            print("FlowRL", actual)
            for p in checkpoints:
                assert check(p) < 1e-5
        assert conv.fp32_precision == "tf32"
    finally:
        conv.fp32_precision = old
