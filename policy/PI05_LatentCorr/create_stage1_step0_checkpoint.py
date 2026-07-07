from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from .train_stage1_unified_failure_multitask_latent import build_model


def _load_template_args(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser("Create a PI0.5 LatentCorr Stage1 step0 checkpoint without training.")
    parser.add_argument("--template-args-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pytorch-weight-path", default=None)
    args = parser.parse_args()

    template_path = Path(args.template_args_json).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    payload_args = _load_template_args(template_path)
    payload_args["device"] = args.device
    payload_args["output_dir"] = str(output_dir)
    if args.pytorch_weight_path:
        payload_args["pytorch_weight_path"] = str(Path(args.pytorch_weight_path).expanduser().resolve())
        payload_args["task_checkpoint_dir"] = None

    ns = SimpleNamespace(**payload_args)
    device = torch.device(args.device)
    model, pytorch_weight_path, init_meta = build_model(ns, device)
    model.eval()

    payload_args["resolved_pytorch_weight_path"] = None if pytorch_weight_path is None else str(pytorch_weight_path)
    payload_args["resolved_base_pi0_init_source"] = init_meta["init_source"]
    payload_args["resolved_base_pi0_checkpoint_dir"] = init_meta["resolved_checkpoint_dir"]
    payload_args["step0_template_args_json"] = str(template_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        "step": 0,
        "sample_count": 0,
        "model": model.state_dict(),
        "optimizer": {},
        "args": payload_args,
    }
    ckpt_path = output_dir / "stage1_step_0000000.pt"
    latest_path = output_dir / "latest.pt"
    torch.save(ckpt_payload, ckpt_path)
    torch.save(ckpt_payload, latest_path)
    with (output_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(payload_args, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"[step0] saved {ckpt_path}")
    print(f"[step0] latest {latest_path}")


if __name__ == "__main__":
    main()
