from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_model

from .common import prepare_openpi_imports


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert an OpenPI PI0.5 Orbax params checkpoint to the local PyTorch model.safetensors format."
    )
    parser.add_argument("--params-dir", required=True, help="Path to the Orbax params directory.")
    parser.add_argument("--output-dir", required=True, help="Directory where model.safetensors will be written.")
    parser.add_argument("--train-config-name", default="pi05_aloha_robotwin_singleview_base")
    parser.add_argument("--assets-src-dir", default=None, help="Optional source assets dir to copy into output-dir/assets.")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _tensor(array: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array)).to(dtype=like.dtype)


def _linear_kernel(array: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return _tensor(np.asarray(array).T, like)


def _conv_kernel(array: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return _tensor(np.asarray(array).transpose(3, 2, 0, 1), like)


def _flatten_heads_kernel(array: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    arr = np.asarray(array)
    return _tensor(arr.reshape(arr.shape[0], -1).T, like)


def _flatten_heads_bias(array: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return _tensor(np.asarray(array).reshape(-1), like)


def _vision_out_kernel(array: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    arr = np.asarray(array).transpose(2, 0, 1)
    return _tensor(arr.reshape(arr.shape[0], arr.shape[1] * arr.shape[2]), like)


def _gemma_q(array: np.ndarray, layer_idx: int, like: torch.Tensor) -> torch.Tensor:
    # JAX: x[... D] * w[N D H] -> q[... N H].
    arr = np.asarray(array[layer_idx]).transpose(0, 2, 1)
    return _tensor(arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2]), like)


def _gemma_kv(array: np.ndarray, layer_idx: int, kv_idx: int, like: torch.Tensor) -> torch.Tensor:
    # JAX: x[... D] * w[2 K D H] -> k/v[... K H]. PI0.5 uses K=1.
    arr = np.asarray(array[layer_idx, kv_idx, 0]).T
    return _tensor(arr, like)


def _gemma_o(array: np.ndarray, layer_idx: int, like: torch.Tensor) -> torch.Tensor:
    # JAX: encoded[... N H] * w[N H D] -> out[... D].
    arr = np.asarray(array[layer_idx]).transpose(2, 0, 1)
    return _tensor(arr.reshape(arr.shape[0], arr.shape[1] * arr.shape[2]), like)


def _assign(state: dict[str, torch.Tensor], key: str, value: torch.Tensor, filled: set[str]) -> None:
    if key not in state:
        raise KeyError(f"PyTorch state key not found: {key}")
    if tuple(state[key].shape) != tuple(value.shape):
        raise ValueError(f"Shape mismatch for {key}: expected {tuple(state[key].shape)}, got {tuple(value.shape)}")
    state[key] = value
    filled.add(key)


def map_orbax_to_state_dict(params: dict[str, Any], state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], set[str]]:
    p = params["PaliGemma"]
    img = p["img"]
    llm = p["llm"]
    filled: set[str] = set()

    vision = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
    _assign(state, f"{vision}.embeddings.patch_embedding.weight", _conv_kernel(img["embedding"]["kernel"], state[f"{vision}.embeddings.patch_embedding.weight"]), filled)
    _assign(state, f"{vision}.embeddings.patch_embedding.bias", _tensor(img["embedding"]["bias"], state[f"{vision}.embeddings.patch_embedding.bias"]), filled)
    _assign(state, f"{vision}.embeddings.position_embedding.weight", _tensor(img["pos_embedding"][0], state[f"{vision}.embeddings.position_embedding.weight"]), filled)
    _assign(state, f"{vision}.post_layernorm.weight", _tensor(img["Transformer"]["encoder_norm"]["scale"], state[f"{vision}.post_layernorm.weight"]), filled)
    _assign(state, f"{vision}.post_layernorm.bias", _tensor(img["Transformer"]["encoder_norm"]["bias"], state[f"{vision}.post_layernorm.bias"]), filled)

    enc = img["Transformer"]["encoderblock"]
    for i in range(enc["LayerNorm_0"]["scale"].shape[0]):
        prefix = f"{vision}.encoder.layers.{i}"
        _assign(state, f"{prefix}.layer_norm1.weight", _tensor(enc["LayerNorm_0"]["scale"][i], state[f"{prefix}.layer_norm1.weight"]), filled)
        _assign(state, f"{prefix}.layer_norm1.bias", _tensor(enc["LayerNorm_0"]["bias"][i], state[f"{prefix}.layer_norm1.bias"]), filled)
        _assign(state, f"{prefix}.layer_norm2.weight", _tensor(enc["LayerNorm_1"]["scale"][i], state[f"{prefix}.layer_norm2.weight"]), filled)
        _assign(state, f"{prefix}.layer_norm2.bias", _tensor(enc["LayerNorm_1"]["bias"][i], state[f"{prefix}.layer_norm2.bias"]), filled)
        attn = enc["MultiHeadDotProductAttention_0"]
        for jax_name, torch_name in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            _assign(state, f"{prefix}.self_attn.{torch_name}.weight", _flatten_heads_kernel(attn[jax_name]["kernel"][i], state[f"{prefix}.self_attn.{torch_name}.weight"]), filled)
            _assign(state, f"{prefix}.self_attn.{torch_name}.bias", _flatten_heads_bias(attn[jax_name]["bias"][i], state[f"{prefix}.self_attn.{torch_name}.bias"]), filled)
        _assign(state, f"{prefix}.self_attn.out_proj.weight", _vision_out_kernel(attn["out"]["kernel"][i], state[f"{prefix}.self_attn.out_proj.weight"]), filled)
        _assign(state, f"{prefix}.self_attn.out_proj.bias", _tensor(attn["out"]["bias"][i], state[f"{prefix}.self_attn.out_proj.bias"]), filled)
        _assign(state, f"{prefix}.mlp.fc1.weight", _linear_kernel(enc["MlpBlock_0"]["Dense_0"]["kernel"][i], state[f"{prefix}.mlp.fc1.weight"]), filled)
        _assign(state, f"{prefix}.mlp.fc1.bias", _tensor(enc["MlpBlock_0"]["Dense_0"]["bias"][i], state[f"{prefix}.mlp.fc1.bias"]), filled)
        _assign(state, f"{prefix}.mlp.fc2.weight", _linear_kernel(enc["MlpBlock_0"]["Dense_1"]["kernel"][i], state[f"{prefix}.mlp.fc2.weight"]), filled)
        _assign(state, f"{prefix}.mlp.fc2.bias", _tensor(enc["MlpBlock_0"]["Dense_1"]["bias"][i], state[f"{prefix}.mlp.fc2.bias"]), filled)

    projector = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear"
    _assign(state, f"{projector}.weight", _linear_kernel(img["head"]["kernel"], state[f"{projector}.weight"]), filled)
    _assign(state, f"{projector}.bias", _tensor(img["head"]["bias"], state[f"{projector}.bias"]), filled)

    vlm = "paligemma_with_expert.paligemma.model.language_model"
    embed = llm["embedder"]["input_embedding"]
    _assign(state, f"{vlm}.embed_tokens.weight", _tensor(embed, state[f"{vlm}.embed_tokens.weight"]), filled)
    _assign(state, "paligemma_with_expert.paligemma.lm_head.weight", _tensor(embed, state["paligemma_with_expert.paligemma.lm_head.weight"]), filled)
    _assign(state, f"{vlm}.norm.weight", _tensor(llm["final_norm"]["scale"], state[f"{vlm}.norm.weight"]), filled)

    def map_gemma_layers(*, torch_prefix: str, suffix: str, width: int, hidden: int) -> None:
        for i in range(llm["layers"]["attn"][f"q_einsum{suffix}"]["w"].shape[0]):
            prefix = f"{torch_prefix}.layers.{i}"
            _assign(state, f"{prefix}.self_attn.q_proj.weight", _gemma_q(llm["layers"]["attn"][f"q_einsum{suffix}"]["w"], i, state[f"{prefix}.self_attn.q_proj.weight"]), filled)
            _assign(state, f"{prefix}.self_attn.k_proj.weight", _gemma_kv(llm["layers"]["attn"][f"kv_einsum{suffix}"]["w"], i, 0, state[f"{prefix}.self_attn.k_proj.weight"]), filled)
            _assign(state, f"{prefix}.self_attn.v_proj.weight", _gemma_kv(llm["layers"]["attn"][f"kv_einsum{suffix}"]["w"], i, 1, state[f"{prefix}.self_attn.v_proj.weight"]), filled)
            _assign(state, f"{prefix}.self_attn.o_proj.weight", _gemma_o(llm["layers"]["attn"][f"attn_vec_einsum{suffix}"]["w"], i, state[f"{prefix}.self_attn.o_proj.weight"]), filled)
            gate_up = llm["layers"][f"mlp{suffix}"]["gating_einsum"][i]
            _assign(state, f"{prefix}.mlp.gate_proj.weight", _linear_kernel(gate_up[0], state[f"{prefix}.mlp.gate_proj.weight"]), filled)
            _assign(state, f"{prefix}.mlp.up_proj.weight", _linear_kernel(gate_up[1], state[f"{prefix}.mlp.up_proj.weight"]), filled)
            _assign(state, f"{prefix}.mlp.down_proj.weight", _linear_kernel(llm["layers"][f"mlp{suffix}"]["linear"][i], state[f"{prefix}.mlp.down_proj.weight"]), filled)
            if suffix:
                _assign(state, f"{prefix}.input_layernorm.dense.weight", _linear_kernel(llm["layers"][f"pre_attention_norm{suffix}"]["Dense_0"]["kernel"][i], state[f"{prefix}.input_layernorm.dense.weight"]), filled)
                _assign(state, f"{prefix}.input_layernorm.dense.bias", _tensor(llm["layers"][f"pre_attention_norm{suffix}"]["Dense_0"]["bias"][i], state[f"{prefix}.input_layernorm.dense.bias"]), filled)
                _assign(state, f"{prefix}.post_attention_layernorm.dense.weight", _linear_kernel(llm["layers"][f"pre_ffw_norm{suffix}"]["Dense_0"]["kernel"][i], state[f"{prefix}.post_attention_layernorm.dense.weight"]), filled)
                _assign(state, f"{prefix}.post_attention_layernorm.dense.bias", _tensor(llm["layers"][f"pre_ffw_norm{suffix}"]["Dense_0"]["bias"][i], state[f"{prefix}.post_attention_layernorm.dense.bias"]), filled)
            else:
                _assign(state, f"{prefix}.input_layernorm.weight", _tensor(llm["layers"]["pre_attention_norm"]["scale"][i], state[f"{prefix}.input_layernorm.weight"]), filled)
                _assign(state, f"{prefix}.post_attention_layernorm.weight", _tensor(llm["layers"]["pre_ffw_norm"]["scale"][i], state[f"{prefix}.post_attention_layernorm.weight"]), filled)

    map_gemma_layers(torch_prefix=vlm, suffix="", width=2048, hidden=16384)
    expert = "paligemma_with_expert.gemma_expert.model"
    map_gemma_layers(torch_prefix=expert, suffix="_1", width=1024, hidden=4096)
    _assign(state, f"{expert}.norm.dense.weight", _linear_kernel(llm["final_norm_1"]["Dense_0"]["kernel"], state[f"{expert}.norm.dense.weight"]), filled)
    _assign(state, f"{expert}.norm.dense.bias", _tensor(llm["final_norm_1"]["Dense_0"]["bias"], state[f"{expert}.norm.dense.bias"]), filled)

    _assign(state, "action_in_proj.weight", _linear_kernel(params["action_in_proj"]["kernel"], state["action_in_proj.weight"]), filled)
    _assign(state, "action_in_proj.bias", _tensor(params["action_in_proj"]["bias"], state["action_in_proj.bias"]), filled)
    _assign(state, "action_out_proj.weight", _linear_kernel(params["action_out_proj"]["kernel"], state["action_out_proj.weight"]), filled)
    _assign(state, "action_out_proj.bias", _tensor(params["action_out_proj"]["bias"], state["action_out_proj.bias"]), filled)
    _assign(state, "time_mlp_in.weight", _linear_kernel(params["time_mlp_in"]["kernel"], state["time_mlp_in.weight"]), filled)
    _assign(state, "time_mlp_in.bias", _tensor(params["time_mlp_in"]["bias"], state["time_mlp_in.bias"]), filled)
    _assign(state, "time_mlp_out.weight", _linear_kernel(params["time_mlp_out"]["kernel"], state["time_mlp_out.weight"]), filled)
    _assign(state, "time_mlp_out.bias", _tensor(params["time_mlp_out"]["bias"], state["time_mlp_out.bias"]), filled)
    return state, filled


def main() -> None:
    args = build_argparser().parse_args()
    os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")
    prepare_openpi_imports()

    from openpi.models.model import restore_params
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.training import config as openpi_config

    params_dir = Path(args.params_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    model_path = output_dir / "model.safetensors"
    if model_path.exists() and not args.overwrite:
        raise FileExistsError(f"{model_path} already exists; pass --overwrite to replace it")

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = openpi_config.get_config(args.train_config_name)
    model = PI0Pytorch(config=cfg.model)
    state = dict(model.state_dict())
    params = restore_params(params_dir, restore_type=np.ndarray)
    mapped_state, filled = map_orbax_to_state_dict(params, state)
    missing, unexpected = model.load_state_dict(mapped_state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected load_state_dict result: missing={missing}, unexpected={unexpected}")
    save_model(model, str(model_path))

    if args.assets_src_dir:
        src = Path(args.assets_src_dir).expanduser().resolve()
        dst = output_dir / "assets"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    kept_initialized = sorted(set(model.state_dict()) - filled)
    report = {
        "params_dir": str(params_dir),
        "output_dir": str(output_dir),
        "model_path": str(model_path),
        "train_config_name": args.train_config_name,
        "mapped_key_count": len(filled),
        "state_key_count": len(model.state_dict()),
        "kept_initialized_keys": kept_initialized,
        "assets_src_dir": args.assets_src_dir,
    }
    (output_dir / "conversion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
