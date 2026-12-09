# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch.nn as nn

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.deepseek_v4.common.eplb_util import dspark_draft_supports_eplb
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config

logger = init_logger(__name__)


def _resolve_dspark_attention_backend(
    draft_model_config: ModelConfig,
    draft_backend: AttentionBackendEnum | None,
    target_backend: AttentionBackendEnum | None,
) -> AttentionBackendEnum | None:
    if draft_backend is not None:
        return draft_backend
    # DeepSeek-V4(.1) draft layers share the target's KV-cache layout. Other
    # DSpark architectures may use a different attention kind.
    if draft_model_config.hf_config.model_type in ("deepseek_v4", "deepseek_v41"):
        if target_backend is not None:
            logger.info_once(
                "Using the target model's %s attention backend for the "
                "DeepSeek-V4 DSpark drafter.",
                target_backend.name,
            )
        return target_backend
    return None


def _get_dspark_parallel_config(
    parallel_config: ParallelConfig,
    tensor_parallel_size: int,
    draft_model_config: ModelConfig,
) -> ParallelConfig:
    enable_draft_eplb = parallel_config.enable_eplb and dspark_draft_supports_eplb(
        draft_model_config
    )
    if parallel_config.enable_eplb and not enable_draft_eplb:
        logger.warning_once(
            "EPLB is disabled for the DSpark draft model (%s). EPLB remains "
            "enabled for the target model.",
            draft_model_config.hf_config.model_type,
        )

    if enable_draft_eplb:
        return replace(
            parallel_config,
            pipeline_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            enable_elastic_ep=False,
        )

    return replace(
        parallel_config,
        pipeline_parallel_size=1,
        tensor_parallel_size=tensor_parallel_size,
        enable_eplb=False,
        eplb_config=replace(
            parallel_config.eplb_config,
            num_redundant_experts=0,
        ),
        enable_elastic_ep=False,
    )


def load_dspark_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config

    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.model_executor.models.utils import get_draft_quant_config
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        _should_share,
        get_target_lm_head,
        maybe_share_target_embed,
    )

    draft_attention_backend = _resolve_dspark_attention_backend(
        draft_model_config,
        speculative_config.attention_backend,
        vllm_config.attention_config.backend,
    )

    draft_vllm_config = replace(
        vllm_config,
        parallel_config=_get_dspark_parallel_config(
            vllm_config.parallel_config,
            speculative_config.draft_parallel_config.tensor_parallel_size,
            draft_model_config,
        ),
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=draft_attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_pp_safe_draft_load_config(get_draft_load_config(vllm_config)),
    )
    # If the target is FITQ but the draft checkpoint is a standard safetensors
    # (e.g. official FP8 /Models/dsv41-engram), do not force FITQ loader/quant on it.
    from pathlib import Path as _Path
    _dpath = _Path(str(draft_model_config.model))
    _draft_is_fitq = _dpath.is_dir() and (
        (_dpath / "model.fitq.index.json").is_file()
        or any(_dpath.glob("*.fitq"))
    )
    if not _draft_is_fitq:
        if getattr(draft_vllm_config.load_config, "load_format", None) == "fitq":
            draft_vllm_config.load_config = replace(
                draft_vllm_config.load_config, load_format="auto"
            )
        if getattr(draft_model_config, "quantization", None) in (None, "fitq"):
            _qc = getattr(draft_model_config.hf_config, "quantization_config", None)
            if isinstance(_qc, dict) and _qc.get("scale_fmt") == "ue8m0":
                draft_model_config.quantization = "deepseek_v4_fp8"
            elif isinstance(_qc, dict) and _qc.get("quant_method"):
                draft_model_config.quantization = _qc["quant_method"]
            else:
                draft_model_config.quantization = "deepseek_v4_fp8"
        draft_vllm_config.quant_config = VllmConfig.get_quantization_config(
            draft_model_config, draft_vllm_config.load_config
        )
        import gc as _gc, torch as _torch
        _gc.collect()
        _torch.cuda.empty_cache()
    else:
        # VllmConfig post-init restores the target's quant config because the target
        # config is retained for DSpark's target-layer metadata, so we must override it.
        draft_vllm_config.quant_config = get_draft_quant_config(vllm_config)

    with set_model_tag("dspark_head"):
        # Avoid wasting 632 MiB on temporary GPU lm_head + embed_tokens that are
        # immediately deleted and aliased to target_lm_head/target_embed right below.
        import torch as _torch_lm
        import vllm.models.deepseek_v41.nvidia.dspark as _dspark_mod
        _orig_plh = _dspark_mod.ParallelLMHead
        _orig_vpe = _dspark_mod.VocabParallelEmbedding
        def _meta_plh(*a, **kw):
            with _torch_lm.device("meta"):
                return _orig_plh(*a, **kw)
        def _meta_vpe(*a, **kw):
            with _torch_lm.device("meta"):
                return _orig_vpe(*a, **kw)
        _dspark_mod.ParallelLMHead = _meta_plh
        _dspark_mod.VocabParallelEmbedding = _meta_vpe
        try:
            draft_model = get_model(
                vllm_config=draft_vllm_config, model_config=draft_model_config
            )
        finally:
            _dspark_mod.ParallelLMHead = _orig_plh
            _dspark_mod.VocabParallelEmbedding = _orig_vpe

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = draft_model.model
    target_vocab_size = vllm_config.model_config.get_vocab_size()

    if draft_model_config.get_vocab_size() <= target_vocab_size:
        try:
            maybe_share_target_embed(draft_model, draft_inner, target_inner)
        except RuntimeError as _e:
            if "unavailable on this PP stage" not in str(_e):
                raise
            import json as _json, torch as _torch
            from safetensors import safe_open as _safe_open
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                VocabParallelEmbedding as _VPE,
            )
            _idx = _json.load(open(_dpath / "model.safetensors.index.json"))
            _shard = _dpath / _idx["weight_map"]["embed.weight"]
            _dev = next(draft_model.parameters()).device
            with _safe_open(str(_shard), framework="pt", device=str(_dev)) as _sf:
                _w = _sf.get_tensor("embed.weight").to(_torch.bfloat16)
            _emb = _VPE(
                num_embeddings=_w.shape[0],
                embedding_dim=_w.shape[1],
                params_dtype=_torch.bfloat16,
            ).to(_dev)
            if hasattr(_emb.weight, "weight_loader"):
                _emb.weight.weight_loader(_emb.weight, _w)
            else:
                _emb.weight.data.copy_(_w)
            del _w
            draft_inner.embed_tokens = _emb

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(draft_model, "lm_head", None)
    draft_output_vocab_size = (
        getattr(draft_model_config.hf_config, "draft_vocab_size", None)
        or draft_model_config.get_vocab_size()
    )
    if (
        target_lm_head is not None
        and draft_output_vocab_size == target_vocab_size
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
        if draft_lm_head is not None:
            del draft_model.lm_head
        draft_model.lm_head = target_lm_head

    try:
        import torch as _torch_end
        _torch_end._C._accelerator_setAllocatorSettings("expandable_segments:False")
    except Exception:
        pass
    return draft_model
