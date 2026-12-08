# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/85bd4012d6f172fa31d0a15dc05e13f6c7e5a532/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_super.py

"""Nemotron Super LoRA with native MLM configuration and packed SQuAD data."""

import torch

from megatron.bridge import AutoBridge
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRA
from megatron.training.recipes.sft import _sft_common


def nemotron_3_super_peft_16gpu_h100_bf16_config(
    *, hf_path: str | None = None, revision: str | None = None, trust_remote_code: bool = False
) -> PretrainConfigContainer:
    """Return Nemotron Super's 16-H100 LoRA recipe with packed SQuAD.

    Set ``checkpoint.pretrained_checkpoint`` to the imported torch_dist base
    checkpoint before training. Use the text forward step explicitly with
    ``--forward-step megatron.training.forward_steps.llm_step:forward_step``.
    The language model uses TP8/EP16/ETP1 with sequence parallelism and two MTP
    prediction depths sharing one block. Only rank-32 LoRA adapters train.

    Launch with the same process environment as the Bridge recipe:
    NCCL_GRAPH_REGISTER=0, NCCL_NVLS_ENABLE=0,
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
    TORCH_NCCL_AVOID_RECORD_STREAMS=1, TORCH_NCCL_HIGH_PRIORITY=1,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0.

    Args:
        hf_path: Hugging Face model ID or local checkpoint snapshot. Defaults
            to nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16.
        revision: Optional source revision for model configuration.
        trust_remote_code: Whether to allow the checkpoint's custom Python code.

    Returns:
        An editable, unfinalized MLM configuration. Data preparation and base
        weight loading happen at runtime, not when constructing the recipe.
    """
    cfg = _sft_common()
    source = hf_path or "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
    cfg.model = AutoBridge.from_hf_pretrained(
        source, revision=revision, trust_remote_code=trust_remote_code
    ).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.max_seq_length_per_sample = 2048
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 1
    transformer.pipeline_dtype = torch.bfloat16
    transformer.virtual_pipeline_model_parallel_size = None
    transformer.context_parallel_size = 1
    transformer.sequence_parallel = True
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 16
    transformer.pipeline_model_parallel_layout = None
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.gradient_accumulation_fusion = True
    transformer.init_method_std = 0.014
    transformer.use_fused_weighted_squared_relu = True
    transformer.calculate_per_token_loss = True
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_shared_expert_overlap = False
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.cuda_graph_impl = "none"
    transformer.cuda_graph_scope = []
    transformer.mtp_num_layers = 2
    transformer.mtp_loss_scaling_factor = 0.3
    transformer.mtp_use_repeated_layer = True
    cfg.rng.te_rng_tracker = True
    cfg.rng.seed = 1234

    cfg.peft = LoRA(
        target_modules=[
            "linear_qkv",
            "linear_proj",
            "linear_fc1",
            "linear_fc2",
            "in_proj",
            "out_proj",
        ],
        dim=32,
        alpha=32,
        dropout=0.0,
        dropout_position="pre",
        lora_A_init_method="xavier",
        lora_B_init_method="zero",
    )
    cfg.train.global_batch_size = 16
    cfg.optimizer.bf16 = True
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.start_weight_decay = 0.1
    cfg.scheduler.end_weight_decay = 0.1
    cfg.scheduler.lr_decay_style = "cosine"
    cfg.tokenizer.tokenizer_model = hf_path or "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    cfg.tokenizer.trust_remote_code = trust_remote_code
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_format = "torch_dist"
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.async_save = True
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.logger.log_interval = 10
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    return cfg
