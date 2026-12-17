from __future__ import annotations

import torch
from torch import nn
from transformers.models.qwen3 import Qwen3Config

from ..layers import (
    Attention,
    MergedColumnParallelLinear,
    ParallelLMHead,
    QKVParallelLinear,
    RMSNorm,
    RotaryEmbedding,
    RowParallelLinear,
    SiluAndMul,
    VocabParallelEmbedding,
)
from ..layers.attention import AttnInputs
from ..layers.linear import get_weight_loader
from ...distributed import (
    IntermediateTensors,
    PPMissingLayer,
    get_pp_group,
    get_pp_indices,
)


def _rope_theta(config: Qwen3Config) -> float:
    params = getattr(config, "rope_parameters", None)
    if isinstance(params, dict) and params.get("rope_theta") is not None:
        return float(params["rope_theta"])
    return float(getattr(config, "rope_theta", 1_000_000))

def _parse_layer_idx(name: str) -> int | None:
    """从检查点参数名读取全局层号，非层参数返回 None。"""
    prefix = "model.layers."
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix):]
    idx = rest.split(".", 1)[0]
    try:
        return int(idx)
    except ValueError:
        return None


class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size, intermediate_size], bias=False
        )

        # gate_up_proj 已经输出本地分片，down_proj 不能再切一次输入。
        self.down_proj = RowParallelLinear(
            intermediate_size, hidden_size, bias=False, input_is_parallel=True
        )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        x = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(x))


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float,
        max_position: int = 32768,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        qkv_bias: bool = False,
        layer_id: int = 0,
    ):
        super().__init__()
        self.head_dim = head_dim or hidden_size // num_heads

        self.qkv_proj = QKVParallelLinear(
            hidden_size, self.head_dim, num_heads, num_kv_heads, bias=qkv_bias
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # 构造时传全局 Q 宽度。实际输入已按头切分。
        self.o_proj = RowParallelLinear(
            self.qkv_proj.num_heads_total * self.head_dim,
            hidden_size,
            input_is_parallel=True,
        )
        self.rotary_emb = RotaryEmbedding(
            self.head_dim, self.head_dim, max_position, rope_theta
        )

        self.attn = Attention(
            self.num_heads, self.head_dim, self.num_kv_heads, layer_id=layer_id
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, attn: AttnInputs):
        qkv = self.qkv_proj(hidden_states)
        q, k, v = self._split_norm_rope(positions, qkv)
        return self.o_proj(self.attn(q, k, v, attn))

    def _split_norm_rope(self, positions, qkv):
        """按本地头数拆分 QKV，再对 Q、K 做归一化和旋转。"""
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q, _ = self.q_norm(q)
        k, _ = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config, layer_id: int = 0):
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rope_theta=_rope_theta(config),
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=getattr(config, "head_dim", None),
            layer_id=layer_id,
        )
        self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual: torch.Tensor | None, attn: AttnInputs):
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, attn)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        pp = get_pp_group()
        self.start_layer, self.end_layer = get_pp_indices(
            config.num_hidden_layers, pp.group_rank, pp.size
        )

        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size)
            if pp.is_first_rank
            else PPMissingLayer()
        )
        # KV 池只分配本 stage 的层，layer_id 要从 0 开始。
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(config, layer_id=local_i)
                for local_i in range(self.end_layer - self.start_layer)
            ]
        )
        self.norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if pp.is_last_rank
            else PPMissingLayer()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn: AttnInputs,
        intermediate_tensors: IntermediateTensors | None = None,
    ):
        if intermediate_tensors is None:
            h, residual = self.embed_tokens(input_ids), None
        else:
            h = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        for layer in self.layers:
            h, residual = layer(positions, h, residual, attn)
        if get_pp_group().is_last_rank:
            return self.norm(h, residual)[0]
        # 跨 stage 时残差也要一起传，下一层归一化还会用到。
        return IntermediateTensors(hidden_states=h, residual=residual)


class Qwen3ForCausalLM(nn.Module):

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = (
            ParallelLMHead(config.hidden_size, config.vocab_size, bias=False)
            if get_pp_group().is_last_rank
            else PPMissingLayer()
        )

    def forward(self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn: AttnInputs,
        intermediate_tensors: IntermediateTensors | None = None
    ) -> torch.Tensor | IntermediateTensors:

        return self.model(input_ids, positions, attn, intermediate_tensors)

    def compute_logits(self, hidden_states):
        """ 计算全量的 logits """
        return self.lm_head(hidden_states)

    def argmax(self, hidden_states):
        """贪心路径，直接计算全局 argmax token id 避免对全量 logits 进行 all-gather"""
        return self.lm_head.argmax(hidden_states)

    def load_weights(self, weights):
        """只加载本 PP 阶段的参数，具体分片交给各层的 weight_loader。"""

        # gate 在前、up 在后，顺序必须和融合激活算子一致。
        stacked = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params = dict(self.named_parameters())
        loaded = set()
        skipped = []

        for name, w in weights:
            layer_idx = _parse_layer_idx(name)
            if layer_idx is not None:
                if not (self.model.start_layer <= layer_idx < self.model.end_layer):
                    continue
                # 检查点用全局层号，本地 ModuleList 从 0 开始编号。
                name = name.replace(
                    f"model.layers.{layer_idx}.",
                    f"model.layers.{layer_idx - self.model.start_layer}.",
                    1,
                )

            for param_name, weight_name, shard_id in stacked:
                if weight_name not in name:
                    continue
                our = name.replace(weight_name, param_name)
                if our in params:
                    params[our].weight_loader(params[our], w, shard_id)
                    loaded.add(our)
                else:
                    skipped.append(name)
                break
            else:
                if name in params:
                    get_weight_loader(params[name])(params[name], w)
                    loaded.add(name)
                else:
                    skipped.append(name)

        unloaded = set(params) - loaded
        if "lm_head.weight" in unloaded and "model.embed_tokens.weight" in loaded:
            # 词嵌入的第 0 行用于占位，绑定到输出头时跳过。
            embed = params["model.embed_tokens.weight"].data
            params["lm_head.weight"].data.copy_(embed[1:])
            loaded.add("lm_head.weight")
            unloaded.discard("lm_head.weight")

        if unloaded:
            print(f"[WARN] {len(unloaded)} params NOT loaded: {sorted(unloaded)[:10]}...")
        if skipped:
            print(f"[INFO] {len(skipped)} HF weights skipped (not in model): {skipped[:5]}...")
