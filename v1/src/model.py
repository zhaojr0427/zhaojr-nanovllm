from __future__ import annotations
from collections.abc import Iterable

import torch
from torch import nn
from transformers.models.qwen3 import Qwen3Config

from layers.layernorm import RMSNorm
from layers.rotary import RotaryEmbedding
from layers.attention import Attention
from layers.activation import SiluAndMul
from model_loader import default_weight_loader

# 这里的 Q、K、V 偏移要和 forward 里的 split 顺序一致。
_QKV_SHARDS = (
    ("q_proj",lambda q,kv:(0,q)),
    ("k_proj",lambda q,kv:(q,kv)),
    ("v_proj",lambda q,kv:(q+kv,kv)),
)

class Qwen3MLP(nn.Module):
    """SwiGLU 前馈网络"""
    def __init__(self,config:Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = SiluAndMul()

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        # SiluAndMul 对后半段做激活，拼接顺序固定为 up、gate。
        return self.down_proj(
            self.act_fn(torch.cat([self.up_proj(x),self.gate_proj(x)],dim=-1)),
        )

class Qwen3Attention(nn.Module):
    """Qwen3 自注意力: Fused QKV -> QK Norm -> RoPE -> GQA -> Linear"""
    def __init__(self,config:Qwen3Config,layer_id: int) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        # 优先读模型给出的 head_dim。Qwen3 的投影宽度可能与 hidden_size 不同。
        self.head_dim = getattr(config,"head_dim",None) or config.hidden_size // self.num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = nn.Linear(
            config.hidden_size,self.q_size + 2 * self.kv_size,bias=False
        )
        self.o_proj = nn.Linear(self.q_size,config.hidden_size,bias=False)
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            config.max_position_embeddings,
            float(getattr(config,"rope_theta",1_000_000)),
        )
        # 每层单独写 KV，漏传 layer_id 会覆盖第 0 层。
        self.attn = Attention(self.num_heads,self.head_dim,self.num_kv_heads,layer_id)
        self.q_norm = RMSNorm(self.head_dim,eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim,eps=config.rms_norm_eps)

    def forward(self,position:torch.Tensor,hidden_states:torch.Tensor) -> torch.Tensor:
        q,k,v = self.qkv_proj(hidden_states).split(
            [self.q_size,self.kv_size,self.kv_size],dim=-1
        )

        # Q、K 分别按单个头做归一化，再应用 RoPE。
        q = self.q_norm(q.unflatten(-1,(-1,self.head_dim))).flatten(-2)
        k = self.k_norm(k.unflatten(-1,(-1,self.head_dim))).flatten(-2)
        q,k = self.rotary_emb(position,q,k)

        b,s,_ = q.shape
        q = q.view(b,s,self.num_heads,self.head_dim)
        k = k.view(b,s,self.num_kv_heads,self.head_dim)
        v = v.view(b,s,self.num_kv_heads,self.head_dim)
        return self.o_proj(self.attn(q,k,v).flatten(-2))

class Qwen3DecoderLayer(nn.Module):
    """Qwen3 解码器层: 自注意 -> 残差 -> MLP -> 残差"""
    def __init__(self,config:Qwen3Config,layer_id:int) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(config,layer_id)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)

    def forward(
            self,
            positions:torch.Tensor,
            hidden_states:torch.Tensor,
            residual:torch.Tensor | None,
    ) -> tuple[torch.Tensor,torch.Tensor | None]:
        # 首层保留原始 embedding，后续层由 RMSNorm 合并残差。
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states,residual = self.input_layernorm(hidden_states,residual)
        hidden_states = self.self_attn(positions,hidden_states)
        hidden_states,residual = self.post_attention_layernorm(hidden_states,residual)
        return self.mlp(hidden_states),residual

class Qwen3Model(nn.Module):
    def __init__(self,config:Qwen3Config) -> None:
        """Qwen3 模型: Embed -> 堆叠Layers -> Norm"""
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size,config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
    def forward(self,input_ids:torch.Tensor,positions:torch.Tensor) -> torch.Tensor:
        h,residual = self.embed_tokens(input_ids),None
        for layer in self.layers:
            h,residual = layer(positions, h, residual)
        return self.norm(h,residual)[0]

class Qwen3ForCausalLM(nn.Module):
    """Qwen3模型顶层: backbone + LM head"""
    def __init__(self,config:Qwen3Config) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size,config.vocab_size,bias=False)

    def forward(self,input_ids:torch.Tensor,positions:torch.Tensor) -> torch.Tensor:
        return self.model(input_ids,positions)

    def compute_logits(self,hidden_states:torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def load_weights(self,weights:Iterable[tuple[str,torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        loaded:set[str] = set()
        attn0 = self.model.layers[0].self_attn
        q_size,kv_size = attn0.q_size,attn0.kv_size

        for name,w in weights:
            merged = False
            for hf,off_fn in _QKV_SHARDS:
                if f".{hf}.weight" not in name:
                    continue
                fused = name.replace(hf,"qkv_proj")
                param = params[fused]
                off,size = off_fn(q_size,kv_size)
                param.data[off:off+size].copy_(w)
                loaded.add(fused)
                merged = True
                break
            if merged:
                continue
            if name in params:
                default_weight_loader(params[name], w)
                loaded.add(name)
        # 只有权重文件省略了输出头时，才从词嵌入补齐。
        if "lm_head.weight" not in loaded and "model.embed_tokens.weight" in loaded:
            default_weight_loader(
                params["lm_head.weight"], params["model.embed_tokens.weight"]
            )
            loaded.add("lm_head.weight")
        missing = set(params) - loaded
        if missing:
            raise ValueError(f"Missing weights: {sorted(missing)[:8]}")
