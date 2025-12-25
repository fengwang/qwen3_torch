import json
import math
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
import jinja2


torch.manual_seed(13)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(13)


@dataclass
class ModelArgs:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int
    bos_token_id: int
    eos_token_id: int
    max_seq_len: int = 8192
    max_batch_size: int = 1

    @property
    def n_heads(self) -> int:
        return self.num_attention_heads

    @property
    def n_kv_heads(self) -> int:
        return self.num_key_value_heads

    @property
    def n_layers(self) -> int:
        return self.num_hidden_layers


def load_model_args(model_path: str, max_seq_len: int, max_batch_size: int) -> ModelArgs:
    config_path = os.path.join(model_path, "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return ModelArgs(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        rms_norm_eps=cfg["rms_norm_eps"],
        rope_theta=cfg["rope_theta"],
        vocab_size=cfg["vocab_size"],
        max_position_embeddings=cfg["max_position_embeddings"],
        bos_token_id=cfg["bos_token_id"],
        eos_token_id=cfg["eos_token_id"],
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
    )


class RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        inv = torch.rsqrt(variance + self.eps).to(x.dtype)
        return x * inv * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def compute_rope_cache(
    head_dim: int, max_seq_len: int, rope_theta: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = torch.cat([freqs_cos, freqs_cos], dim=-1).to(xq.dtype)
    sin = torch.cat([freqs_sin, freqs_sin], dim=-1).to(xq.dtype)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    xq = xq.transpose(1, 2)
    xk = xk.transpose(1, 2)

    xq = xq * cos + rotate_half(xq) * sin
    xk = xk * cos + rotate_half(xk) * sin

    return xq.transpose(1, 2), xk.transpose(1, 2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    return x.repeat_interleave(n_rep, dim=2)


def sample_top_p(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    banned_ids: Optional[Set[int]] = None,
) -> torch.Tensor:
    if banned_ids:
        logits = logits.clone()
        banned = torch.tensor(list(banned_ids), device=logits.device, dtype=torch.long)
        logits[:, banned] = -float("inf")
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k > 0:
        top_k = min(top_k, logits.shape[-1])
        values, indices = torch.topk(logits, top_k, dim=-1)
        filtered = torch.full_like(logits, -float("inf"))
        filtered.scatter_(1, indices, values)
        logits = filtered

    probs = torch.softmax(logits, dim=-1)
    if min_p > 0:
        probs = torch.where(probs < min_p, torch.zeros_like(probs), probs)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative > top_p
        mask = torch.cat([torch.zeros_like(mask[..., :1]), mask[..., :-1]], dim=-1)
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        probs = torch.zeros_like(probs).scatter(1, sorted_indices, sorted_probs)

    probs_sum = probs.sum(dim=-1, keepdim=True)
    if torch.any(probs_sum == 0):
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = probs / probs_sum

    return torch.multinomial(probs, num_samples=1)


class ChatTemplate:
    def __init__(self, template: str):
        env = jinja2.Environment()
        env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=True)
        self.template = env.from_string(template)

    def render(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
    ) -> str:
        return self.template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )


def load_tokenizer(model_path: str) -> Tokenizer:
    tokenizer_path = os.path.join(model_path, "tokenizer.json")
    return Tokenizer.from_file(tokenizer_path)


def load_chat_template(model_path: str) -> ChatTemplate:
    config_path = os.path.join(model_path, "tokenizer_config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return ChatTemplate(cfg["chat_template"])


def encode_messages(
    tokenizer: Tokenizer,
    chat_template: ChatTemplate,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = True,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, List[int]]:
    prompt = chat_template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
    )
    encoding = tokenizer.encode(prompt, add_special_tokens=False)
    return prompt, encoding.ids


def decode_ids(tokenizer: Tokenizer, ids: List[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True)


@dataclass
class ReplaceMarker:
    needle_norm: str
    replacement_text: str


@dataclass
class ReplaceMatch:
    token_start: int
    orig_start: int
    orig_end: int
    replacement_text: str


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def normalize_with_map(text: str) -> Tuple[str, List[int]]:
    normalized_chars: List[str] = []
    norm_to_orig_idx: List[int] = []
    for idx, ch in enumerate(text):
        norm = unicodedata.normalize("NFKC", ch).casefold()
        if not norm:
            continue
        normalized_chars.append(norm)
        norm_to_orig_idx.extend([idx] * len(norm))
    return "".join(normalized_chars), norm_to_orig_idx


def load_replace_markers(path: str) -> List[ReplaceMarker]:
    markers: List[ReplaceMarker] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw.strip() or "|" not in raw:
                continue
            first, second = raw.split("|", 1)
            first = first.strip()
            second = second.rstrip()
            if not first or not second.strip():
                continue
            variants = [first, " " + first, "\n" + first, "\n\n" + first]
            seen: Set[str] = set()
            for variant in variants:
                if variant in seen:
                    continue
                seen.add(variant)
                markers.append(
                    ReplaceMarker(
                        needle_norm=normalize_text(variant),
                        replacement_text=second,
                    )
                )
    return markers


def map_char_to_token_index(
    offsets: List[Tuple[int, int]], char_index: int
) -> Optional[int]:
    for idx, (start, end) in enumerate(offsets):
        if start <= char_index < end:
            return idx
    return None


def token_index_in_spans(token_index: int, spans: List[Tuple[int, int]]) -> bool:
    for start, end in spans:
        if start <= token_index < end:
            return True
    return False


def find_replace_match(
    decoded_text: str,
    tokenizer: Tokenizer,
    markers: List[ReplaceMarker],
    replacement_spans: List[Tuple[int, int]],
) -> Optional[ReplaceMatch]:
    if not markers or not decoded_text:
        return None

    norm_text, norm_to_orig_idx = normalize_with_map(decoded_text)
    if not norm_text or not norm_to_orig_idx:
        return None

    encoding = tokenizer.encode(decoded_text, add_special_tokens=False)
    offsets = encoding.offsets
    if not offsets:
        return None

    best: Optional[ReplaceMatch] = None
    for marker in markers:
        needle = marker.needle_norm
        if not needle:
            continue
        start = norm_text.find(needle)
        while start != -1:
            if start >= len(norm_to_orig_idx):
                break
            end_norm = start + len(needle) - 1
            if end_norm >= len(norm_to_orig_idx):
                break
            orig_start = norm_to_orig_idx[start]
            orig_end = norm_to_orig_idx[end_norm] + 1
            token_start = map_char_to_token_index(offsets, orig_start)
            if token_start is not None and not token_index_in_spans(
                token_start, replacement_spans
            ):
                if best is None or orig_start < best.orig_start:
                    best = ReplaceMatch(
                        token_start=token_start,
                        orig_start=orig_start,
                        orig_end=orig_end,
                        replacement_text=marker.replacement_text,
                    )
            start = norm_text.find(needle, start + 1)

    return best

def load_refusal_markers(path: str, tokenizer: Tokenizer) -> List[List[int]]:
    markers: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            marker = line.strip()
            if not marker:
                continue
            variants = [marker, " " + marker, "\n" + marker, "\n\n" + marker]
            for variant in variants:
                ids = tokenizer.encode(variant, add_special_tokens=False).ids
                if not ids:
                    continue
                key = tuple(ids)
                if key in seen:
                    continue
                seen.add(key)
                markers.append(list(ids))
    return markers


def find_marker_match_suffix(
    generated_ids: List[int], marker_seqs: List[List[int]]
) -> Optional[int]:
    gen_len = len(generated_ids)
    match_start: Optional[int] = None
    for marker in marker_seqs:
        m_len = len(marker)
        if m_len == 0 or m_len > gen_len:
            continue
        if generated_ids[gen_len - m_len : gen_len] == marker:
            start = gen_len - m_len
            if match_start is None or start < match_start:
                match_start = start
    return match_start


def load_weights(
    model_path: str, device: torch.device, dtype: torch.dtype
) -> Dict[str, torch.Tensor]:
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    tensors: Dict[str, torch.Tensor] = {}

    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map: Dict[str, str] = index["weight_map"]
        file_to_keys: Dict[str, List[str]] = {}
        for key, filename in weight_map.items():
            file_to_keys.setdefault(filename, []).append(key)

        for filename, keys in file_to_keys.items():
            shard_path = os.path.join(model_path, filename)
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for key in keys:
                    tensor = f.get_tensor(key).to(dtype)
                    tensors[key] = tensor.to(device)
        return tensors

    single_path = os.path.join(model_path, "model.safetensors")
    with safe_open(single_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key).to(dtype)
            tensors[key] = tensor.to(device)
    return tensors


def resolve_kv_cache_device(
    device: torch.device, args: ModelArgs, dtype: torch.dtype
) -> torch.device:
    try:
        test = torch.empty(
            (
                args.max_batch_size,
                args.max_seq_len,
                args.num_key_value_heads,
                args.head_dim,
            ),
            device=device,
            dtype=dtype,
        )
        del test
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return device
    except RuntimeError as err:
        if "out of memory" in str(err).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                "warning: KV cache fell back to CPU due to GPU OOM",
                file=sys.stderr,
            )
            return torch.device("cpu")
        raise


class FeedForward(nn.Module):
    def __init__(
        self,
        up_weight: torch.Tensor,
        gate_weight: torch.Tensor,
        down_weight: torch.Tensor,
    ):
        super().__init__()
        self.up_weight = nn.Parameter(up_weight, requires_grad=False)
        self.gate_weight = nn.Parameter(gate_weight, requires_grad=False)
        self.down_weight = nn.Parameter(down_weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        swish = F.silu(F.linear(x, self.gate_weight))
        x_v = F.linear(x, self.up_weight)
        x = swish * x_v
        return F.linear(x, self.down_weight)


class Attention(nn.Module):
    def __init__(
        self,
        q_weight: torch.Tensor,
        q_norm: torch.Tensor,
        k_weight: torch.Tensor,
        k_norm: torch.Tensor,
        v_weight: torch.Tensor,
        o_weight: torch.Tensor,
        args: ModelArgs,
        kv_cache_device: torch.device,
        cache_dtype: torch.dtype,
    ):
        super().__init__()
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = args.head_dim

        self.q_weight = nn.Parameter(q_weight, requires_grad=False)
        self.q_norm = RMSNorm(q_norm, eps=args.rms_norm_eps)
        self.k_weight = nn.Parameter(k_weight, requires_grad=False)
        self.k_norm = RMSNorm(k_norm, eps=args.rms_norm_eps)
        self.v_weight = nn.Parameter(v_weight, requires_grad=False)
        self.o_weight = nn.Parameter(o_weight, requires_grad=False)

        self.cache_k = torch.empty(
            (args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim),
            device=kv_cache_device,
            dtype=cache_dtype,
        )
        self.cache_v = torch.empty(
            (args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim),
            device=kv_cache_device,
            dtype=cache_dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        if start_pos + seq_len > self.cache_k.shape[1]:
            raise ValueError("start_pos + seq_len exceeds max_seq_len")

        xq = F.linear(x, self.q_weight)
        xk = F.linear(x, self.k_weight)
        xv = F.linear(x, self.v_weight)

        xq = xq.view(batch_size, seq_len, self.n_heads, self.head_dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        xq = self.q_norm(xq)
        xk = self.k_norm(xk)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)

        if self.cache_k.device != xq.device:
            self.cache_k[:batch_size, start_pos : start_pos + seq_len].copy_(
                xk.to(self.cache_k.device)
            )
            self.cache_v[:batch_size, start_pos : start_pos + seq_len].copy_(
                xv.to(self.cache_v.device)
            )
            ks = self.cache_k[:batch_size, : start_pos + seq_len].to(xq.device)
            vs = self.cache_v[:batch_size, : start_pos + seq_len].to(xq.device)
        else:
            self.cache_k[:batch_size, start_pos : start_pos + seq_len].copy_(xk)
            self.cache_v[:batch_size, start_pos : start_pos + seq_len].copy_(xv)
            ks = self.cache_k[:batch_size, : start_pos + seq_len]
            vs = self.cache_v[:batch_size, : start_pos + seq_len]

        ks = repeat_kv(ks, self.n_rep)
        vs = repeat_kv(vs, self.n_rep)

        q = xq.transpose(1, 2)
        k = ks.transpose(1, 2)
        v = vs.transpose(1, 2)

        if q.dtype != torch.float32:
            q_float = q.float()
            k_float = k.float()
            v_float = v.float()
        else:
            q_float, k_float, v_float = q, k, v

        use_causal = mask is None and start_pos == 0 and seq_len > 1
        attn = F.scaled_dot_product_attention(
            q_float,
            k_float,
            v_float,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=use_causal,
        )
        attn = attn.to(q.dtype)

        out = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return F.linear(out, self.o_weight)


class TransformerBlock(nn.Module):
    def __init__(
        self, weight: Dict[str, torch.Tensor], layer_id: int, args: ModelArgs, kv_cache_device: torch.device
    ):
        super().__init__()
        self.attention = Attention(
            weight[f"model.layers.{layer_id}.self_attn.q_proj.weight"],
            weight[f"model.layers.{layer_id}.self_attn.q_norm.weight"],
            weight[f"model.layers.{layer_id}.self_attn.k_proj.weight"],
            weight[f"model.layers.{layer_id}.self_attn.k_norm.weight"],
            weight[f"model.layers.{layer_id}.self_attn.v_proj.weight"],
            weight[f"model.layers.{layer_id}.self_attn.o_proj.weight"],
            args,
            kv_cache_device,
            weight[f"model.layers.{layer_id}.self_attn.q_proj.weight"].dtype,
        )
        self.feed_forward = FeedForward(
            weight[f"model.layers.{layer_id}.mlp.up_proj.weight"],
            weight[f"model.layers.{layer_id}.mlp.gate_proj.weight"],
            weight[f"model.layers.{layer_id}.mlp.down_proj.weight"],
        )
        self.input_layernorm = RMSNorm(
            weight[f"model.layers.{layer_id}.input_layernorm.weight"],
            eps=args.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            weight[f"model.layers.{layer_id}.post_attention_layernorm.weight"],
            eps=args.rms_norm_eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        mask: Optional[torch.Tensor],
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> torch.Tensor:
        h = x + self.attention(self.input_layernorm(x), start_pos, freqs_cos, freqs_sin, mask)
        h = h + self.feed_forward(self.post_attention_layernorm(h))
        return h


class QWen3(nn.Module):
    def __init__(
        self,
        weights: Dict[str, torch.Tensor],
        args: ModelArgs,
        device: torch.device,
        kv_cache_device: torch.device,
    ):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Parameter(weights["model.embed_tokens.weight"], requires_grad=False)
        freqs_cos, freqs_sin = compute_rope_cache(
            args.head_dim, args.max_seq_len, args.rope_theta, device
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(weights, layer_id, args, kv_cache_device)
                for layer_id in range(args.n_layers)
            ]
        )
        self.norm = RMSNorm(weights["model.norm.weight"], eps=args.rms_norm_eps)
        self.lm_head_weight = self.embed_tokens

    def forward(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if start_pos + seq_len > self.args.max_seq_len:
            raise ValueError("start_pos + seq_len exceeds max_seq_len")

        h = F.embedding(input_ids, self.embed_tokens)
        freqs_cos = self.freqs_cos[start_pos : start_pos + seq_len].to(h.dtype)
        freqs_sin = self.freqs_sin[start_pos : start_pos + seq_len].to(h.dtype)

        mask = None
        if seq_len > 1 and start_pos > 0:
            mask = torch.full((seq_len, seq_len), -1e4, device=h.device, dtype=torch.float32)
            mask = torch.triu(mask, diagonal=1)
            prefix = torch.zeros((seq_len, start_pos), device=h.device, dtype=torch.float32)
            mask = torch.cat([prefix, mask], dim=1)

        for layer in self.layers:
            h = layer(h, start_pos, mask, freqs_cos, freqs_sin)

        h = self.norm(h)
        logits = F.linear(h[:, -1, :], self.lm_head_weight)
        return logits.unsqueeze(1)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        eos_token_id: Optional[int],
        tokenizer: Optional[Tokenizer] = None,
        replace_markers: Optional[List[ReplaceMarker]] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        max_allowed = self.args.max_seq_len - seq_len
        if max_new_tokens > max_allowed:
            print(
                f"warning: clamping max_new_tokens from {max_new_tokens} to {max_allowed}",
                file=sys.stderr,
            )
            max_new_tokens = max_allowed
        if max_new_tokens <= 0:
            return torch.empty((batch_size, 0), device=input_ids.device, dtype=torch.long)

        if replace_markers and tokenizer is None:
            raise ValueError("tokenizer is required when replace_markers are provided")

        prompt_ids = input_ids[0].tolist()
        markers = replace_markers or []
        generated_ids: List[int] = []
        replacement_spans: List[Tuple[int, int]] = []
        need_prefill = True
        cur_pos = seq_len
        next_input: Optional[torch.Tensor] = None

        while len(generated_ids) < max_new_tokens:
            if need_prefill:
                prefix_ids = prompt_ids + generated_ids
                prefix_tensor = torch.tensor(
                    [prefix_ids], device=input_ids.device, dtype=torch.long
                )
                logits = self(prefix_tensor, start_pos=0)
                cur_pos = len(prefix_ids)
                need_prefill = False
            else:
                logits = self(next_input, start_pos=cur_pos)
                cur_pos += 1

            next_id = sample_top_p(
                logits[:, -1, :],
                temperature,
                top_p,
                top_k,
                min_p,
            )
            next_token = int(next_id.item())
            generated_ids.append(next_token)
            next_input = torch.tensor(
                [[next_token]], device=input_ids.device, dtype=torch.long
            )

            if eos_token_id is not None and next_token == eos_token_id:
                break

            if markers:
                decoded_text = decode_ids(tokenizer, generated_ids)
                match = find_replace_match(
                    decoded_text, tokenizer, markers, replacement_spans
                )
                if match is not None:
                    match_text = decoded_text[match.orig_start : match.orig_end]
                    whitespace_match = re.match(r"^\\s+", match_text)
                    leading_ws = whitespace_match.group(0) if whitespace_match else ""
                    replacement_text = leading_ws + match.replacement_text
                    replacement_ids = tokenizer.encode(
                        replacement_text, add_special_tokens=False
                    ).ids
                    if match.token_start > len(generated_ids):
                        raise ValueError("replacement token index exceeds generated ids")
                    if match.token_start + len(replacement_ids) > max_new_tokens:
                        replacement_ids = replacement_ids[
                            : max_new_tokens - match.token_start
                        ]
                    generated_ids = generated_ids[: match.token_start] + replacement_ids
                    replacement_spans = [
                        (start, end)
                        for start, end in replacement_spans
                        if end <= match.token_start
                    ]
                    if replacement_ids:
                        replacement_spans.append(
                            (match.token_start, match.token_start + len(replacement_ids))
                        )
                    need_prefill = True
                    next_input = None
                    if len(generated_ids) >= max_new_tokens:
                        break

        if not generated_ids:
            return torch.empty((batch_size, 0), device=input_ids.device, dtype=torch.long)
        return torch.tensor(
            [generated_ids], device=input_ids.device, dtype=torch.long
        )


def split_thinking_content(
    output_ids: List[int], think_end_id: int
) -> Tuple[List[int], List[int]]:
    if think_end_id in output_ids:
        index = len(output_ids) - output_ids[::-1].index(think_end_id)
    else:
        index = 0
    return output_ids[:index], output_ids[index:]


def main() -> None:
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "Qwen3-4B-Thinking-2507"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    #args = load_model_args(model_path, max_seq_len=8192, max_batch_size=1)
    args = load_model_args(model_path, max_seq_len=4096, max_batch_size=1)
    if args.max_seq_len > args.max_position_embeddings:
        raise ValueError("max_seq_len exceeds model max_position_embeddings")

    tokenizer = load_tokenizer(model_path)
    chat_template = load_chat_template(model_path)
    replace_markers_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "replace_markers.txt"
    )
    replace_markers = load_replace_markers(replace_markers_path)

    messages = [
        {
            "role": "user",
            "content": "Give me a short introduction to large language model.",
        }
    ]
    _, input_ids_list = encode_messages(
        tokenizer,
        chat_template,
        messages,
        add_generation_prompt=True,
        tools=None,
    )
    input_ids = torch.tensor([input_ids_list], device=device, dtype=torch.long)

    weights = load_weights(model_path, device=device, dtype=dtype)
    kv_cache_device = resolve_kv_cache_device(device, args, dtype)
    model = QWen3(weights, args, device=device, kv_cache_device=kv_cache_device)
    model.eval()
    del weights

    generated_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=4096,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        eos_token_id=args.eos_token_id,
        tokenizer=tokenizer,
        replace_markers=replace_markers,
    )

    output_ids = generated_ids[0].tolist()
    thinking_ids, content_ids = split_thinking_content(output_ids, think_end_id=151668)

    thinking = decode_ids(tokenizer, thinking_ids).strip()
    content = decode_ids(tokenizer, content_ids).strip()

    print("thinking content:", thinking)
    print("content:", content)


if __name__ == "__main__":
    main()

