"""通用 HF 因果 LM 文本编码器：不写逐模型分支。

设计目标：
    任何能被 transformers 加载的文本主干（Qwen3.5、Gemma3、Gemma4、Llama…），
    只要给出模型目录和投影适配器，就能当作 MOSS 的文本编码器用。

输入：
    model_dir：本地目录，含 `config.json` 与权重（safetensors / bin）。
    adapter_path：`potatoforge_moss_encoder_projection_v1` 适配器。
输出：
    `[T, 4096]` 条件张量，逐 token 对应，token 0 为 teacher 的 sink。

做法分三层：
    1. `AutoTokenizer` 只负责把文本切成 ids，不做任何模型特有处理；
    2. `AutoModel` / `AutoModelForCausalLM` / `AutoModelForImageTextToText`
       依次降级加载，删掉 lm_head / vision 等头，只留文本主干；
    3. 主干前向一次拿全部 `hidden_states`，按适配器里的 `taps` 顺序拼接，
       再交给 `adapter.project_features` 做标准化 + 线性 + sink 替换。

预期行为：
    taps 用 transformers 口径（`0` 是 embedding，`-1` 是 final norm 之后）。
    任一 tap 越界、拼接宽度与适配器不符、输出含非有限值，都在返回前抛错。
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from .adapter import load_adapter, project_features

# 删掉这些头之后只剩文本主干；顺序无关，存在就删喵
_HEAD_ATTRS = (
    "lm_head",
    "visual",
    "vision_tower",
    "multi_modal_projector",
    "audio_tower",
)

# 加载器按顺序降级：因果 LM 优先（键名前缀与权重一致），VLM 次之，裸主干最后喵
_LOADERS = ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel")

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# 训练时学生与教师都在这个模板上对齐（`moss_small_encoder/tokenizer.py` 同一条），
# 推理侧必须原样套上，否则句首上下文缺失、短提示词会整条投影崩掉喵。
MOSS_TEMPLATE = "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def _forced_helpers():
    """从仓库里取 forced 对齐实现；找不到就返回 None，退回学生自身网格喵。

    输入：无。
    输出：`(build_alignment, align_hidden_sequence)` 或 None。
    预期：只 import，不改任何全局状态；缺文件或依赖时安静失败喵。
    """
    src = Path(__file__).resolve().parents[2] / "src"
    if not (src / "moss_small_encoder" / "train" / "cross_alignment.py").is_file():
        return None
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        from moss_small_encoder.train.cross_alignment import (
            align_hidden_sequence,
            build_alignment,
        )
    except Exception:  # noqa: BLE001 - 缺依赖时退回学生网格
        return None
    return build_alignment, align_hidden_sequence


def resolve_taps(taps: Sequence[int], num_hidden_states: int) -> list[int]:
    """把 transformers 口径的 taps 换成非负下标。

    输入：
        taps：`0` 表示 embedding，`-1` 表示 final norm 之后，其余为第 k 个 block 输出。
        num_hidden_states：主干返回的 `hidden_states` 元组长度（层数 + 1）。
    输出：
        非负下标列表，顺序与输入一致（顺序决定特征拼接顺序，不能重排）。
    预期行为：
        下标落在 `0 .. num_hidden_states-1`，越界立即抛 ValueError。
    """
    if num_hidden_states <= 0:
        raise ValueError("hidden_states 长度必须为正喵")
    num_layers = num_hidden_states - 1
    result: list[int] = []
    for tap in taps:
        index = num_layers + 1 + int(tap) if int(tap) < 0 else int(tap)
        if index < 0 or index >= num_hidden_states:
            raise ValueError(
                f"tap {tap} 超出 {num_layers} 层模型的 hidden_states 范围喵"
            )
        result.append(index)
    if not result:
        raise ValueError("taps 不能为空喵")
    return result


def _pick_dtype(name: str) -> torch.dtype:
    """把字符串 dtype 换成 torch dtype，未知值回落到 bfloat16喵。"""
    return _DTYPES.get(str(name).lower(), torch.bfloat16)


def _strip_heads(model: torch.nn.Module) -> None:
    """就地删掉输出头与视觉塔，只保留文本主干喵。"""
    for attr in _HEAD_ATTRS:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, attr):
            delattr(inner, attr)
        if hasattr(model, attr):
            delattr(model, attr)


def _text_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """从任意 HF 模型里挖出纯文本主干（含 `layers` 的那一层）喵。

    输入：已加载的 transformers 模型。
    输出：主干模块。
    预期行为：优先 `model.language_model`，其次 `language_model`，再 `model`，
        最后才用模型本身；任何一个带 `layers` 就直接返回。
    """
    for holder in (
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        model,
    ):
        if holder is None:
            continue
        candidate = getattr(holder, "language_model", None)
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate
        if hasattr(holder, "layers"):
            return holder
    raise ValueError("模型里找不到带 layers 的文本主干喵")


def load_grid_tokenizer(source: str | Path):
    """按教师词表路径加载分词器，文件与目录都能吃喵。

    输入:
        source: `tokenizer.json` 文件路径，或含 `tokenizer_config.json` 的目录。
    输出:
        fast tokenizer，供 forced 对齐按教师 token 切段使用。
    预期:
        传文件时用 `PreTrainedTokenizerFast` 直接读，不碰父目录的 `config.json`；
        传目录时退回 `AutoTokenizer`，兼容完整 HF 目录喵。
    """
    path = Path(str(source))
    if path.is_file():
        from transformers import PreTrainedTokenizerFast

        return PreTrainedTokenizerFast(tokenizer_file=str(path))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), use_fast=True)


class GenericHFEncoder:
    """按目录装载任意 HF 文本主干，并把隐状态投影成 4096 维条件喵。

    输入：
        model_dir：本地模型目录。
        adapter_path：投影适配器路径。
        device：`cpu` 或 `cuda` 之类；None 时自动选。
        dtype：`bfloat16` / `float16` / `float32`。
        max_tokens：单条文本截断长度。
    输出：`encode_texts()` 返回逐条 `[T, 4096]`。
    预期行为：
        模型与分词器只在第一次使用时加载，之后复用；
        每次编码都在 `inference_mode` 下进行，不建计算图。
    """

    def __init__(
        self,
        model_dir: str,
        adapter_path: str,
        device: torch.device | str | None = None,
        dtype: str = "bfloat16",
        max_tokens: int = 4096,
        trust_remote_code: bool = False,
        offload_to_cpu: bool = True,
        grid_tokenizer: str | None = None,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_dir = str(model_dir)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = _pick_dtype(dtype)
        self.max_tokens = int(max_tokens)
        self.trust_remote_code = bool(trust_remote_code)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.adapter = load_adapter(adapter_path)
        self.taps = list(self.adapter["taps"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, use_fast=True, trust_remote_code=self.trust_remote_code
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.grid_tokenizer = None
        self._forced = None
        self._forced_cache: dict[int, list[int]] = {}
        if grid_tokenizer:
            grid_source = Path(str(grid_tokenizer))
            self.grid_tokenizer = load_grid_tokenizer(grid_source)
            self._forced = _forced_helpers()
            if self._forced is None:
                raise RuntimeError("找不到 forced 对齐实现，无法按教师网格编码喵")
        self.model = self._load_model()
        self.backbone = _text_backbone(self.model)
        self._layer_indices: list[int] | None = None

    def _load_model(self) -> torch.nn.Module:
        """按 CausalLM → ImageTextToText → AutoModel 降级加载，并核验权重真的装进去了喵。

        输入：无（用 `self.model_dir` / `self.dtype`）。
        输出：位于 `self.device` 的 eval 模型。
        预期行为：
            `output_loading_info=True` 取缺失键；缺失键非空就换下一个加载器，
            避免「加载成功但权重全是随机初始化」这种静默错误喵。
        """
        import transformers

        attempts: list[str] = []
        for name in _LOADERS:
            loader = getattr(transformers, name, None)
            if loader is None:
                attempts.append(f"{name}: 不存在")
                continue
            try:
                model, info = loader.from_pretrained(
                    self.model_dir,
                    dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    trust_remote_code=self.trust_remote_code,
                    output_loading_info=True,
                )
            except Exception as error:  # noqa: BLE001 - 逐级降级，记录后继续
                attempts.append(f"{name}: {type(error).__name__}")
                continue
            missing = list(info.get("missing_keys") or ())
            if missing:
                attempts.append(f"{name}: 缺 {len(missing)} 个键")
                continue
            model.eval()
            model.requires_grad_(False)
            _strip_heads(model)
            return model.to(self.device)
        raise RuntimeError(
            f"没有加载器能完整装下 {self.model_dir}喵；尝试记录：{attempts}"
        )

    def _indices(self, num_hidden_states: int) -> list[int]:
        """缓存一次 tap 校验结果，层数变化时重新换算喵。"""
        if self._layer_indices is None:
            self._layer_indices = resolve_taps(self.taps, num_hidden_states)
        return self._layer_indices

    def _to_device(self) -> None:
        """把主干搬到计算设备（离屏状态下每次编码前调用）喵。"""
        if self.device.type != "cpu":
            parameter = next(self.model.parameters(), None)
            if parameter is None or parameter.device != self.device:
                self.model.to(self.device)

    def _offload(self) -> None:
        """编码结束后把主干搬回 CPU 并归还显存缓存喵。"""
        if not self.offload_to_cpu or self.device.type == "cpu":
            return
        self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str]) -> list[torch.Tensor]:
        """把多条文本编码成 4096 维逐 token 条件。

        输入：`texts`，非空字符串序列。
        输出：长度相同的 list，每项 `[T, 4096]`。
        预期行为：
            逐条独立前向（不做 padding），taps 拼接宽度必须等于适配器宽度；
            `offload_to_cpu` 为真时编完把主干搬回 CPU 并清空显存缓存喵。
        """
        if isinstance(texts, str):
            texts = [texts]
        self._to_device()
        outputs: list[torch.Tensor] = []
        try:
            for text in texts:
                outputs.append(self._encode_one(str(text)))
        finally:
            self._offload()
        return outputs

    def _hidden_for_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """跑一次主干并把 taps 按顺序拼成 `[T, d_in]` 喵。

        输入：`input_ids` 形状 `[1, T]`。
        输出：`[T, len(taps)*hidden]`，dtype 与主干一致。
        预期：主干必须返回 `hidden_states`，tap 下标在编码前已校验喵。
        """
        attention_mask = torch.ones_like(ids)
        hidden = self.backbone(
            input_ids=ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        states = getattr(hidden, "hidden_states", None)
        if states is None:
            raise RuntimeError("主干没有返回 hidden_states喵")
        indices = self._indices(len(states))
        return torch.cat([states[index] for index in indices], dim=-1)[0]

    def _encode_one(self, text: str) -> torch.Tensor:
        """单条文本 → `[T, 4096]`，有教师网格时走 forced 对齐喵。

        输入：原始提示词（不带模板）。
        输出：逐 token 4096 维条件，token 0 已换成 sink。
        预期：
            有 grid_tokenizer 时完全复现训练口径（套模板 + 教师网格取末子 token）；
            没有时退回学生自身 token 网格，仅套模板喵。
        """
        prompt = MOSS_TEMPLATE.format(text=text.strip())
        if self.grid_tokenizer is None or self._forced is None:
            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_tokens,
                add_special_tokens=True,
            )
            ids = encoded["input_ids"].to(self.device)
            features = self._hidden_for_ids(ids)
            return project_features(self.adapter, features.unsqueeze(0))[0]

        build_alignment, align_hidden_sequence = self._forced
        alignment = build_alignment(
            prompt,
            self.tokenizer,
            self.grid_tokenizer,
            "forced_target_seg",
            self._forced_cache,
        )
        ids = torch.tensor([alignment.donor_ids], dtype=torch.long, device=self.device)
        features = self._hidden_for_ids(ids)
        aligned = align_hidden_sequence(features, alignment)
        return project_features(self.adapter, aligned.unsqueeze(0))[0]


class GenericProjectedClip:
    """给 ComfyUI 用的 CLIP 替身：只实现 `CLIPTextEncode` 会调到的方法喵。

    输入：`GenericHFEncoder`。
    输出：与官方 CLIP 同形的 `[[cond, meta], ...]`。
    预期行为：
        `tokenize` 只把原文透传，真正的分词在前向里做，
        因此不依赖 ComfyUI 对目标架构的任何内置支持。
    """

    def __init__(self, encoder: GenericHFEncoder) -> None:
        self._encoder = encoder

    def tokenize(self, text: str, **kwargs):
        """记录原文，返回 ComfyUI 约定的 token 字典喵。"""
        return {"generic_text": str(text)}

    def encode_from_tokens_scheduled(self, tokens, **kwargs):
        """编码并投影，返回 `[[cond, meta]]` 形态喵。"""
        text = tokens.get("generic_text", "") if isinstance(tokens, dict) else str(tokens)
        cond = self._encode(text)
        return [[cond, {}]]

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        """旧版入口：按三种返回形态返回投影后的条件喵。"""
        text = tokens.get("generic_text", "") if isinstance(tokens, dict) else str(tokens)
        cond = self._encode(text)
        if return_dict:
            return {"cond": cond, "pooled_output": None}
        if return_pooled:
            return cond, None
        return cond

    def _encode(self, text: str) -> torch.Tensor:
        """单条文本 → `[1, T, 4096]`，保持 ComfyUI 期望的三维形状喵。"""
        return self._encoder.encode_texts([text])[0].unsqueeze(0)

    def clone(self, *args, **kwargs):
        """返回共享同一个已加载模型的浅复制喵。"""
        return GenericProjectedClip(self._encoder)
