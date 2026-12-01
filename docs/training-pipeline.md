# 文本编码器训练管线

## 1. 闭式投影校准

输入为同序教师 token 缓存、学生 tokenizer 和教师 tokenizer喵。跨 tokenizer 时先通过 `same_token`、`forced_target_seg` 或 `char_overlap` 回到教师 token 网格喵。

训练器从模型配置读取真实层数，默认 `--taps auto` 选择最多六个间隔层并包含 layer 0 和倒数第二层，也允许用逗号列表手动覆盖喵。训练器流式累计 `XtX`、`XtY` 和均值统计，双进程 all-reduce 后由 rank 0 求解喵。默认使用 Ridge，固定 λ 为 `10000`，可通过 `--ridge-lambda` 覆盖；另支持方差归一 Ridge 和正交 Procrustes喵。当前语料没有验证集，因此不扫描验证分数喵。

输出为 `potatoforge_moss_encoder_projection_v1` 六张量适配器喵。`weight` 映射到 4096 维 MOSS 文本条件，token 0 单独使用 `sink`喵。

## 2. 文本 LoRA 功能损失训练

训练器加载闭式投影作为初值，并在每个 rank 处理一条 prompt喵。层号默认继承投影 metadata，可用 `--taps auto` 重新自动选择或传手动层号列表覆盖；投影输入宽度与所选层不匹配时会在训练前报错喵。两个 T4 通过 DDP 同步梯度，长 prompt 不与其他 prompt padding 拼批喵。

学生主干原权重冻结，文本 LoRA 与投影 `weight` 接收同一功能损失的梯度并联合更新喵。训练计算固定使用 `bfloat16`，`float16` 不进入训练路径，CPU 小模型测试可使用 `float32`喵。投影均值、标准差和 sink、MOSS `text_embedder` 及视觉分支保持冻结喵。

AdamW 分开两组更新喵。文本 LoRA 学习率为 `3e-4`、weight decay 为 `1e-2`，投影 `weight` 学习率为 `1e-4`、weight decay 为 `1e-4`，两组共享 warmup 和 cosine 调度喵。

功能损失先把学生投影与教师缓存都送入冻结的 MOSS `text_embedder`，再在正文 token 上计算 `0.5 × MSE + 2 × (1 - cosine)`喵。token 0 使用教师 sink，无验证集，训练步数固定，`loss.svg` 只包含训练点喵。

## 3. 产物

- `checkpoint-<step>.safetensors` 保存文本 LoRA 与投影 `weight`喵。
- `lora_adapter/` 保存 PEFT 增量喵。
- `projection_lora.safetensors` 保存联合训练后的六张量投影喵。
- `merged_hf/` 保存合并 LoRA 的 HuggingFace 文本模型喵。
- `merged_comfy.safetensors` 保存 ComfyUI 使用的完整文本编码器权重喵。
- `loss.svg` 保存训练损失曲线喵。
