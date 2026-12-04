# 工具脚本 (scripts)

本项目在 `src/scripts/` 中提供模型下载与量化转换的辅助脚本。

---

## 1. 模型批量下载脚本 (`download_models.py`)

用于按预定义分组下载 MOSS-Image 原生底模、教师文本编码器以及 Qwen3.5 学生模型，所有文件均锁定在指定的 Commit SHA；LFS 文件下载后校验 SHA256，非 LFS 文件只校验字节数。

### 常用命令示例

```bash
# 1. 默认下载训练侧所需模型（教师 9B + 学生 0.8B / 2B / 4B + 分词器）
python src/scripts/download_models.py --dest models

# 若本地已有教师模型文件，可指定路径复用以跳过下载
python src/scripts/download_models.py --dest models \
  --teacher-from-local <已有 qwen3.5_9b_w4a8_gptq.safetensors 路径>

# 2. 只下载指定学生模型（例如只下 2B 与 4B，此时不含教师与分词器）
python src/scripts/download_models.py --dest models --only student-2b,student-4b

# 3. 下载 ComfyUI 生成端所需的完整底模套件（DiT int8、VAE、LoRA 及 9B 编码器）
python src/scripts/download_models.py --dest <ComfyUI路径>/models --group comfy

# 4. 查看所有受支持的模型组件注册清单
python src/scripts/download_models.py --list

# 5. 校验指定目录下已下载的文件（LFS 比 SHA256，非 LFS 比字节数；不触发重复下载）
python src/scripts/download_models.py --dest models --check
```

---

## 2. 文本编码器量化脚本 (`quantize_encoder.py`)

将 bf16 全精度的 Qwen3.5 学生模型量化转换为 ComfyUI 可直接读取的 `int8_tensorwise` 或 `asym_w4a8_int8` 紧凑格式，降低显存占用。

### 使用示例

```bash
# 将 0.8B 模型转换为 w4a8 格式
python src/scripts/quantize_encoder.py \
  --src models/qwen3.5-0.8b \
  --out models/qwen3.5-0.8b-w4a8.safetensors \
  --format w4a8

# 将 0.8B 模型转换为 int8 格式
python src/scripts/quantize_encoder.py \
  --src models/qwen3.5-0.8b \
  --out models/qwen3.5-0.8b-int8.safetensors \
  --format int8
```

### 说明
- 量化过程基于 `comfy_kitchen` 的实现，与 ComfyUI 原生运行时的前向算子保持一致；
- 遵循 Qwen 架构特性，自动跳过 `linear_attn.conv1d`、`linear_attn.in_proj_a/b`、`embed_tokens`、`lm_head` 与 `visual` 等关键层。

---

## 3. Kaggle TPU/GPU 教师特征 (`kaggle_teacher.py`)

用官方 BF16 `Qwen/Qwen3.5-9B` 提取 MOSS 最后一层逐 token 隐状态喵。TPU 后端使用 v5e-8喵。GPU 后端使用 Kaggle T4 x2、vLLM 0.34 TP2 和 `token_embed`，只加载文本主干喵。脚本会固定模型 revision 与 tokenizer SHA256，并核对重分词长度，避免师生样本错位喵。

### 输入与输出

- 输入是当前账号的 `moss-corpus`，启动前由 Kaggle metadata 自动挂载，不下载训练语料喵。
- 每片输出 `teacher.raw`、`sink_sum.npy` 和 `meta.json`，随后上传为私有 Kaggle 数据集喵。
- TPU 全部分片完成后输出 `<账号>/moss-teacher-v<语料版本>-done`，GPU 使用独立的 `<账号>/moss-teacher-gpu-v<语料版本>-done` 喵。`done.json` 列出连续分片，`sink.npy` 是 FP32 平均 attention sink喵。
- `teacher.raw` 是连续 `[tokens, 4096]` BF16，以 little-endian uint16 位模式保存，文件大小仍是每元素 2 字节喵。它包含每行 token 0；拟合时跳过每行 token 0 并改用完成数据集里的 sink喵。

### 一键运行

```powershell
kaggle auth login
python src/scripts/kaggle_teacher_cache.py --dry-run
python src/scripts/kaggle_teacher_cache.py
# runtime Dataset 已存在、只需重建模型时：
python src/scripts/kaggle_teacher_cache.py --reuse-runtime
python src/scripts/kaggle_teacher.py --gpu --dry-run
python src/scripts/kaggle_teacher.py --gpu
```

登录账号由 `kaggle auth login` 的本地登录态提供，脚本运行时会读取，仓库中不保存用户名喵。先在免费 CPU Kernel 中运行缓存构建器，生成账号自己的 `moss-teacher-gpu-runtime-v2` 私有 Dataset 和 `qwen3-5-9b-bf16/Transformers/default` 私有 Model喵。GPU 教师启动时分别作为 Dataset 与 Model source 挂载，不会重新 pip 安装或下载模型喵。

GPU 缓存固定 `torch 2.14.0`、`torchvision 0.29.0`、`transformers 5.21.0`、Accelerate 1.15.0 和 FLA 0.6 喵。Tesla T4 的计算能力为 7.5，vLLM 明确拒绝该设备上的 BF16，因此 GPU 教师使用 `Qwen3_5TextModel` 与 `torch.bfloat16`，不经过 vLLM 喵。模型先载入 CPU，再按每层参数量算出切点，把 embedding 与前若干层搬到第一张 T4、其余层与 norm 搬到第二张，全程手动 `Module.to`，不使用 Accelerate 的 `device_map` 钩子喵。前向开始前会在两张卡上实际执行 BF16 矩阵乘法，加载后还会拒绝任何 FP16 参数、CPU 参数或未覆盖双卡的放置结果喵。每个输入块按 padded token 预算拆成微批后单线程交替下发：段 1 在第二张卡算第 `i` 批时，段 0 已在第一张卡算第 `i+1` 批，批间不插同步喵。逐批打印 token/s，微批结果按原序拼回喵。

可选参数 `--corpus owner/dataset`、`--corpus-version N`、`--shard-gib 15` 和 `--session-hours 12` 用于切换到别的语料或调整单片大小喵。GPU 单会话按 Kaggle 上限最多使用 12 小时，TPU 最多使用 9 小时，运行时仍预留 20 分钟收尾喵。TPU 后端使用 `--backend tpu` 和 `TpuV5E8`，GPU 后端使用 `--backend gpu` 或简写 `--gpu`喵。

### 顺序校验

读取 `prompts.jsonl` 时保持文件原序，不按长度重新排序喵。分片边界只落在整条提示词之间，`meta.json`、`lengths`、`prompt_ids` 和 raw 写入使用同一份 rows喵。

TPU 与 GPU 都会逐项核对 vLLM 输出的 `prompt_token_ids`，GPU 还会在第一批比较批量与单条前向的逐 token 余弦喵。任何 token 顺序变化、平均余弦低于 `0.995`、raw 字节数不符或完成索引少片都会中止写入喵。

---

## 4. 双 T4 闭式投影拟合 (`train_projection.py`)

从分片教师缓存和 Qwen3.5 学生实时提取逐 token 特征，闭式拟合 `potatoforge_moss_encoder_projection_v1` 六张量适配器喵。支持 `ridge`、`ridge_norm` 和 Orthogonal Procrustes，多 tap 顺序由 `--taps` 固定喵。

### 双卡运行

```bash
python -m torch.distributed.run --standalone --nproc_per_node 2 \
  src/scripts/train_projection.py \
  --input-root /kaggle/input \
  --student /kaggle/input/qwen3.5-0.8b \
  --projection /kaggle/working/projection.safetensors \
  --target-tokenizer-file /kaggle/input/tokenizer/tokenizer.json \
  --alignment auto \
  --taps auto \
  --method ridge \
  --ridge-lambda 10000
```

两个 rank 使用不同 prompt 子集流式累加 `XtX`、`XtY` 和矩统计，最后各做一次 `all-reduce`，rank 0 只求解和保存一次喵。语料不会拆出 `val` 或 `test`，全部 prompt 都参与拟合，λ 必须显式给出，避免拿不存在的验证集挑超参数喵。

`procrustes` 的累计矩阵在双卡归约后由 rank 0 执行 SVD喵。`ridge_norm` 使用同一闭式解后按训练集教师总方差做全局缩放喵。

`--alignment auto` 会先比较双方 token ids，再选择实际对齐方式喵。`same_token` 直接 1:1 对齐，`forced_target_seg` 先按教师 token 切片再逐片编码学生 tokenizer，`char_overlap` 使用双方字符 offsets 构造行随机矩阵喵。最终 alignment 写入适配器 metadata，训练和推理不能各自改变喵。

---

## 5. 双 T4 LoRA 功能损失训练 (`train_lora.py`)

脚本冻结 Qwen3.5 主干，只训练 Rank-32 文本 LoRA 和六张量投影中的 `weight`，比较 MOSS 冻结 `text_embedder` 对师生 4096 维条件的功能输出喵。

### 双卡运行

```bash
python -m torch.distributed.run --standalone --nproc_per_node 2 \
  src/scripts/train_lora.py \
  --input-root /kaggle/input \
  --student /kaggle/input/qwen3.5-0.8b \
  --projection /kaggle/input/projection/projection.safetensors \
  --moss-model /kaggle/input/moss-image \
  --target-tokenizer-file /kaggle/input/tokenizer/tokenizer.json \
  --alignment auto \
  --output-dir /kaggle/working/moss_lora \
  --taps auto \
  --rank 32 \
  --alpha 32 \
  --dtype bfloat16 \
  --epochs 3 \
  --grad-accum 4
```

训练循环保持每个 rank 每条 prompt 一次前向，两张 T4 一起组成一个全局 pair喵。DDP 前向期间不允许 padding 混入 MOSS `text_embedder`，梯度按 `--grad-accum` 累积后同步更新喵。LoRA dropout 固定为 0，主干梯度检查点默认开启，适合两张 T4 各 16 GB 的显存喵。

训练计算固定使用 `bfloat16`，T4 也使用 BF16 路径喵。`float16` 会被参数解析拒绝，CPU 小模型测试可使用 `float32`喵。

AdamW 使用两个参数组喵。文本 LoRA 默认学习率 `3e-4`、weight decay `1e-2`；投影 `weight` 默认学习率 `1e-4`、weight decay `1e-4`喵。可通过 `--lora-lr`、`--projection-lr`、`--lora-weight-decay`、`--projection-weight-decay` 显式覆盖喵。

学生可以是 Qwen3.5、Gemma 或其他 HuggingFace 模型喵。跨 tokenizer 家族必须使用 `--alignment forced_target_seg` 或 `char_overlap`，并把教师 tokenizer 传给 `--target-tokenizer-file`喵。通用模型默认 LoRA 目标使用内置 Qwen 模块名，Gemma 等模型应显式传入 `--lora-target-modules all-linear` 或对应模块清单喵。

`--taps auto` 从模型 `config.json` 读取真实层数，自动选择最多六个间隔层并包含 layer 0 和倒数第二层喵。需要指定层时可以传入 `--taps 0,4,8,12,-2` 手动覆盖喵。LoRA 脚本不传 `--taps` 时继承投影 metadata，显式传 `auto` 或层号列表才覆盖喵。

训练不切验证集，不按未知数据挑 checkpoint喵。日志每步写 `step=... loss=... cosine=...`，结束后自动生成 `<output-dir>/loss.svg`，图里只有真实训练曲线喵。

### 产物

| 路径 | 内容 |
|---|---|
| `checkpoint-<step>.safetensors` | 文本 LoRA 与投影 `weight` 的可训练张量，支持续跑喵 |
| `lora_adapter/` | PEFT LoRA 原始增量喵 |
| `text_lora.safetensors` | ComfyUI 可临时挂载的文本 LoRA喵 |
| `projection_lora.safetensors` | 联合训练后的六张量投影喵 |
| `merged_hf/` | LoRA 已合并的 HuggingFace 文本模型目录喵 |
| `merged_comfy.safetensors` | 带 `model.language_model.*` 前缀的 ComfyUI 完整文本编码器喵 |
| `loss.svg` | 无验证曲线的训练 loss 图喵 |

LoRA 阶段训练文本主干 LoRA 与六张量投影中的 `weight`喵。学生主干原权重、MOSS `text_embedder`、投影均值和标准差、sink 以及视觉塔保持冻结喵。

Qwen 下游 ComfyUI 直接使用 `merged_comfy.safetensors` 和 `projection_lora.safetensors`，不需要动态加载 LoRA喵。其他模型家族使用 `merged_hf/`，并由对应的 HuggingFace 编码器加载喵。

`MossCLIPLoader` 已覆盖 Qwen 合并主干的加载路径喵。合并文件直接放入 `models/text_encoders/`，训练后的投影放入 `models/moss_encoder_adapters/`，节点加载 `merged_comfy.safetensors` 并选择 `projection_lora.safetensors` 即可喵。

---

## 6. 独立适配器推理 (`apply_projection.py`)

不启动 ComfyUI 也能验证适配器加载、抽头宽度、sink 注入和输出形状喵。

```bash
python src/scripts/apply_projection.py \
  --adapter output/projection.safetensors \
  --input features.npy \
  --output condition.npy \
  --device cpu
```

输入支持 `[T,d_in]` 或 `[B,T,d_in]`，输出固定为 float32 `[...,4096]`喵。ComfyUI 节点和这个入口共用 `comfyui_node.adapter.project_features`，不存在两套投影实现喵。

训练阶段和产物说明见 [`training-pipeline.md`](training-pipeline.md)喵。
