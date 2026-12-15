"""推送 LoRA 训练 Kernel：模型与维度全部由命令行传入，脚本不绑定任何权重喵。

输入:
    - `--student`：Kernel 里可见的学生模型目录或 HF ID喵。
    - `--taps` / `--d-in` / `--d-out`：抽头层、输入宽度与目标宽度喵。
    - 可选 `--model-source`：需要挂载 Kaggle 模型时填写喵。
输出:
    - `push_kernel/lora/<slug>/` 下的 kernel-metadata.json 与自包含 runner喵。
预期:
    脚本只发现语料、教师 13 片与 done；不写死任何模型名、维度或账号；
    初始投影在 Kernel 内按传入维度合成，只验链路，不验画质喵。
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PUBLIC_REPO = "https://github.com/1cyberlangke1/moss-image-mini-encoder.git"
TEACHER_PARTS = tuple(f"moss-teacher-gpu-v1-p{index:04d}" for index in range(1, 14))
DONE_SLUG = "moss-teacher-gpu-v1-done"
CORPUS_SLUG = "moss-corpus"
RUNTIME_PACKAGES = ("peft==0.21.2",)

RUNNER_TEMPLATE = '''\
"""Kaggle LoRA 小样入口：由 push_lora_kernel.py 生成，禁止手改喵。

输入: 挂载的语料、教师分片、done 与学生模型；维度来自命令行参数喵。
输出: /kaggle/working 下的断点、LoRA、合并权重与日志喵。
预期: 先跑断点单测，再用合成六张量投影跑小样，全程 CPU喵。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

REPO_URL = {repo_url!r}
REPO_DIR = Path("/kaggle/working/moss-image-mini-encoder")
SOURCE_OVERLAY = {source_overlay!r}
RUNTIME_PACKAGES = json.loads({runtime_packages!r})
TRAIN_ARGS = json.loads({train_args!r})
SWEEP = json.loads({sweep!r})
CPU_WORLD_SIZE = {cpu_world_size!r}
RUNTIME_DATASET = {runtime_dataset!r}
READY_ENV_KEY = "MOSS_RUNTIME_READY"
PROJECTION = {projection!r}
D_IN = {d_in!r}
D_OUT = {d_out!r}
TAPS = {taps!r}


def _run(command: list[str], cwd: Path | None = None) -> None:
    """执行子进程并打印命令，失败即抛喵。"""
    print("[lora] $", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=str(cwd) if cwd else None)


def _print_env() -> None:
    """打印一次系统环境底稿：任何 GPU 脚本开头都要留这一份喵。

    输入: 无。
    输出: 标准输出若干行。
    预期: 解释器、torch 与 CUDA 构建版本、每张卡的算力与显存、关键包版本、驱动与 nvcc 版本喵。
    """
    print("=" * 20, "ENV", "=" * 20, flush=True)
    print("python", sys.version.split()[0], flush=True)
    print("torch", torch.__version__, "cuda_build", torch.version.cuda, flush=True)
    print(
        "cuda_available", torch.cuda.is_available(),
        "devices", torch.cuda.device_count(), flush=True,
    )
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(
            f"gpu{{index}} {{props.name}} cap{{props.major}}.{{props.minor}} "
            f"{{props.total_memory / 2**30:.2f}}GiB", flush=True,
        )
    for module in ("transformers", "peft", "tokenizers", "safetensors"):
        try:
            print(module, __import__(module).__version__, flush=True)
        except Exception:
            print(module, "absent", flush=True)
    for command in (
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        ["nvcc", "--version"],
    ):
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            lines = ((result.stdout or "") + (result.stderr or "")).strip().splitlines()
            head = lines[-1] if command[0] == "nvcc" and lines else (lines[0] if lines else "empty")
            print(command[0], "|", head, flush=True)
        except Exception as error:  # noqa: BLE001 - 环境打印失败不能中断训练
            print(command[0], "failed", type(error).__name__, flush=True)
    print("=" * 45, flush=True)


def _find_prompts() -> Path:
    """在 /kaggle/input 找唯一 prompts.jsonl喵。"""
    matches = sorted(Path("/kaggle/input").rglob("prompts.jsonl"))
    if len(matches) != 1:
        raise FileNotFoundError(f"预期一个 prompts.jsonl，实际 {{len(matches)}}喵")
    return matches[0]


def _write_synthetic_adapter(path: Path) -> None:
    """写六张量合成投影，仅为验证链路，不代表任何训练质量喵。"""
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(20261208)
    weight = torch.randn((D_IN, D_OUT), generator=generator, dtype=torch.float32) * 0.01
    tensors = {{
        "weight": weight.to(torch.float16),
        "mean_in": torch.zeros(D_IN, dtype=torch.float32),
        "std_in": torch.ones(D_IN, dtype=torch.float32),
        "mean_out": torch.zeros(D_OUT, dtype=torch.float32),
        "std_out": torch.ones(D_OUT, dtype=torch.float32),
        "sink": torch.zeros(D_OUT, dtype=torch.float32),
    }}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(path),
        metadata={{
            "format": "potatoforge_moss_encoder_projection_v1",
            "d_in": str(D_IN),
            "d_out": str(D_OUT),
            "taps": TAPS,
            "method": "synthetic_smoke",
            "alignment": "forced_target_seg",
            "sink_included": "true",
        }},
    )
    print(f"[lora] 合成投影 {{path}} {{path.stat().st_size}} 字节喵", flush=True)


def _prepare_repo() -> None:
    """clone 公开仓库并把当前工作区源码覆盖上去喵。

    输入: 无（仓库地址与覆盖表来自常量）。
    输出: 无。
    预期: 仓库已存在时只覆盖文件，不重复 clone喵。
    """
    if not (REPO_DIR / "src" / "scripts" / "train_lora.py").is_file():
        _run(["git", "clone", "--depth", "1", "--branch", "dev", REPO_URL, str(REPO_DIR)])
    for relative, content in SOURCE_OVERLAY.items():
        target = REPO_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(f"[lora] overlay={{len(SOURCE_OVERLAY)}} 个文件喵", flush=True)


def _bootstrap_runtime() -> int:
    """挂环境数据集时，用解包后的 site-packages 重跑本脚本喵。

    输入: 无（RUNTIME_DATASET 常量与 READY 标记）。
    输出: 子进程退出码。
    预期: 父进程解包并重启，子进程看到 READY 标记后直接继续，
          这样 torch / peft / causal_conv1d 全部来自 runtime喵。
    """
    sys.path.insert(0, str(REPO_DIR / "src"))
    from moss_small_encoder.train.runtime_bundle import prepare_runtime

    runtime, environment = prepare_runtime(destination="/kaggle/tmp/moss-runtime")
    print("[runtime] site-packages", runtime, flush=True)
    environment[READY_ENV_KEY] = "1"
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], env=environment
    ).returncode


def main() -> int:
    """装依赖、clone、覆盖源码、跑断点单测、跑小样喵。"""
    if RUNTIME_DATASET and os.environ.get(READY_ENV_KEY) != "1":
        _prepare_repo()
        return _bootstrap_runtime()
    _print_env()
    if os.environ.get(READY_ENV_KEY) != "1":
        _run([sys.executable, "-m", "pip", "install", "-q", *RUNTIME_PACKAGES])
        # Kaggle 镜像自带 torchao 0.10，peft 检测到低于 0.16 会直接抛错；卸掉即走未安装分支喵
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
            check=False,
        )
    _prepare_repo()
    if os.environ.get(READY_ENV_KEY) != "1":
        _run(
            [sys.executable, "-m", "pytest", "-q", "-o", "pythonpath=src",
             "src/tests/test_train_lora_resume.py",
             "src/tests/test_lora_tap_grad.py"],
            cwd=REPO_DIR,
        )

    if PROJECTION:
        adapter = Path(PROJECTION)
        print(f"[lora] 使用挂载投影 {{adapter}}喵", flush=True)
    else:
        adapter = Path("/kaggle/working/synth_adapter.safetensors")
        _write_synthetic_adapter(adapter)
    moss_dir = Path("/kaggle/working/moss_text_embedder")
    if not (moss_dir / "transformer" / "model.safetensors").is_file():
        _run(
            [sys.executable, str(REPO_DIR / "src" / "scripts" / "fetch_moss_text_embedder.py"),
             "--output-dir", str(moss_dir)]
        )
    prompts = _find_prompts()
    print(f"[lora] 语料={{prompts}} 教师目录={{moss_dir}}喵", flush=True)
    os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "DETAIL")
    if CPU_WORLD_SIZE > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    train_argv = [
        "--input-root", "/kaggle/input", "--prompts", str(prompts),
        "--projection", str(adapter), "--moss-model", str(moss_dir), *TRAIN_ARGS,
    ]
    train_script = str(REPO_DIR / "src" / "scripts" / "train_lora.py")
    if SWEEP:
        for index, cfg in enumerate(SWEEP):
            argv = list(train_argv)

            def _set(flag, value, _argv=argv):
                _argv[_argv.index(flag) + 1] = str(value)

            _set("--batch-tokens", cfg["batch_tokens"])
            _set("--max-batch-prompts", cfg["max_batch_prompts"])
            _set("--max-padded-tokens", cfg["max_padded_tokens"])
            _set("--grad-accum", cfg["grad_accum"])
            _set("--output-dir", f"/kaggle/working/sweep_{{index}}")
            if "--max-steps" in argv:
                _set("--max-steps", cfg["max_steps"])
            else:
                argv.extend(["--max-steps", str(cfg["max_steps"])])
            if cfg.get("limit_from") and "--limit-from" in argv:
                _set("--limit-from", cfg["limit_from"])
            print(f"[sweep] START {{index}} {{cfg}}喵", flush=True)
            _run([sys.executable, "-u", train_script, *argv])
            log = Path(f"/kaggle/working/sweep_{{index}}") / "train.log"
            rates = []
            if log.is_file():
                for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if "tok/s=" in line:
                        try:
                            rates.append(float(line.split("tok/s=")[1].split()[0]))
                        except (ValueError, IndexError):
                            continue
            mean = sum(rates) / len(rates) if rates else 0.0
            print(f"[sweep] RESULT {{index}} {{cfg}} mean_tok_s={{mean:.1f}} n={{len(rates)}}喵", flush=True)
        return 0
    if CPU_WORLD_SIZE > 1:
        _run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node", str(CPU_WORLD_SIZE), train_script, *train_argv, "--worker"]
        )
    else:
        _run([sys.executable, "-u", train_script, *train_argv])
    output = Path(TRAIN_ARGS[TRAIN_ARGS.index("--output-dir") + 1])
    for name in ("train.log", "projection_lora.safetensors", "text_lora.safetensors",
                 "merged_comfy.safetensors"):
        path = output / name
        print(f"[lora] {{name}} exists={{path.is_file()}} "
              f"bytes={{path.stat().st_size if path.is_file() else 0}}喵", flush=True)
    state = Path(TRAIN_ARGS[TRAIN_ARGS.index("--state-dir") + 1])
    print(f"[lora] state={{sorted(p.name for p in state.glob('*'))}}喵", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _overlay(root: Path) -> dict[str, str]:
    """把本机当前实现内嵌进 Kernel，避免依赖远端是否已推送喵。"""
    files: dict[str, str] = {}
    for path in sorted((root / "src" / "moss_small_encoder").rglob("*.py")):
        files[str(path.relative_to(root)).replace("\\", "/")] = path.read_text(encoding="utf-8")
    for relative in (
        "src/scripts/train_lora.py",
        "src/scripts/fetch_moss_text_embedder.py",
        "src/tests/test_train_lora_resume.py",
        "src/tests/test_lora_tap_grad.py",
    ):
        files[relative] = (root / relative).read_text(encoding="utf-8")
    return files


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """构造推送参数；模型相关项必须显式给出喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True, help="Kernel 内可见的学生目录或 HF ID喵")
    parser.add_argument("--taps", required=True, help="抽头层，例如 0,-2,-4喵")
    parser.add_argument("--d-in", type=int, required=True)
    parser.add_argument("--d-out", type=int, required=True)
    parser.add_argument("--model-source", action="append", default=[], help="需要挂载的 Kaggle 模型引用，可重复喵")
    parser.add_argument("--projection", default="", help="Kernel 内可见的初始投影路径；留空则合成喵")
    parser.add_argument("--student-mount", default="", help="Kernel 内学生目录的挂载路径喵")
    parser.add_argument("--kernel-slug", default="moss-train-lora")
    parser.add_argument("--gpu", action="store_true", help="开 GPU；默认 CPU喵")
    parser.add_argument("--cpu-smoke", action="store_true", help="允许无 CUDA 运行喵")
    # 默认不限制：省略 --limit 表示全量语料喵；只有显式给正整数才截断喵
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--limit-from", choices=("head", "tail"), default="tail")
    parser.add_argument("--batch-tokens", type=int, default=2048)
    parser.add_argument("--max-batch-prompts", type=int, default=64)
    parser.add_argument("--max-padded-tokens", type=int, default=65536)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--lora-target-modules",
        default="",
        help="LoRA 目标模块后缀，逗号分隔；留空用 train_lora 默认列表喵",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="只跑这么多步就停喵")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument(
        "--sweep-batch-tokens",
        default="",
        help="逗号分隔的 batch-tokens 列表；给了就在一个 kernel 里逐档跑并报均值吞吐喵",
    )
    parser.add_argument("--sweep-steps", type=int, default=8)
    parser.add_argument(
        "--sweep-max-prompts",
        default="",
        help="与 --sweep-batch-tokens 一一对应的条数上限列表喵",
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--cpu-world-size", type=int, default=1, help="CPU 用 torchrun 起几个进程喵")
    parser.add_argument(
        "--state-dataset",
        default="",
        help="跨会话断点的 Kaggle Dataset（owner/slug）；给了就能换会话续训喵",
    )
    parser.add_argument(
        "--state-upload-every",
        type=int,
        default=2,
        help="每几次 checkpoint 上传一次断点喵",
    )
    parser.add_argument(
        "--extra-dataset",
        action="append",
        default=[],
        help="额外挂载的 Kaggle Dataset（owner/slug），可重复；投影产物从这里进 Kernel喵",
    )
    parser.add_argument(
        "--runtime-dataset",
        default="",
        help="环境数据集（owner/slug），只含 runtime.bin；给了就用它里面的依赖训喵",
    )
    parser.add_argument(
        "--extra-packages",
        default="",
        help="额外的 pip 包，逗号分隔；例如 flash-linear-attention==0.6.1喵",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.d_in <= 0 or args.d_out <= 0:
        parser.error("--d-in 与 --d-out 必须大于 0喵")
    return args


def _train_args(args: argparse.Namespace) -> list[str]:
    """组装训练参数；批预算、精度与轮数全部来自命令行喵。"""
    argv = [
        "--student", args.student_mount or args.student,
        "--output-dir", "/kaggle/working/lora_run",
        "--state-dir", "/kaggle/working/lora_state",
        "--batch-tokens", str(args.batch_tokens),
        "--max-batch-prompts", str(args.max_batch_prompts),
        "--max-padded-tokens", str(args.max_padded_tokens),
        "--grad-accum", str(args.grad_accum),
        "--epochs", str(args.epochs),
        "--dtype", args.dtype,
        "--save-every", str(args.save_every),
    ]
    # 只有指定了正数才截断语料，否则交给训练脚本走全量喵
    if args.limit is not None and args.limit > 0:
        argv.extend(["--limit-prompts", str(args.limit), "--limit-from", args.limit_from])
    if args.lora_target_modules:
        argv.extend(["--lora-target-modules", args.lora_target_modules])
    if args.max_steps > 0:
        argv.extend(["--max-steps", str(args.max_steps)])
    argv.extend(["--rank", str(args.rank), "--alpha", str(args.alpha)])
    if args.state_dataset:
        argv.extend(
            [
                "--state-dataset",
                args.state_dataset,
                "--state-upload-every",
                str(args.state_upload_every),
            ]
        )
    if args.cpu_smoke:
        argv.append("--allow-cpu-smoke")
    return argv


def _sweep_plan(args: argparse.Namespace) -> list[dict]:
    """把 `--sweep-batch-tokens` 展开成逐档配置喵。

    输入:
        args: 命令行参数，含 sweep_batch_tokens 与固定的并发参数。
    输出:
        配置字典列表；未给扫描列表时返回空列表。
    预期:
        每档只改 batch_tokens，其余并发参数保持一致，便于横向比较吞吐喵。
    """
    numbers = [
        int(value.strip())
        for value in str(args.sweep_batch_tokens or "").split(",")
        if value.strip()
    ]
    prompt_caps = [
        int(value.strip())
        for value in str(getattr(args, "sweep_max_prompts", "") or "").split(",")
        if value.strip()
    ]
    plan: list[dict] = []
    for index, number in enumerate(numbers):
        prompts = (
            prompt_caps[index]
            if index < len(prompt_caps)
            else args.max_batch_prompts
        )
        plan.append(
            {
                "batch_tokens": number,
                "max_batch_prompts": prompts,
                "max_padded_tokens": args.max_padded_tokens,
                "grad_accum": args.grad_accum,
                "max_steps": args.sweep_steps,
                "limit_from": args.limit_from,
            }
        )
    return plan


def _current_account() -> str:
    """从 kaggle CLI 配置读账号，兼容 `- username: x` 前缀喵。"""
    executable = ROOT / ".venv" / "Scripts" / "kaggle.exe"
    output = subprocess.run(
        [str(executable), "config", "view"], capture_output=True, text=True, check=True
    ).stdout
    for line in output.splitlines():
        text = line.strip().lstrip("-").strip()
        if text.startswith("username"):
            return text.split(":", 1)[1].strip()
    raise RuntimeError("kaggle config view 里没有 username喵")


def _dataset_sources(
    account: str,
    extra: Sequence[str],
    *,
    state: str = "",
    runtime: str = "",
) -> list[str]:
    """拼出 Kernel 的 `dataset_sources`：固定三件套 → 额外 → 断点集 → 环境集喵。

    输入:
        account: Kaggle 账号名，用于拼语料/教师/done 的引用。
        extra: 额外数据集引用（owner/slug），例如投影产物数据集喵。
        state: 跨会话断点数据集引用；不挂进 sources 就没有写权限，Kernel 内
            上传断点会拿到 401 Unauthorized喵。
        runtime: 环境数据集引用，顺序排在断点集之后喵。
    输出:
        去重保序后的引用列表喵。
    预期:
        Kaggle 会拒收重复数据集引用，这里按首次出现保留顺序去重喵。
    """
    fixed = [f"{account}/{slug}" for slug in (CORPUS_SLUG, *TEACHER_PARTS, DONE_SLUG)]
    sources: list[str] = []
    for raw in [*fixed, *extra, state, runtime]:
        ref = str(raw).strip()
        if ref and ref not in sources:
            sources.append(ref)
    return sources


def main(argv: Sequence[str] | None = None) -> int:
    """生成暂存目录并按需推送喵。"""
    args = _parse_args(argv)
    account = _current_account()
    overlay = _overlay(ROOT)
    packages = list(RUNTIME_PACKAGES)
    packages.extend(
        item.strip()
        for item in str(args.extra_packages or "").split(",")
        if item.strip()
    )
    if args.state_dataset and not any(
        package.split("==")[0] == "kagglehub" for package in packages
    ):
        # 跨会话续训要读写断点数据集，缺 kagglehub 会直接失败喵
        packages.append("kagglehub")
    runner = RUNNER_TEMPLATE.format(
        repo_url=PUBLIC_REPO,
        source_overlay=overlay,
        runtime_packages=json.dumps(packages),
        train_args=json.dumps(_train_args(args), ensure_ascii=False),
        sweep=json.dumps(_sweep_plan(args), ensure_ascii=False),
        d_in=args.d_in,
        d_out=args.d_out,
        taps=args.taps,
        projection=args.projection,
        cpu_world_size=args.cpu_world_size,
        runtime_dataset=args.runtime_dataset,
    )
    sources = _dataset_sources(
        account,
        list(args.extra_dataset),
        state=args.state_dataset,
        runtime=args.runtime_dataset,
    )
    metadata = {
        "id": f"{account}/{args.kernel_slug}",
        "title": args.kernel_slug.replace("-", " "),
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(args.gpu),
        "enable_internet": True,
        "dataset_sources": sources,
        "model_sources": list(args.model_source),
        "competition_sources": [],
        "kernel_sources": [],
    }
    stage = ROOT / "push_kernel" / "lora" / args.kernel_slug
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (stage / "runner.py").write_text(runner, encoding="utf-8")
    print(
        f"[lora] 暂存 {stage}：overlay={len(overlay)} 文件，"
        f"datasets={len(metadata['dataset_sources'])}，"
        f"models={len(metadata['model_sources'])}喵",
        flush=True,
    )
    if args.dry_run:
        return 0
    executable = str(ROOT / ".venv" / "Scripts" / "kaggle.exe")
    return subprocess.run(
        [executable, "kernels", "push", "-p", str(stage)], check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
