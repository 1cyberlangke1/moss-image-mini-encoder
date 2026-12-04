"""校验自有教师缓存构建 Kernel 的版本、元数据与离线快照要求喵。"""

from __future__ import annotations

import ast
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_runtime_packages_match_vllm_cuda_stack() -> None:
    """缓存运行时必须固定 torch/vLLM、FLA 与 causal_conv1d喵。"""
    from scripts.kaggle_teacher_cache import (
        CUDA_EXTENSION_PACKAGES,
        CUDA_TOOLCHAIN_PACKAGES,
        MAX_RUNTIME_BYTES,
        PACKAGES,
        runtime_extension_install_command,
        runtime_install_command,
        runtime_toolchain_install_command,
    )

    assert "torch==2.14.0" in PACKAGES
    assert "torchvision==0.29.0" in PACKAGES
    assert "vllm==0.34.0" in PACKAGES
    assert "flash-linear-attention==0.6.0" in PACKAGES
    assert CUDA_EXTENSION_PACKAGES == ("causal-conv1d==1.7.0",)
    assert "nvidia-cuda-nvcc==13.0.88" in CUDA_TOOLCHAIN_PACKAGES
    assert "nvidia-nvvm==13.0.88" in CUDA_TOOLCHAIN_PACKAGES
    assert "nvidia-cuda-cccl==13.0.85" in CUDA_TOOLCHAIN_PACKAGES
    assert "nvidia-cuda-cuobjdump==13.2.51" in CUDA_TOOLCHAIN_PACKAGES
    assert MAX_RUNTIME_BYTES == 22 * 1024**3
    command = runtime_install_command(Path("/tmp/runtime"))
    assert "--target" in command
    assert "https://download.pytorch.org/whl/cu130" in command
    assert "fp16" not in " ".join(command).lower()
    extension_command = runtime_extension_install_command(Path("/tmp/runtime"))
    assert "--no-build-isolation" in extension_command
    assert "--no-deps" in extension_command
    assert "causal-conv1d==1.7.0" in extension_command
    patched_source = Path("/tmp/causal-conv1d-source")
    patched_command = runtime_extension_install_command(
        Path("/tmp/runtime"),
        patched_source,
    )
    assert patched_command[-1] == str(patched_source)
    toolchain_command = runtime_toolchain_install_command(Path("/tmp/runtime"))
    assert "--upgrade" in toolchain_command
    assert "nvidia-cuda-nvcc==13.0.88" in toolchain_command


def test_builder_metadata_uses_free_cpu_only() -> None:
    """缓存构建器不允许申请 GPU 或 TPU喵。"""
    from scripts.kaggle_teacher_cache import kernel_metadata

    metadata = kernel_metadata("caller")
    assert metadata["id"] == "caller/moss-teacher-cache-builder"
    assert metadata["enable_gpu"] is False
    assert metadata["enable_tpu"] is False
    assert "machine_shape" not in metadata


def test_extension_build_uses_runtime_cuda_toolkit(tmp_path: Path) -> None:
    """CUDA 扩展编译必须使用目标 runtime 内的 nvcc、头文件和 Torch喵。"""
    from scripts.kaggle_teacher_cache import runtime_extension_environment

    runtime = tmp_path / "runtime"
    toolchain = tmp_path / "toolchain"
    runtime.mkdir()
    cuda_home = toolchain / "nvidia" / "cu13"
    nvcc = cuda_home / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_bytes(b"nvcc")
    (cuda_home / "include").mkdir()
    (cuda_home / "include" / "cuda_runtime.h").write_bytes(b"header")
    cudart_lib = toolchain / "nvidia" / "cudart" / "lib"
    cudart_lib.mkdir(parents=True)
    torch_lib = runtime / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    cudnn_lib = runtime / "nvidia" / "cudnn" / "lib"
    cudnn_lib.mkdir(parents=True)
    cicc = cuda_home / "nvvm" / "bin" / "cicc"
    cicc.parent.mkdir(parents=True)
    cicc.write_bytes(b"cicc")
    cicc.chmod(0o644)

    environment = runtime_extension_environment(runtime, toolchain)

    assert environment["CUDA_HOME"] == str(cuda_home)
    assert environment["PYTHONPATH"].startswith(str(runtime))
    assert environment["TORCH_CUDA_ARCH_LIST"] == "7.5"
    assert str(nvcc.parent) in environment["PATH"]
    assert str(torch_lib) in environment["LD_LIBRARY_PATH"]
    assert str(cudart_lib) in environment["LD_LIBRARY_PATH"]
    assert str(cudnn_lib) in environment["LD_LIBRARY_PATH"]


def test_causal_conv1d_setup_patch_keeps_only_t4_architecture() -> None:
    """官方 setup.py 的多架构块必须被改成仅 SM75喵。"""
    from scripts.kaggle_teacher_cache import patch_causal_conv1d_setup

    setup_source = """\
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_75,code=sm_75")
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_80,code=sm_80")
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_87,code=sm_87")
        if bare_metal_version >= Version("11.8"):
            cc_flag.append("-gencode")
            cc_flag.append("arch=compute_90,code=sm_90")
        if bare_metal_version >= Version("13.0"):
            cc_flag.append("-gencode")
            cc_flag.append("arch=compute_121,code=sm_121")
"""
    patched = patch_causal_conv1d_setup(setup_source)
    assert 'arch=compute_75,code=sm_75' in patched
    assert 'arch=compute_80,code=sm_80' not in patched
    assert 'arch=compute_87,code=sm_87' not in patched
    assert 'arch=compute_90,code=sm_90' not in patched
    assert 'arch=compute_121,code=sm_121' not in patched
    assert 'bare_metal_version >= Version' not in patched


def test_causal_conv1d_architecture_check_rejects_non_t4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cuobjdump 看到 SM80 时必须拒绝上传 runtime喵。"""
    import subprocess

    from scripts import kaggle_teacher_cache

    site_packages = tmp_path / "runtime"
    site_packages.mkdir()
    extension = site_packages / "causal_conv1d_cuda.so"
    extension.write_bytes(b"extension")
    toolchain = tmp_path / "toolchain"
    cuobjdump = toolchain / "nvidia" / "cu13" / "bin" / "cuobjdump"
    cuobjdump.parent.mkdir(parents=True)
    cuobjdump.write_bytes(b"tool")

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        """返回同时含 SM75 与 SM80 的目标清单喵。"""
        assert command[0] == str(cuobjdump)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="elf64lppv8.0.sm_75.cubin\nelf64lppv8.0.sm_80.cubin\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"\('75', '80'\)"):
        kaggle_teacher_cache.validate_causal_conv1d_architectures(
            site_packages,
            toolchain,
        )


def test_tree_bytes_counts_nested_cache_files(tmp_path: Path) -> None:
    """缓存大小限额统计必须覆盖嵌套文件和运行时库喵。"""
    from scripts.kaggle_teacher_cache import tree_bytes

    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "a.bin").write_bytes(b"123")
    (nested / "b.bin").write_bytes(b"45678")
    assert tree_bytes(tmp_path) == 8


def test_model_publish_uses_private_transformers_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """首次发布应创建私有 Transformers Model 和 default instance喵。"""
    from types import SimpleNamespace

    from requests import HTTPError

    from scripts import kaggle_teacher_cache

    class NotFoundResponse:
        """模拟 Kaggle 对未创建私有模型返回 403喵。"""

        status_code = 403

    class FakeApi:
        """记录模型创建与实例创建调用喵。"""

        def __init__(self) -> None:
            self.created_model = False
            self.created_instance = False

        def authenticate(self) -> None:
            """模拟本地凭据认证喵。"""

        def model_get(self, _ref: str):
                """首次返回 404，创建后返回完整 Transformers/default 实例喵。"""
                if not self.created_model:
                    raise HTTPError(response=NotFoundResponse())
                instances = []
                if self.created_instance:
                    instances.append(
                        SimpleNamespace(
                            framework="MODEL_FRAMEWORK_TRANSFORMERS",
                            slug="default",
                            version_number=1,
                            total_uncompressed_bytes=18 * 1024**3,
                        )
                    )
                return SimpleNamespace(instances=instances)

        def model_create_new(self, _folder: str):
            """记录模型创建喵。"""
            self.created_model = True
            return SimpleNamespace(id=1, error="")

        def model_instance_get(self, _ref: str):
            """创建前返回 404，创建后返回 version_number=1喵。"""
            if not self.created_instance:
                raise HTTPError(response=NotFoundResponse())
            return SimpleNamespace(version_number=1)

        def model_instance_create(self, _folder: str, **_kwargs):
            """记录首版上传喵。"""
            self.created_instance = True
            return SimpleNamespace(id=2, error="")

    fake = FakeApi()
    import importlib

    kaggle_api_module = importlib.import_module("kaggle.api.kaggle_api_extended")
    monkeypatch.setattr(kaggle_api_module, "KaggleApi", lambda: fake)
    reference = kaggle_teacher_cache._publish_model("caller", tmp_path)
    assert reference == "caller/qwen3-5-9b-bf16/Transformers/default/1"
    assert fake.created_model is True
    assert fake.created_instance is True
    model_metadata = json.loads(
        (tmp_path / "model-metadata.json").read_text(encoding="utf-8")
    )
    instance_metadata = json.loads(
        (tmp_path / "model-instance-metadata.json").read_text(encoding="utf-8")
    )
    assert model_metadata["isPrivate"] is True
    assert instance_metadata["externalBaseModelUrl"] == ""


def test_runtime_build_reuses_existing_model_without_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """复用模型时只构建缺失 runtime，九 GB 权重路径完全不进入喵。"""
    from scripts import kaggle_teacher_cache

    runtime_calls: list[Path] = []
    published: list[tuple[str, Path, str]] = []
    work_root = tmp_path / "work"

    def fake_build_runtime(directory: Path) -> dict:
        """模拟真实构建器成功创建目录喵。"""
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text("{}\n", encoding="utf-8")
        ptxas = directory / "triton" / "backends" / "nvidia" / "bin" / "ptxas"
        ptxas.parent.mkdir(parents=True)
        ptxas.write_bytes(b"ptxas\n")
        ptxas.chmod(0o755)
        runtime_calls.append(directory)
        return {"format": "runtime"}

    monkeypatch.setattr(
        kaggle_teacher_cache,
        "build_runtime",
        fake_build_runtime,
    )
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "build_model",
        lambda _directory: pytest.fail("复用模型时不应下载模型喵"),
    )
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "_publish_model",
        lambda *_args: pytest.fail("复用模型时不应上传模型喵"),
    )
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "_existing_model_reference",
        lambda _account: "caller/qwen3-5-9b-bf16/Transformers/default/1",
    )
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "_publish_runtime_archive",
        lambda account, archive, format_name: published.append(
            (account, archive, format_name)
        )
        or "caller/moss-teacher-gpu-runtime-v2",
    )
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "time",
        SimpleNamespace(
            time=lambda: 0.0,
            monotonic=lambda: 0.0,
        ),
    )

    assert kaggle_teacher_cache.runtime_build(
        {
            "account": "caller",
            "reuse_runtime": False,
            "reuse_model": True,
            "work_root": str(work_root),
        }
    ) == 0
    assert runtime_calls == [work_root / "runtime"]
    assert len(published) == 1
    account, directory, version_notes = published[0]
    assert account == "caller"
    assert directory == work_root / "runtime-upload" / "runtime.bin"
    assert version_notes.startswith("moss_runtime_sm75_")
    assert ":" not in version_notes


def test_runtime_publish_uses_stable_kagglehub_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """runtime 首次创建和后续版本必须走稳定的 KaggleHub 上传接口喵。"""
    from scripts import kaggle_teacher_cache
    import kagglehub

    calls: list[tuple[str, str, str]] = []

    def fake_upload(
        handle: str,
        local_dataset_dir: str,
        version_notes: str,
    ) -> None:
        """记录稳定上传接口收到的三个参数喵。"""
        calls.append((handle, local_dataset_dir, version_notes))

    monkeypatch.setattr(kagglehub, "dataset_upload", fake_upload)
    publish = tmp_path / "publish"
    publish.mkdir()
    (publish / "runtime.bin").write_bytes(b"MOSS-RUNTIME-TAR-1\n")
    (publish / "dataset-metadata.json").write_text(
        '{"stale": true}\n',
        encoding="utf-8",
    )
    result = kaggle_teacher_cache._publish_runtime(
        "caller",
        publish,
        "repair-runtime-paths",
    )
    assert result == "caller/moss-teacher-gpu-runtime-bf16"
    assert calls == [
        (
            "caller/moss-teacher-gpu-runtime-bf16",
            str(publish),
            "repair-runtime-paths",
        )
    ]
    assert not (publish / "dataset-metadata.json").exists()


def test_runtime_bundle_preserves_internal_package_paths(tmp_path: Path) -> None:
    """runtime 目录必须打成唯一 runtime.bin，并保留包内原始文件名喵。"""
    from scripts.kaggle_teacher_cache import (
        RUNTIME_BUNDLE_MAGIC,
        build_runtime_bundle,
        legacy_archive_member_name,
        validate_archive_member_name,
        verify_runtime_bundle,
    )

    runtime = tmp_path / "runtime"
    package = runtime / "vllm" / "model.py"
    package.parent.mkdir(parents=True)
    package.write_text("VALUE = 1\n", encoding="utf-8")
    resource = (
        runtime
        / "setuptools"
        / "_vendor"
        / "jaraco"
        / "text"
        / "Lorem ipsum.txt"
    )
    resource.parent.mkdir(parents=True)
    resource.write_text("lorem\n", encoding="utf-8")
    metadata = runtime / "torch-2.14.0+cu130.dist-info" / "METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Name: torch\n", encoding="utf-8")
    # Kaggle 拒绝这批方括号成员名，bundle 必须原样保留而不是改名喵。
    bracket = (
        runtime
        / "vllm"
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "configs"
        / (
            "E=128,N=384,device_name=AMD_Instinct_MI300X,"
            "dtype=fp8_w8a8,block_shape=[128,128].json"
        )
    )
    bracket.parent.mkdir(parents=True)
    bracket.write_text("{}\n", encoding="utf-8")
    (runtime / "manifest.json").write_text("{}\n", encoding="utf-8")
    ptxas = runtime / "triton" / "backends" / "nvidia" / "bin" / "ptxas"
    ptxas.parent.mkdir(parents=True)
    ptxas.write_bytes(b"ptxas\n")
    ptxas.chmod(0o755)

    publish = tmp_path / "publish"
    bundle = build_runtime_bundle(runtime, publish)
    assert bundle == publish / "runtime.bin"
    assert sorted(publish.iterdir()) == [bundle]
    info = verify_runtime_bundle(bundle, runtime)
    assert info["files"] == 6
    with bundle.open("rb") as raw:
        assert raw.read(len(RUNTIME_BUNDLE_MAGIC)) == RUNTIME_BUNDLE_MAGIC
        with tarfile.open(fileobj=raw, mode="r:") as payload:
            names = sorted(member.name for member in payload.getmembers())
    assert names == sorted(
        [
            "manifest.json",
            "setuptools/_vendor/jaraco/text/Lorem ipsum.txt",
            "torch-2.14.0+cu130.dist-info/METADATA",
            "triton/backends/nvidia/bin/ptxas",
            "vllm/model.py",
            bracket.relative_to(runtime).as_posix(),
        ]
    )
    with pytest.raises(ValueError, match="非法成员名"):
        validate_archive_member_name("../bad.py")
    assert validate_archive_member_name("bad:name+part.py") == "bad:name+part.py"
    assert legacy_archive_member_name("bad:name+part.py") == "bad_name_part.py"


def test_runtime_archive_materializes_internal_symlinks(tmp_path: Path) -> None:
    """运行时内部库链接应在归档前展开，避免合法 wheel 链接阻断上传喵。"""
    from scripts.kaggle_teacher_cache import materialize_runtime_symlinks

    runtime = tmp_path / "runtime"
    library = runtime / "nvidia" / "cu13" / "lib"
    library.mkdir(parents=True)
    versioned = library / "libcudart.so.13"
    versioned.write_bytes(b"cuda-runtime")
    linker = library / "libcudart.so"
    linker.symlink_to(versioned.name)

    assert materialize_runtime_symlinks(runtime) == 1
    assert not linker.is_symlink()
    assert linker.read_bytes() == b"cuda-runtime"


def test_runtime_archive_rejects_external_symlink(tmp_path: Path) -> None:
    """越出 runtime 根目录的符号链接必须继续被拒绝喵。"""
    from scripts.kaggle_teacher_cache import materialize_runtime_symlinks

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    external = tmp_path / "outside.so"
    external.write_bytes(b"outside")
    (runtime / "outside.so").symlink_to(external)

    with pytest.raises(ValueError, match="越界"):
        materialize_runtime_symlinks(runtime)


def test_runtime_repair_restores_unix_executable_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """修复旧 runtime 时也要恢复 ptxas 的 Unix 执行位喵。"""
    from scripts.kaggle_teacher_cache import extract_runtime_archive

    archive = tmp_path / "runtime.zip"
    executable = "triton/backends/nvidia/bin/ptxas"
    info = zipfile.ZipInfo(executable)
    info.create_system = 3
    info.external_attr = 0o100755 << 16
    with zipfile.ZipFile(archive, "w") as payload:
        payload.writestr("manifest.json", "{}\n")
        payload.writestr(info, b"ptxas\n")

    destination = tmp_path / "runtime"
    observed_modes: dict[str, int] = {}

    def record_chmod(path: Path, mode: int) -> None:
        observed_modes[path.relative_to(destination).as_posix()] = mode

    monkeypatch.setattr(Path, "chmod", record_chmod)
    extract_runtime_archive(archive, destination, report_seconds=0)

    assert observed_modes[executable] == 0o755


def test_repair_runtime_archive_restores_distribution_record_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """旧归档按 RECORD 恢复空格路径、精确预检后再重新打包喵。"""
    from scripts import kaggle_teacher_cache

    legacy = tmp_path / "legacy" / "runtime.zip"
    legacy.parent.mkdir()
    original = "setuptools/_vendor/jaraco/text/Lorem ipsum.txt"
    sanitized = kaggle_teacher_cache.legacy_archive_member_name(original)
    record_original = "setuptools-0.0+cu.dist-info/RECORD"
    record = kaggle_teacher_cache.legacy_archive_member_name(
        record_original
    )
    with zipfile.ZipFile(legacy, "w") as payload:
        payload.writestr("manifest.json", '{"format":"legacy"}\n')
        payload.writestr(record, f"{original},,\n{record_original},,\n")
        payload.writestr(sanitized, "lorem\n")
        ptxas = zipfile.ZipInfo("triton/backends/nvidia/bin/ptxas")
        ptxas.create_system = 3
        ptxas.external_attr = 0o100755 << 16
        payload.writestr(ptxas, b"ptxas\n")
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "_probe_runtime",
        lambda _directory: {"vllm": "0.34.0", "vllm_llm": "LLM"},
    )
    repaired, manifest = kaggle_teacher_cache.repair_runtime_archive(
        legacy,
        tmp_path / "runtime",
        tmp_path / "publish",
    )
    with zipfile.ZipFile(repaired) as payload:
        names = set(payload.namelist())
    assert original in names
    assert sanitized not in names
    assert record_original in names
    assert manifest["repair"]["restored_record_paths"] is True
    runtime = tmp_path / "runtime"
    assert not (runtime / Path(record).parent).exists()
    assert (runtime / Path(record_original)).is_file()


def test_runtime_archive_is_preserved_outside_upload_directory(
    tmp_path: Path,
) -> None:
    """上传器清理上传目录后，独立归档仍可恢复喵。"""
    from scripts.kaggle_teacher_cache import preserve_runtime_archive

    source = tmp_path / "upload" / "runtime.zip"
    source.parent.mkdir()
    source.write_bytes(b"runtime")
    preserved = preserve_runtime_archive(source, tmp_path / "artifact")
    source.unlink()
    assert preserved.read_bytes() == b"runtime"


def test_builder_and_consumer_share_cache_contract() -> None:
    """构建器与 GPU 消费端必须使用同一 slug 和 vLLM 版本喵。"""
    from scripts import kaggle_teacher, kaggle_teacher_cache

    assert kaggle_teacher.GPU_RUNTIME_CACHE_PREFIX == kaggle_teacher_cache.RUNTIME_CACHE_SLUG
    assert kaggle_teacher.GPU_MODEL_SLUG == kaggle_teacher_cache.MODEL_SLUG
    assert kaggle_teacher.GPU_MODEL_CACHE_FORMAT == kaggle_teacher_cache.MODEL_CACHE_FORMAT
    assert kaggle_teacher.GPU_RUNTIME_CACHE_FORMAT == kaggle_teacher_cache.RUNTIME_FORMAT
    assert kaggle_teacher.VLLM_GPU_VERSION == "0.34.0"
    assert kaggle_teacher.GPU_TORCH_VERSION == "2.14.0"


def test_model_snapshot_verifies_tokenizer_bf16_and_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模型缓存必须包含正确 tokenizer、BF16 config 和 index 全部分片喵。"""
    from scripts import kaggle_teacher_cache

    tokenizer = b'{"tokenizer":"cache"}'
    monkeypatch.setattr(
        kaggle_teacher_cache,
        "TOKENIZER_SHA256",
        hashlib.sha256(tokenizer).hexdigest(),
    )
    (tmp_path / "tokenizer.json").write_bytes(tokenizer)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "text_config": {"dtype": "bfloat16"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    manifest = kaggle_teacher_cache.validate_model_snapshot(tmp_path)
    assert manifest["revision"] == kaggle_teacher_cache.MODEL_REVISION
    assert manifest["shards"] == ["model-00001-of-00001.safetensors"]
    assert manifest["bytes"] == len(b"weights")


def test_staged_builder_contains_runtime_config(tmp_path: Path) -> None:
    """Kaggle 无参数启动时必须从嵌入配置进入 CPU 构建模式喵。"""
    from scripts.kaggle_teacher_cache import kernel_metadata, stage_kernel

    source = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_teacher_cache.py"
    stage_kernel(
        tmp_path,
        source,
        kernel_metadata("caller"),
        {"account": "caller", "reuse_runtime": False},
    )
    staged = (tmp_path / "kaggle_teacher_cache.py").read_text(encoding="utf-8")
    ast.parse(staged)
    assert 'RUNTIME_CONFIG_JSON = "{}"' not in staged
    assignment = next(
        line.split("=", 1)[1].strip()
        for line in staged.splitlines()
        if line.startswith("RUNTIME_CONFIG_JSON = ")
    )
    assert json.loads(ast.literal_eval(assignment)) == {
        "account": "caller",
        "reuse_runtime": False,
    }
