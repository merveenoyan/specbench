from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from speculation_benchmark.backends.llamacpp import (
    LlamaCppServerBackend,
    build_llama_serve_command,
    discover_hf_sidecar_file,
    parse_effective_draft_n_max,
    parse_llama_completion,
    parse_loaded_draft_file,
    parse_nvidia_smi_compute_apps,
    parse_speculation_logs,
    pick_free_port,
)
from speculation_benchmark.config import (
    GenerationConfig,
    ModelSpec,
    ServerConfig,
    select_hf_sidecar_file,
)


def test_command_single_repo_bundled_mtp() -> None:
    model = ModelSpec(model_repo="org/qwen-mtp-GGUF:Q4_K_M")
    server = ServerConfig(port=8091, ctx_size=4096)

    cmd = build_llama_serve_command(model, server, draft_n_max=4, port=8091)

    assert cmd[:4] == ["llama", "serve", "-hf", "org/qwen-mtp-GGUF:Q4_K_M"]
    assert "-hfd" not in cmd
    assert "--spec-type" in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert cmd[cmd.index("--port") + 1] == "8091"
    assert "--no-mmproj" not in cmd


def test_command_single_repo_dflash_auto_sidecar() -> None:
    model = ModelSpec(
        model_repo="meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL",
        spec_type="draft-dflash",
        no_mmproj=True,
    )
    server = ServerConfig(port=8091, ctx_size=16384)

    cmd = build_llama_serve_command(model, server, draft_n_max=8, port=8091)

    assert model.speculator_mode == "bundled"
    assert cmd[cmd.index("-hf") + 1] == "meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL"
    assert "-hfd" not in cmd
    assert "-md" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "8"


def test_command_single_repo_explicit_draft_file() -> None:
    model = ModelSpec(
        model_repo="org/combined-GGUF:Q4_K_XL",
        speculator_file="draft-0.5b-Q8_0.gguf",
    )
    server = ServerConfig(port=8092)

    cmd = build_llama_serve_command(model, server, draft_n_max=8, port=8092)

    assert model.speculator_mode == "same_repo_file"
    assert cmd[cmd.index("-hf") + 1] == "org/combined-GGUF:Q4_K_XL"
    # Strips :quant tag from -hfd so the explicit draft filename matches cleanly.
    assert cmd[cmd.index("-hfd") + 1] == "org/combined-GGUF"
    assert cmd[cmd.index("-md") + 1] == "draft-0.5b-Q8_0.gguf"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-simple"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "8"


def test_command_dual_repo_eagle3() -> None:
    model = ModelSpec(
        model_repo="unsloth/Qwen3-8B-GGUF:Q4_K_M",
        model_file="Qwen3-8B-Q4_K_M.gguf",
        speculator_repo="org/Qwen3-8B-eagle3-GGUF:BF16",
        spec_type="draft-eagle3",
        no_mmproj=True,
    )
    server = ServerConfig(draft_n_min=1, draft_p_min=0.05, extra_args=["--jinja"])

    cmd = build_llama_serve_command(model, server, draft_n_max=6, port=8093)

    assert model.speculator_mode == "separate_repo"
    assert cmd[cmd.index("-hf") + 1] == "unsloth/Qwen3-8B-GGUF:Q4_K_M"
    assert cmd[cmd.index("-hff") + 1] == "Qwen3-8B-Q4_K_M.gguf"
    assert cmd[cmd.index("-hfd") + 1] == "org/Qwen3-8B-eagle3-GGUF:BF16"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-eagle3"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "6"
    assert cmd[cmd.index("--spec-draft-n-min") + 1] == "1"
    assert cmd[cmd.index("--spec-draft-p-min") + 1] == "0.05"
    assert "--no-mmproj" in cmd
    assert cmd[-1] == "--jinja"


def test_command_baseline_zero_draft_tokens() -> None:
    model = ModelSpec(
        model_repo="org/target:Q4_K_M",
        speculator_repo="org/draft:Q8_0",
        spec_type="draft-dflash",
    )
    server = ServerConfig()

    cmd = build_llama_serve_command(model, server, draft_n_max=0, port=8094)

    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert "-hfd" not in cmd
    assert "--spec-draft-n-max" not in cmd


def test_command_ngram_mod_uses_ngram_flag() -> None:
    model = ModelSpec(model_repo="org/target:Q4_K_M", spec_type="ngram-mod")
    server = ServerConfig()

    # For draft_n_max < 48, specbench auto-lowers --spec-ngram-mod-n-min so llama.cpp's default 48 doesn't discard drafts.
    cmd = build_llama_serve_command(model, server, draft_n_max=32, port=8095)
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "32"
    assert cmd[cmd.index("--spec-ngram-mod-n-min") + 1] == "16"
    assert "--spec-draft-n-max" not in cmd

    # For draft_n_max >= 48, llama.cpp's default n_min (48) works as-is.
    cmd_large = build_llama_serve_command(model, server, draft_n_max=64, port=8095)
    assert cmd_large[cmd_large.index("--spec-ngram-mod-n-max") + 1] == "64"
    assert "--spec-ngram-mod-n-min" not in cmd_large

    # Explicit user --spec-ngram-mod-n-min in extra_args is never overridden.
    server_custom = ServerConfig(extra_args=["--spec-ngram-mod-n-min", "8"])
    cmd_custom = build_llama_serve_command(model, server_custom, draft_n_max=16, port=8095)
    assert cmd_custom.count("--spec-ngram-mod-n-min") == 1
    assert cmd_custom[cmd_custom.index("--spec-ngram-mod-n-min") + 1] == "8"


def test_parse_llama_completion_timings() -> None:
    payload = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "def fib(n): ..."},
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 120},
        "timings": {
            "prompt_n": 42,
            "predicted_n": 120,
            "draft_n": 100,
            "draft_n_accepted": 73,
            "prompt_ms": 15.0,
            "predicted_ms": 1200.0,
            "prompt_per_second": 2800.0,
            "predicted_per_second": 100.0,
        },
    }

    resp = parse_llama_completion(payload, latency_s=1.25)

    assert resp.content == "def fib(n): ..."
    assert resp.finish_reason == "stop"
    assert resp.timings.draft_n == 100
    assert resp.timings.draft_n_accepted == 73
    assert resp.timings.acceptance_rate == 0.73
    assert resp.timings.predicted_per_second == 100.0


def test_backend_complete_against_mock_http_server() -> None:
    captured_payloads: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(body)
            response = {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "timings": {
                    "prompt_n": 20,
                    "predicted_n": 40,
                    "draft_n": 32,
                    "draft_n_accepted": 24,
                    "predicted_per_second": 80.0,
                    "prompt_per_second": 400.0,
                },
            }
            raw = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    port = pick_free_port("127.0.0.1")
    httpd = HTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        import httpx

        backend = LlamaCppServerBackend(
            model=ModelSpec(model_repo="org/model:Q4_K_M"),
            server=ServerConfig(host="127.0.0.1", port=port),
        )
        backend._port = port
        backend._client = httpx.Client(timeout=10.0)
        resp = backend.complete(
            [{"role": "user", "content": "hello"}],
            GenerationConfig(
                max_tokens=64,
                temperature=0.0,
                seed=7,
                extra_body={"cache_prompt": True, "stream": True},
            ),
        )
        backend.stop()

        assert resp.timings.acceptance_rate == 0.75
        assert captured_payloads[0]["max_tokens"] == 64
        assert captured_payloads[0]["temperature"] == 0.0
        assert captured_payloads[0]["seed"] == 7
        assert captured_payloads[0]["stream"] is False
        assert captured_payloads[0]["cache_prompt"] is False
        # Do not override model/GGUF sampling defaults unless user sets extra_body
        for key in ("top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty"):
            assert key not in captured_payloads[0]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_parse_nvidia_smi_compute_apps() -> None:
    stdout = "\n".join(
        [
            "1001, 4096",
            "1002, 512",
            "9999, 74293",
            "1003, [N/A]",
        ]
    )
    assert parse_nvidia_smi_compute_apps(stdout, {1001, 1002, 1003}) == 4608.0
    assert parse_nvidia_smi_compute_apps(stdout, {9999}) == 74293.0
    assert parse_nvidia_smi_compute_apps(stdout, {1234}) is None
    assert parse_nvidia_smi_compute_apps("", {1001}) is None


def test_parse_effective_draft_n_max_dflash_clamping() -> None:
    logs_clamped = [
        "common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash'",
        "common_speculative_impl_draft_dflash: - block_size=8, mask_token_id=151665, n_extract=4",
        "common_speculative_impl_draft_dflash: requested draft size (n_max=12, n_min=0) exceeds the trained DFlash block size 8 -- clamping to 7",
    ]
    assert parse_effective_draft_n_max(logs_clamped, requested_draft_n_max=12) == (7, 8)

    # Also clamps via block_size even if warning line is absent.
    assert parse_effective_draft_n_max(["- block_size=8, mask_token_id=1"], requested_draft_n_max=12) == (7, 8)
    # Unclamped when requested <= block_size - 1.
    assert parse_effective_draft_n_max(["- block_size=16, mask_token_id=1"], requested_draft_n_max=12) == (12, 16)
    # Baseline 0 stays 0.
    assert parse_effective_draft_n_max(logs_clamped, requested_draft_n_max=0) == (0, None)


def test_parse_loaded_draft_file_from_logs() -> None:
    direct_logs = [
        "0.00.694 I srv load_model: loading model 'meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL'",
        "0.03.520 I srv load_model: loaded multimodal model, '/cache/mmproj-Muse-Glimmer-30B-Q4_K_M.gguf'",
        "0.04.100 I srv load_model: loading draft model '/home/u/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-30B-GGUF/snapshots/abc/dflash-Muse-Glimmer-30B-Q4_K_M.gguf'",
    ]
    assert parse_loaded_draft_file(direct_logs, spec_type="draft-dflash") == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"

    # Flattened llama.cpp cache filename strips org_repo_ prefix cleanly.
    flattened_logs = [
        "0.02.000 I srv load_model: loading draft model '/home/u/.cache/llama.cpp/meta-models_Muse-Glimmer-30B-GGUF_dflash-Muse-Glimmer-30B-Q4_K_M.gguf'",
    ]
    assert parse_loaded_draft_file(flattened_logs, spec_type="draft-dflash") == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"

    # Fallback to cached sidecar line ignores target model and mmproj.
    cached_logs = [
        "cmn: using cached file: /cache/Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf",
        "cmn: using cached file: /cache/mmproj-Muse-Glimmer-30B-Q4_K_M.gguf",
        "cmn: using cached file (same etag): /cache/meta-models_Muse-Glimmer-30B-GGUF_dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
    ]
    assert parse_loaded_draft_file(cached_logs, spec_type="draft-dflash") == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"

    # In-file bundled MTP does not match as an external draft file.
    in_file_mtp_logs = [
        "cmn: creating MTP draft context against the target model '/cache/Model-Q4_K_M.gguf'",
    ]
    assert parse_loaded_draft_file(in_file_mtp_logs, spec_type="draft-mtp") is None


def test_select_hf_sidecar_file_and_discover(monkeypatch: Any) -> None:
    muse_files = [
        "README.md",
        "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
        "Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf",
        "mmproj-Muse-Glimmer-30B-Q4_K_M.gguf",
        "dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
    ]
    # Single sidecar in repo is selected even when target quant is Q4_K_XL.
    assert (
        select_hf_sidecar_file(muse_files, spec_type="draft-dflash", preferred_quant="Q4_K_XL")
        == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"
    )
    # Non-matching spec type or ngram returns None.
    assert select_hf_sidecar_file(muse_files, spec_type="draft-mtp", preferred_quant="Q4_K_XL") is None
    assert select_hf_sidecar_file(muse_files, spec_type="ngram-mod", preferred_quant="Q4_K_XL") is None

    # Multiple sidecars: prefers target quant match, otherwise falls back to Q8_0/BF16/F16/Q4_K_M.
    multi_files = [
        "dflash-Model-Q4_K_M.gguf",
        "dflash-Model-Q8_0.gguf",
        "dflash-Model-BF16.gguf",
    ]
    assert select_hf_sidecar_file(multi_files, spec_type="draft-dflash", preferred_quant="Q4_K_M") == "dflash-Model-Q4_K_M.gguf"
    assert select_hf_sidecar_file(multi_files, spec_type="draft-dflash", preferred_quant="Q4_K_XL") == "dflash-Model-Q8_0.gguf"

    # Split sidecar shards pick shard 00001.
    shard_files = [
        "eagle3-Model-BF16-00002-of-00002.gguf",
        "eagle3-Model-BF16-00001-of-00002.gguf",
    ]
    assert select_hf_sidecar_file(shard_files, spec_type="draft-eagle3") == "eagle3-Model-BF16-00001-of-00002.gguf"

    # discover_hf_sidecar_file uses HfApi.list_repo_files without touching the network when mocked.
    import huggingface_hub

    class FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def list_repo_files(self, repo_id: str) -> list[str]:
            assert repo_id == "meta-models/Muse-Glimmer-30B-GGUF"
            return muse_files

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    model = ModelSpec(
        model_repo="meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL",
        spec_type="draft-dflash",
    )
    assert discover_hf_sidecar_file(model) == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"


def test_prompt_caching_disabled_and_cache_n_parsed() -> None:
    model = ModelSpec(model_repo="org/target:Q4_K_M")
    server = ServerConfig()
    cmd = build_llama_serve_command(model, server, draft_n_max=0, port=8096)
    assert "--no-cache-prompt" in cmd

    with pytest.raises(ValueError, match="--cache-prompt"):
        build_llama_serve_command(
            model,
            ServerConfig(extra_args=["--cache-prompt"]),
            draft_n_max=0,
            port=8096,
        )

    with pytest.raises(ValueError, match="--cache-reuse"):
        build_llama_serve_command(
            model,
            ServerConfig(extra_args=["--cache-reuse", "256"]),
            draft_n_max=4,
            port=8096,
        )

    # Zero cache-reuse is explicitly permitted.
    cmd_zero_reuse = build_llama_serve_command(
        model,
        ServerConfig(extra_args=["--cache-reuse", "0"]),
        draft_n_max=4,
        port=8096,
    )
    assert "--no-cache-prompt" in cmd_zero_reuse

    resp_from_timings = parse_llama_completion(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "timings": {"prompt_n": 10, "predicted_n": 5, "cache_n": 128},
        },
        latency_s=0.5,
    )
    assert resp_from_timings.timings.cache_n == 128

    resp_from_usage = parse_llama_completion(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": "",
                        "reasoning_content": "Step 1: analyze the prompt carefully.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 64}},
            "timings": {"prompt_n": 36, "predicted_n": 5},
        },
        latency_s=0.5,
    )
    assert resp_from_usage.timings.cache_n == 64
    assert resp_from_usage.reasoning_content == "Step 1: analyze the prompt carefully."
    assert resp_from_usage.full_output == "Step 1: analyze the prompt carefully."


def test_baseline_isolation_strips_extra_spec_args_and_detects_log_violations() -> None:
    model = ModelSpec(
        model_repo="org/target:Q4_K_M",
        speculator_repo="org/draft:Q8_0",
        spec_type="draft-dflash",
    )
    server = ServerConfig(
        extra_args=[
            "--jinja",
            "--spec-type",
            "draft-simple",
            "-hfd",
            "org/leak-draft:Q8_0",
            "-md=leak.gguf",
            "--spec-draft-p-min",
            "0.1",
            "--spec-default",
        ]
    )

    cmd = build_llama_serve_command(model, server, draft_n_max=0, port=8097)
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert cmd.count("--spec-type") == 1
    assert "-hfd" not in cmd
    assert "-md=leak.gguf" not in cmd
    assert "--spec-draft-p-min" not in cmd
    assert "--spec-default" not in cmd
    assert "--jinja" in cmd

    clean_status = parse_speculation_logs(
        [
            "srv load_model: loading model 'org/target:Q4_K_M'",
            "srv load_model: loaded multimodal model, '/cache/mmproj-model.gguf'",
        ],
        requested_spec_type="none",
        requested_draft_n_max=0,
    )
    assert clean_status.warnings == []
    assert clean_status.loaded_draft_file is None

    violated_status = parse_speculation_logs(
        [
            "srv load_model: loading draft model '/cache/dflash-model-Q4_K_M.gguf'",
            "spec init: adding speculative implementation 'draft-dflash'",
        ],
        requested_spec_type="none",
        requested_draft_n_max=0,
    )
    assert len(violated_status.warnings) == 2
    assert violated_status.loaded_draft_file == "dflash-model-Q4_K_M.gguf"

    # Sidecar cached file during n=0 is also caught even with flattened org_repo_ prefix.
    sidecar_leak = parse_speculation_logs(
        [
            "cmn: using cached file: /cache/org_repo_dflash-Model-Q4_K_M.gguf",
        ],
        requested_spec_type="none",
        requested_draft_n_max=0,
    )
    assert sidecar_leak.loaded_draft_file == "dflash-Model-Q4_K_M.gguf"
    assert any("Baseline isolation violation" in w for w in sidecar_leak.warnings)


def test_speculation_activation_chain_clamping_and_silent_fallback() -> None:
    # Fallback chain with both draft-* and ngram-* passes both length flags.
    model = ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash,ngram-mod")
    cmd = build_llama_serve_command(model, ServerConfig(), draft_n_max=10, port=8098)
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "10"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "10"

    # Non-draft clamping (e.g. recurrent rollback n_rs_seq) must NOT corrupt effective_draft_n_max.
    eff, bs = parse_effective_draft_n_max(
        [
            "llama_context: n_rs_seq=4 requested but model does not support recurrent partial rollback; clamping to 0",
            "spec init: adding speculative implementation 'draft-dflash'",
            "spec init: - block_size=16, mask_token_id=151665, n_extract=4",
        ],
        requested_draft_n_max=12,
    )
    assert (eff, bs) == (12, 16)

    # Fixed ngram-cache n_draft=8 is detected whether requested is lower or higher.
    assert parse_effective_draft_n_max(
        ["spec init: - n_draft=8, cache_static=, cache_dynamic="],
        requested_draft_n_max=4,
    ) == (8, None)

    # Clean activation -> verified, no silent fallback.
    ok_status = parse_speculation_logs(
        [
            "spec init: adding speculative implementation 'draft-dflash'",
            "spec init: - block_size=16, mask_token_id=151665, n_extract=4",
            "spec init: - n_max=8, n_min=0, p_min=0.00",
        ],
        requested_spec_type="draft-dflash",
        requested_draft_n_max=8,
    )
    assert ok_status.silent_fallback is False
    assert ok_status.effective_spec_type == "draft-dflash"
    assert ok_status.effective_draft_n_max == 8
    assert ok_status.warnings == []

    # Silent fallback when requested draft-dflash,ngram-mod drops to ngram-mod.
    fallback_chain = parse_speculation_logs(
        [
            "srv load_model: failed to load draft model, '/cache/missing.gguf'",
            "spec init: adding speculative implementation 'ngram-mod'",
        ],
        requested_spec_type="draft-dflash,ngram-mod",
        requested_draft_n_max=8,
    )
    assert fallback_chain.silent_fallback is True
    assert fallback_chain.effective_spec_type == "ngram-mod"
    assert any("Silent fallback" in w for w in fallback_chain.warnings)

    # Silent fallback when startup logs exist but zero speculative implementations activate.
    no_impl = parse_speculation_logs(
        [
            "srv load_model: loading model 'org/target:Q4_K_M'",
            "main: HTTP server is listening",
        ],
        requested_spec_type="draft-mtp",
        requested_draft_n_max=4,
    )
    assert no_impl.silent_fallback is True
    assert no_impl.effective_spec_type == "none"

    # Silent fallback when llama.cpp auto-detects a different spec type than requested.
    mismatch = parse_speculation_logs(
        [
            "spec init: auto-detected speculative type 'draft-simple' from the draft model metadata",
            "spec init: adding speculative implementation 'draft-simple'",
        ],
        requested_spec_type="draft-eagle3",
        requested_draft_n_max=4,
    )
    assert mismatch.silent_fallback is True
    assert mismatch.effective_spec_type == "draft-simple"


def _write_minimal_gguf(
    path: Any,
    *,
    architecture: str = "qwen3",
    file_type: int | None = 15,
    tensors: list[tuple[str, tuple[int, ...], int]] | None = None,
    extra_uint32: dict[str, int] | None = None,
) -> None:
    """Write a minimal spec-compliant GGUF file using `gguf.GGUFWriter`."""
    import gguf
    import numpy as np

    writer = gguf.GGUFWriter(str(path), architecture)
    if file_type is not None:
        writer.add_file_type(gguf.LlamaFileType(file_type))
    for key, val in (extra_uint32 or {}).items():
        writer.add_uint32(key, int(val))

    # Each entry is (name, dims_in_elements, ggml_type_id); block-aligned dims for quantized types.
    tensor_list = tensors or [
        ("blk.0.attn_norm.weight", (256,), int(gguf.GGMLQuantizationType.F32)),
        ("blk.0.attn_q.weight", (2, 256), int(gguf.GGMLQuantizationType.Q4_K)),
        ("output.weight", (2, 256), int(gguf.GGMLQuantizationType.Q6_K)),
    ]
    for name, dims, ggml_type_id in tensor_list:
        qtype = gguf.GGMLQuantizationType(ggml_type_id)
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        if qtype == gguf.GGMLQuantizationType.F32:
            arr = np.zeros(dims, dtype=np.float32)
            writer.add_tensor(name, arr)
        else:
            last_dim = dims[-1]
            assert last_dim % block_size == 0, f"dim {last_dim} must be divisible by {block_size} for {qtype.name}"
            byte_shape = (*dims[:-1], (last_dim // block_size) * type_size)
            arr = np.zeros(byte_shape, dtype=np.uint8)
            writer.add_tensor(name, arr, raw_dtype=qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_inspect_gguf_and_normalize_ftype(tmp_path: Any) -> None:
    from speculation_benchmark.quant import (
        inspect_gguf_file,
        normalize_llama_ftype_name,
        quant_labels_compatible,
    )

    assert normalize_llama_ftype_name("Q4_K - Medium") == "Q4_K_M"
    assert normalize_llama_ftype_name("(guessed) Q4_K - Medium") == "Q4_K_M"
    assert normalize_llama_ftype_name("all F32") == "F32"
    assert normalize_llama_ftype_name("BF16") == "BF16"
    assert normalize_llama_ftype_name("MXFP4 MoE") == "MXFP4_MOE"
    assert normalize_llama_ftype_name("IQ3_S mix - 3.66 bpw") == "IQ3_M"
    assert normalize_llama_ftype_name("IQ4_XS - 4.25 bpw") == "IQ4_XS"
    assert normalize_llama_ftype_name("NVFP4") == "NVFP4"
    assert normalize_llama_ftype_name("F8_E4M3") == "F8_E4M3"
    assert normalize_llama_ftype_name("unknown, may not work") is None

    # Compatible dynamic / alias labels vs real mismatches.
    assert quant_labels_compatible("Q4_K_XL", "Q4_K_M") is True
    assert quant_labels_compatible("UD-Q4_K_XL", "Q4_K_M") is True
    assert quant_labels_compatible("UD-Q8_K_XL", "Q8_0") is True
    assert quant_labels_compatible("FP16", "F16") is True
    assert quant_labels_compatible("FP8", "F8_E4M3") is True
    assert quant_labels_compatible("MXFP4", "MXFP4_MOE") is True
    assert quant_labels_compatible("Q4_K_M", "Q4_K") is True
    assert quant_labels_compatible("Q4_K_S", "Q4_K_M") is False
    assert quant_labels_compatible("Q4_K_XL", "Q8_0") is False
    assert quant_labels_compatible("Q4_K_XL", "BF16") is False
    assert quant_labels_compatible("BF16", "F16") is False

    # 1) Standard Q4_K_M GGUF.
    q4_path = tmp_path / "model-Q4_K_M.gguf"
    _write_minimal_gguf(q4_path, file_type=15)
    q4_info = inspect_gguf_file(q4_path)
    assert q4_info is not None
    assert q4_info.file_type_label == "Q4_K_M"
    assert q4_info.inferred_quant == "Q4_K_M"
    assert q4_info.is_quantized is True
    assert q4_info.header_tensor_mismatch is False
    assert q4_info.weight_tensor_types == {"Q4_K": 1, "Q6_K": 1}

    # 2) Unquantized BF16 GGUF.
    bf16_path = tmp_path / "model.gguf"
    _write_minimal_gguf(
        bf16_path,
        file_type=32,
        tensors=[("blk.0.attn_q.weight", (4, 64), 30)],
    )
    bf16_info = inspect_gguf_file(bf16_path)
    assert bf16_info is not None
    assert bf16_info.inferred_quant == "BF16"
    assert bf16_info.is_quantized is False

    # 3) Missing general.file_type falls back to dominant 2D+ tensor type.
    no_ft_path = tmp_path / "no_ftype.gguf"
    _write_minimal_gguf(
        no_ft_path,
        file_type=None,
        tensors=[
            ("blk.0.norm.weight", (64,), 0),
            ("blk.0.attn_q.weight", (4, 64), 8),  # Q8_0
        ],
    )
    no_ft_info = inspect_gguf_file(no_ft_path)
    assert no_ft_info is not None
    assert no_ft_info.file_type_label is None
    assert no_ft_info.inferred_quant == "Q8_0"
    assert no_ft_info.is_quantized is True

    # 4) Corrupted header claiming BF16 while actual 2D weights are Q4_K.
    bad_hdr_path = tmp_path / "corrupt.gguf"
    _write_minimal_gguf(
        bad_hdr_path,
        file_type=32,  # claims BF16
        tensors=[("blk.0.attn_q.weight", (2, 256), 12)],  # actually Q4_K
    )
    bad_info = inspect_gguf_file(bad_hdr_path)
    assert bad_info is not None
    assert bad_info.header_tensor_mismatch is True
    assert bad_info.inferred_quant == "Q4_K"
    assert bad_info.is_quantized is True

    # 5) Bundled MTP target GGUF with BF16 MTP head inside Q4_K_M target.
    mtp_path = tmp_path / "qwen-mtp-Q4_K_M.gguf"
    _write_minimal_gguf(
        mtp_path,
        file_type=15,
        tensors=[
            ("blk.0.attn_q.weight", (2, 256), 12),      # Q4_K
            ("blk.0.mtp.fc.weight", (4, 64), 30),       # BF16 MTP head
        ],
    )
    mtp_info = inspect_gguf_file(mtp_path)
    assert mtp_info is not None
    assert mtp_info.inferred_quant == "Q4_K_M"
    assert mtp_info.is_quantized is True
    assert mtp_info.mtp_quant == "BF16"
    assert mtp_info.mtp_is_quantized is False


def test_verify_loaded_quantizations_props_gguf_and_logs(tmp_path: Any) -> None:
    from speculation_benchmark.backends.llamacpp import (
        parse_loaded_draft_path,
        parse_loaded_target_path,
        parse_loader_file_types,
        verify_loaded_quantizations,
    )

    target_gguf = tmp_path / "org_repo_Target-Dynamic-Q4_K_XL.gguf"
    draft_gguf = tmp_path / "dflash-Draft-Misnamed-Q8_0.gguf"
    _write_minimal_gguf(target_gguf, file_type=15)  # Q4_K_M
    _write_minimal_gguf(draft_gguf, file_type=15)   # actually Q4_K_M despite Q8_0 in filename

    logs = [
        f"llama_model_loader: loaded meta data with 32 key-value pairs and 500 tensors from {target_gguf} (version GGUF V3)",
        "llama_model_loader: file type   = Q4_K - Medium",
        f"common_speculative_init_result: loading draft model '{draft_gguf}'",
        f"llama_model_loader: loaded meta data with 20 key-value pairs and 58 tensors from {draft_gguf} (version GGUF V3)",
        "llama_model_loader: file type   = Q4_K - Medium",
        "srv load_model: loaded multimodal model, '/cache/mmproj-model-F16.gguf'",
    ]
    assert parse_loaded_target_path(logs) == str(target_gguf)
    assert parse_loaded_draft_path(logs, spec_type="draft-dflash") == str(draft_gguf)
    assert parse_loader_file_types(logs) == ("Q4_K_M", "Q4_K_M")

    t_info, d_info = verify_loaded_quantizations(
        target_path=str(target_gguf),
        props_ftype_raw="Q4_K - Medium",
        props_source="props",
        target_loader_ftype="Q4_K_M",
        draft_path=str(draft_gguf),
        draft_loader_ftype="Q4_K_M",
        draft_n_max=4,
        requested_spec_type="draft-dflash",
        model_repo_base="org/repo",
    )
    assert t_info is not None
    assert t_info.file_name == "Target-Dynamic-Q4_K_XL.gguf"
    assert t_info.verified_quant == "Q4_K_M"
    assert t_info.verified_is_quantized is True
    assert t_info.source == "props+gguf"

    assert d_info is not None
    assert d_info.file_name == "dflash-Draft-Misnamed-Q8_0.gguf"
    assert d_info.verified_quant == "Q4_K_M"
    assert d_info.verified_is_quantized is True
    assert d_info.source == "gguf+loader_log"

    # Bundled in-file MTP inspects target GGUF MTP tensors directly.
    mtp_target = tmp_path / "MTPModel-Q4_K_M.gguf"
    _write_minimal_gguf(
        mtp_target,
        file_type=15,
        tensors=[
            ("blk.0.attn_q.weight", (2, 256), 12),
            ("blk.0.mtp.proj.weight", (4, 64), 30),  # BF16 MTP head
        ],
    )
    t_mtp, d_mtp = verify_loaded_quantizations(
        target_path=str(mtp_target),
        props_ftype_raw="Q4_K - Medium",
        props_source="props",
        draft_n_max=4,
        requested_spec_type="draft-mtp",
        mtp_context_created=True,
    )
    assert t_mtp is not None and t_mtp.verified_quant == "Q4_K_M"
    assert d_mtp is not None and d_mtp.verified_quant == "BF16"
    assert d_mtp.verified_is_quantized is False
    assert d_mtp.source == "target_gguf_mtp"


def test_backend_probes_props_and_models_fallback(tmp_path: Any) -> None:
    import httpx

    target_gguf = tmp_path / "LoadedModel-BF16.gguf"
    _write_minimal_gguf(
        target_gguf,
        file_type=32,
        tensors=[("blk.0.attn_q.weight", (4, 64), 30)],
    )

    mode = {"props_enabled": True}

    class PropsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/props" and mode["props_enabled"]:
                payload = {
                    "model_path": str(target_gguf),
                    "model_ftype": "BF16",
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/v1/models":
                payload = {
                    "object": "list",
                    "data": [{"id": "m", "meta": {"ftype": mode["models_ftype"]}}],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    mode["models_ftype"] = 15  # llama_ftype enum int for MOSTLY_Q4_K_M

    port = pick_free_port("127.0.0.1")
    httpd = HTTPServer(("127.0.0.1", port), PropsHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        from speculation_benchmark.quant import normalize_llama_ftype_name

        backend = LlamaCppServerBackend(
            model=ModelSpec(model_repo="org/model"),
            server=ServerConfig(host="127.0.0.1", port=port),
        )
        backend._port = port
        backend._client = httpx.Client(timeout=5.0)
        assert backend._probe_server_model_props() == (str(target_gguf), "BF16", "props")

        mode["props_enabled"] = False
        path, ftype_raw, src = backend._probe_server_model_props()
        assert (path, ftype_raw, src) == (None, 15, "models_api")
        assert normalize_llama_ftype_name(ftype_raw) == "Q4_K_M"

        mode["models_ftype"] = 0  # ALL_F32 (falsy int must not be dropped)
        path, ftype_raw, src = backend._probe_server_model_props()
        assert (path, ftype_raw, src) == (None, 0, "models_api")
        assert normalize_llama_ftype_name(ftype_raw) == "F32"
        backend.stop()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gguf_speculator_metadata_and_local_discovery(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from speculation_benchmark.backends.llamacpp import discover_local_speculator_model_config
    from speculation_benchmark.quant import inspect_gguf_file

    # DFlash draft GGUF carrying dflash.block_size=8.
    dflash_dir = tmp_path / "llama_cache"
    dflash_dir.mkdir()
    dflash_path = dflash_dir / "org_repo_dflash-Model-Q4_K_M.gguf"
    _write_minimal_gguf(
        dflash_path,
        architecture="qwen3",
        file_type=15,
        extra_uint32={"dflash.block_size": 8},
    )
    info = inspect_gguf_file(dflash_path)
    assert info is not None
    assert info.dflash_block_size == 8

    monkeypatch.setenv("LLAMA_CACHE", str(dflash_dir))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hf_cache"))
    dflash_model = ModelSpec(model_repo="org/repo:Q4_K_M", spec_type="draft-dflash")
    bs, n_mtp, chained = discover_local_speculator_model_config(
        dflash_model,
        detected_speculator_file="dflash-Model-Q4_K_M.gguf",
    )
    assert (bs, n_mtp, chained) == (8, None, False)

    # Separate multi-head MTP draft GGUF in HF Hub cache carrying qwen3.nextn_predict_layers=3.
    hf_cache = tmp_path / "hf_cache"
    snap = hf_cache / "models--org--draft-mtp" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    mtp_path = snap / "mtp-head-Q8_0.gguf"
    _write_minimal_gguf(
        mtp_path,
        architecture="qwen3",
        file_type=7,
        extra_uint32={"qwen3.nextn_predict_layers": 3},
    )
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_cache))
    mtp_model = ModelSpec(
        model_repo="org/target:Q4_K_M",
        speculator_repo="org/draft-mtp:Q8_0",
        speculator_file="mtp-head-Q8_0.gguf",
        spec_type="draft-mtp",
    )
    bs2, n_mtp2, chained2 = discover_local_speculator_model_config(mtp_model)
    assert (bs2, n_mtp2, chained2) == (None, 3, True)







