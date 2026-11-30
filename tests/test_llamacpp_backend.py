from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from speculation_benchmark.backends.llamacpp import (
    LlamaCppServerBackend,
    build_llama_serve_command,
    discover_hf_sidecar_file,
    parse_effective_draft_n_max,
    parse_llama_completion,
    parse_loaded_draft_file,
    parse_nvidia_smi_compute_apps,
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

    cmd = build_llama_serve_command(model, server, draft_n_max=32, port=8095)

    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "32"
    assert "--spec-draft-n-max" not in cmd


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
            GenerationConfig(max_tokens=64, temperature=0.0, seed=7),
        )
        backend.stop()

        assert resp.timings.acceptance_rate == 0.75
        assert captured_payloads[0]["max_tokens"] == 64
        assert captured_payloads[0]["temperature"] == 0.0
        assert captured_payloads[0]["seed"] == 7
        assert captured_payloads[0]["stream"] is False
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



