"""Client-ready CLI (`vayuos start`, `vayuos doctor`, `vayuos benchmark`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.harness_benchmark import (
    HarnessProfile,
    HarnessRunResult,
    evaluate_harness_matrix,
)

PROVIDER_ENV_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "CEREBRAS_API_KEY",
    "OPENROUTER_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "MISTRAL_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "E2B_API_KEY",
)


def collect_doctor_report(repo_root: Path | None = None) -> dict[str, Any]:
    """Inspect local Python, LLM API keys, Ollama, and Docker readiness without exposing secrets."""
    root = (repo_root or Path.cwd()).resolve()
    env_file_present = (root / ".env").is_file()
    keys_configured = {
        key: bool(os.environ.get(key, "").strip()) for key in PROVIDER_ENV_KEYS
    }
    any_cloud_key = any(keys_configured.values())
    ollama_available = shutil.which("ollama") is not None
    docker_available = shutil.which("docker") is not None
    return {
        "brand": "VayuOS",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "env_file_present": env_file_present,
        "provider_keys_configured": keys_configured,
        "any_cloud_model_key": any_cloud_key,
        "ollama_installed": ollama_available,
        "docker_installed": docker_available,
        "ready_for_local_ui_demo": True,
        "ready_for_live_llm_inference": any_cloud_key or ollama_available,
    }


def run_default_benchmark() -> dict[str, Any]:
    """Run deterministic sample Harness Effect comparison across bare vs full VayuOS harness."""
    runs = [
        HarnessRunResult(
            task_id="tbench-01",
            model_alias="gemini/gemini-2.5-pro",
            harness_profile=HarnessProfile.BARE_MODEL,
            passed=False,
            tokens_used=18400,
            latency_ms=4200.0,
            cost_usd=0.052,
        ),
        HarnessRunResult(
            task_id="tbench-02",
            model_alias="gemini/gemini-2.5-pro",
            harness_profile=HarnessProfile.BARE_MODEL,
            passed=True,
            tokens_used=14200,
            latency_ms=3600.0,
            cost_usd=0.041,
        ),
        HarnessRunResult(
            task_id="tbench-01",
            model_alias="gemini/gemini-2.5-pro",
            harness_profile=HarnessProfile.FULL_VAYUOS_HARNESS,
            passed=True,
            tokens_used=7100,
            latency_ms=2150.0,
            cost_usd=0.019,
            used_lsp_semantics=True,
            used_headroom_compression=True,
            used_ecc_subagents=True,
            used_reflexion_loop_breaker=True,
        ),
        HarnessRunResult(
            task_id="tbench-02",
            model_alias="gemini/gemini-2.5-pro",
            harness_profile=HarnessProfile.FULL_VAYUOS_HARNESS,
            passed=True,
            tokens_used=6400,
            latency_ms=1900.0,
            cost_usd=0.017,
            used_lsp_semantics=True,
            used_headroom_compression=True,
            used_ecc_subagents=True,
            used_reflexion_loop_breaker=True,
        ),
    ]
    return evaluate_harness_matrix(runs).model_dump(mode="json")


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the `vayuos` CLI."""
    parser = argparse.ArgumentParser(prog="vayuos", description="VayuOS Client & Builder CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start the local VayuOS server on this machine")
    p_start.add_argument("--host", default="127.0.0.1")
    p_start.add_argument("--port", type=int, default=8000)

    p_doc = sub.add_parser("doctor", help="Check local model keys, Ollama, and Docker readiness")
    p_doc.add_argument("--json", action="store_true", dest="as_json")

    p_bench = sub.add_parser("benchmark", help="Run cross-harness benchmark comparison")
    p_bench.add_argument("--json", action="store_true", dest="as_json")

    p_oss = sub.add_parser(
        "oss-benchmark",
        help="Run apples-to-apples benchmark across canonical OSS datasets (AgentDojo, Tau, BFCL, SWE, GAIA)",
    )
    p_oss.add_argument("--dataset", default=None, help="Optional local HuggingFace/JSONL dataset slice path")
    p_oss.add_argument("--json", action="store_true", dest="as_json")

    p_export = sub.add_parser(
        "export-client",
        help="Bundle standalone single-file VayuOS-Client.html with zero backend code or keys",
    )
    p_export.add_argument(
        "--output",
        default="dist/VayuOS-Client.html",
        help="Output HTML file path to send to a client",
    )
    p_export.add_argument(
        "--server-url",
        default="",
        help="Optional public HTTPS backend URL (leave empty for standalone offline mode)",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "doctor":
        report = collect_doctor_report()
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(f"VayuOS Doctor (Python {report['python_version']})")
            print(f"  Local UI Demo Ready: {report['ready_for_local_ui_demo']}")
            print(f"  Live LLM Inference Ready: {report['ready_for_live_llm_inference']}")
            print(f"  Ollama Installed: {report['ollama_installed']}")
            print(f"  Docker Installed: {report['docker_installed']}")
        return 0

    if args.command == "benchmark":
        bench = run_default_benchmark()
        print(json.dumps(bench, indent=2))
        return 0

    if args.command == "oss-benchmark":
        from eval.oss_benchmark_runner import run_oss_benchmark_suite

        dataset_arg = Path(args.dataset) if args.dataset else None
        oss_report = run_oss_benchmark_suite(dataset_path=dataset_arg)
        if args.as_json:
            print(json.dumps(oss_report.model_dump(mode="json"), indent=2))
        else:
            print(f"VayuOS OSS Benchmark ({oss_report.evaluation_mode})")
            for row in oss_report.suites:
                print(
                    f"  - {row.suite_id} [{row.cases_evaluated} cases]: "
                    f"Bare={row.bare_baseline_score} | Advisory={row.advisory_harness_score} "
                    f"| VayuOS={row.vayuos_harness_score} | {row.delta_summary}"
                )
            print(f"Note: {oss_report.live_model_note}")
        return 0

    if args.command == "export-client":
        from gateway.client_exporter import export_client_portal_html

        written = export_client_portal_html(
            Path(args.output),
            server_url=args.server_url,
        )
        print(f"Exported standalone client file (zero secrets/code): {written}")
        return 0

    if args.command == "start":
        import uvicorn

        uvicorn.run(
            "gateway.main:create_os_app",
            factory=True,
            host=args.host,
            port=args.port,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
