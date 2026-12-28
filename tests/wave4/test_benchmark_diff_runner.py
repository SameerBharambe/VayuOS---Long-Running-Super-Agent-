"""Live A/B benchmark diff runner tests (loopback mock only; fixture is not a score)."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from eval.benchmark_diff import (
    BenchmarkInputError,
    BenchmarkUnavailableError,
    is_abstention_answer,
    load_dataset,
    main,
    normalize_text,
    rewrite_query,
    run_benchmark_diff,
    token_f1,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "benchmark_diff_schema_fixture.jsonl"


class _OpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") or "{}"
        server: Any = self.server
        server.requests.append(json.loads(raw))
        payload = {
            "id": "chatcmpl-fixture",
            "model": server.model_id,
            "choices": [{"message": {"role": "assistant", "content": server.content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _OpenAIServer(ThreadingHTTPServer):
    def __init__(self, *, content: str, model_id: str) -> None:
        super().__init__(("127.0.0.1", 0), _OpenAIHandler)
        self.requests: list[dict[str, Any]] = []
        self.content = content
        self.model_id = model_id

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


@contextmanager
def _openai_server(*, content: str = "I don't know.", model_id: str = "fixture-model") -> Iterator[_OpenAIServer]:
    server = _OpenAIServer(content=content, model_id=model_id)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_fixture_is_labeled_and_normalizes_six_rows() -> None:
    fixture_readme = (FIXTURE.parent / "README.md").read_text(encoding="utf-8")
    assert "unit-test fixture" in fixture_readme
    assert "not a benchmark result" in fixture_readme

    rows, dataset_name = load_dataset(FIXTURE)
    assert len(rows) == 6
    assert dataset_name == "mixed:bfcl+generic+locomo+longmemeval"
    datasets = {row.dataset for row in rows}
    assert datasets == {"longmemeval", "generic", "locomo", "bfcl"}

    lme = next(row for row in rows if row.row_id == "lme-fixture-1")
    assert lme.question.startswith("When did")
    assert lme.gold_answers == ["March 2024"]
    assert lme.as_of is not None and lme.as_of.year == 2024
    assert lme.gold_source_ids == ["lme-fixture-1-s1"]
    assert {memory.source_id for memory in lme.memories} == {
        "lme-fixture-1-s1",
        "lme-fixture-1-s2",
    }

    temporal = next(row for row in rows if row.row_id == "gen-fixture-temporal")
    assert temporal.as_of is not None and temporal.as_of.month == 4
    assert len(temporal.edges) == 2
    assert temporal.edges[0].invalid_at is not None
    assert temporal.gold_source_ids == ["gen-e1"]

    unanswerable = next(row for row in rows if row.row_id == "gen-fixture-unanswerable")
    assert unanswerable.unanswerable is True
    assert unanswerable.gold_answers == []

    locomo = next(row for row in rows if row.dataset == "locomo")
    assert locomo.row_id == "locomo-fixture-1#qa0"
    assert locomo.gold_answers == ["adoption agencies"]
    assert locomo.gold_source_ids == ["D1:1"]
    assert locomo.as_of is not None
    assert len(locomo.memories) == 3

    bfcl = next(row for row in rows if row.dataset == "bfcl")
    assert bfcl.gold_answers == ['get_weather(city="Boston")']
    assert any(memory.source_id == "get_weather" for memory in bfcl.memories)


def test_rewrite_and_scoring_helpers_are_deterministic() -> None:
    assert rewrite_query("When did the user move to Lisbon?") == "user move Lisbon"
    assert rewrite_query("What?") == "What?"
    assert normalize_text("The Legacy Vector Store.") == "legacy vector store"
    assert token_f1("legacy vector store", "Legacy vector store") == 1.0
    assert token_f1("nothing relevant", "Legacy vector store") < 0.5
    assert is_abstention_answer("") is True
    assert is_abstention_answer("I don't know.") is True
    assert is_abstention_answer("March 2024") is False


def test_live_ab_diff_runs_both_modes_against_loopback_provider() -> None:
    with _openai_server() as server:
        env = {
            "VAYUOS_LOCAL_BASE_URL": server.base_url,
            "VAYUOS_LOCAL_MODEL": "fixture-model",
        }
        report = run_benchmark_diff(FIXTURE, provider="ollama", mode="both", env=env)

        assert len(server.requests) == 12
        assert report.rows_loaded == 6
        assert report.evaluation_mode == "live_llm"
        assert set(report.modes) == {"baseline", "vayuos"}
        assert len(report.per_row) == 12
        baseline = report.modes["baseline"]
        vayuos = report.modes["vayuos"]
        assert baseline.rows_scored == 6 and baseline.rows_error == 0
        assert vayuos.rows_scored == 6 and vayuos.rows_error == 0
        assert baseline.total_tokens == 108
        assert vayuos.total_tokens == 108
        assert baseline.tokens_saved == 0
        assert baseline.provider_id == "ollama"
        assert baseline.model_id == "fixture-model"
        assert vayuos.provider_id == "ollama"
        assert vayuos.model_id == "fixture-model"
        assert baseline.temporal_accuracy is not None
        assert vayuos.temporal_accuracy is not None
        assert baseline.abstention_accuracy == 1.0
        assert vayuos.abstention_accuracy == 1.0
        assert baseline.citation_hit_rate is not None
        assert vayuos.citation_hit_rate is not None
        assert report.delta is not None
        assert report.delta.accuracy == pytest.approx(
            (vayuos.accuracy or 0.0) - (baseline.accuracy or 0.0), abs=1e-6
        )
        assert report.delta.total_tokens == 0
        assert "Delta (vayuos - baseline)" in report.markdown_table
        assert "| accuracy |" in report.markdown_table
        assert "no scores are hardcoded" in report.notes[0]
        assert all(
            row.provider_id == "ollama" and row.model_id == "fixture-model"
            for row in report.per_row
        )
        rewritten = [
            row.rewritten_query for row in report.per_row if row.mode == "vayuos"
        ]
        assert rewritten and all(query for query in rewritten)


def test_cli_writes_exact_json_report_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results_diff.json"
    with _openai_server() as server:
        monkeypatch.setenv("VAYUOS_LOCAL_BASE_URL", server.base_url)
        monkeypatch.setenv("VAYUOS_LOCAL_MODEL", "fixture-model")
        exit_code = main(
            [
                "--dataset",
                str(FIXTURE),
                "--provider",
                "ollama",
                "--output",
                str(output),
            ]
        )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "VayuOS live A/B benchmark diff" in captured.out
    assert "JSON report written to" in captured.err
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["benchmark"] == "vayu-benchmark-diff"
    assert payload["evaluation_mode"] == "live_llm"
    assert payload["rows_loaded"] == 6
    assert set(payload["modes"]) == {"baseline", "vayuos"}
    assert "markdown_table" in payload


def test_missing_dataset_exits_with_instructions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(BenchmarkInputError) as excinfo:
        load_dataset(missing)
    assert "--dataset" in str(excinfo.value)
    exit_code = main(["--dataset", str(missing), "--provider", "ollama"])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert "Dataset file not found" in captured.err
    assert "--dataset" in captured.err


def test_unconfigured_provider_fails_clearly_without_report(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkInputError) as excinfo:
        run_benchmark_diff(FIXTURE, provider="groq", env={})
    message = str(excinfo.value)
    assert "GROQ_API_KEY" in message
    assert "No live call was made" in message

    with pytest.raises(BenchmarkInputError) as unknown:
        run_benchmark_diff(FIXTURE, provider="no-such-provider", env={})
    assert "Available providers" in str(unknown.value)


def test_unreachable_local_provider_fails_without_fabricating_scores() -> None:
    env = {
        "VAYUOS_LOCAL_BASE_URL": f"http://127.0.0.1:{_closed_port()}/v1",
        "VAYUOS_LOCAL_MODEL": "fixture-model",
    }
    with pytest.raises(BenchmarkUnavailableError) as excinfo:
        run_benchmark_diff(FIXTURE, provider="ollama", mode="baseline", env=env)
    message = str(excinfo.value)
    assert "No live model responses were recorded" in message
    assert "No report was written" in message
