"""Wikidata 两步法抓取的单元测试：瞬时重试、非瞬时直抛、Ctrl-C、退避封顶、去重。"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from moss_small_encoder.sources import wikidata


class _Resp:
    """伪 HTTP 响应，支持 with 与 read 喵。"""

    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def read(self) -> bytes:
        return self._data


class _Session:
    """伪 session，open 返回预设响应或抛异常喵。"""

    def __init__(self, results: list) -> None:
        self.results = results
        self.calls = 0

    def open(self, req, timeout):
        r = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        if isinstance(r, BaseException):
            raise r
        return r


def _ok_bindings(count: int = 1) -> _Resp:
    bindings = [{"item": {"value": f"Q{i}"}} for i in range(count)]
    return _Resp({"results": {"bindings": bindings}})


def test_sparql_retry_transient_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """瞬时 502 重试若干次后成功，不抛异常喵。"""
    session = _Session([
        HTTPError("http", 502, "Bad Gateway", {}, None),
        HTTPError("http", 502, "Bad Gateway", {}, None),
        HTTPError("http", 502, "Bad Gateway", {}, None),
        _ok_bindings(),
    ])
    monkeypatch.setattr(wikidata.time, "sleep", lambda s: None)
    monkeypatch.setattr(wikidata.random, "uniform", lambda a, b: 0.0)

    rows = wikidata.sparql(session, "SELECT", label="test")

    assert rows == [{"item": "Q0"}]
    assert session.calls == 4


def test_sparql_nontransient_raises_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    """400 语法错立即抛，不空转重试喵。"""
    session = _Session([HTTPError("http", 400, "Bad Request", {}, None)])
    monkeypatch.setattr(wikidata.time, "sleep", lambda s: None)

    with pytest.raises(HTTPError):
        wikidata.sparql(session, "SELECT")
    assert session.calls == 1


def test_sparql_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C 不被吞掉，立即退出喵。"""
    session = _Session([KeyboardInterrupt()])
    monkeypatch.setattr(wikidata.time, "sleep", lambda s: None)

    with pytest.raises(KeyboardInterrupt):
        wikidata.sparql(session, "SELECT")


def test_sparql_backoff_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """退避指数增长但封顶 60 秒，不会无限涨喵。"""
    sleeps: list[float] = []
    monkeypatch.setattr(wikidata.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(wikidata.random, "uniform", lambda a, b: 0.0)
    session = _Session([HTTPError("http", 503, "Unavailable", {}, None)] * 8 + [KeyboardInterrupt()])

    with pytest.raises(KeyboardInterrupt):
        wikidata.sparql(session, "SELECT")

    assert sleeps == [5, 10, 20, 40, 60, 60, 60, 60]


def test_fetch_qids_resume_from_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """有 done 缓存时直接读回，不重扫喵。"""
    cache = tmp_path / "ids.jsonl"
    cache.write_text('{"qid":"Q1","sitelinks":5}\n', encoding="utf-8")
    cache.with_suffix(".progress").write_text(
        '{"next_lo": 5000000, "done": true}', encoding="utf-8"
    )
    monkeypatch.setattr(wikidata, "sparql", lambda *a, **k: pytest.fail("不该重扫"))

    pairs = wikidata.fetch_qids(None, "Q1", 0, cache)

    assert pairs == [("Q1", 5)]


def test_fetch_qids_writes_progress(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """每片扫完写进度，fresh 行落盘喵。"""
    cache = tmp_path / "ids.jsonl"
    states = {"n": 0}

    def fake_sparql(session, query, label=""):
        states["n"] += 1
        if states["n"] <= 3:
            return [{"item": "http://www.wikidata.org/entity/Q1", "n": "5"}]
        return []

    monkeypatch.setattr(wikidata, "sparql", fake_sparql)
    wikidata.fetch_qids(None, "Q1", 0, cache, max_empty=1)

    assert cache.read_text(encoding="utf-8").count("Q1") >= 1
    meta = cache.with_suffix(".progress").read_text(encoding="utf-8")
    assert '"done": true' in meta


def test_already_done_skips_bad_lines(tmp_path: Path) -> None:
    """坏行跳过，QID 正常读回喵。"""
    out = tmp_path / "entities.jsonl"
    out.write_text('{"qid":"Q1"}\n坏行\n{"qid":"Q2"}\n', encoding="utf-8")
    assert wikidata.already_done(out) == {"Q1", "Q2"}
