"""Wikidata 实体抓取：给提示词提供「有名字、有视觉形象」的实体清单喵。

机制（两步法）：
    1) 按 QID 区间分片扫 P31，只取 (qid, sitelinks)，带索引查询、不排序、不带 label；
       —— 避免 ORDER BY + label 把 WDQS 压到 504 的深分页喵。
    2) 用 VALUES 批量取名字，中文优先、英文兜底，最后转简体喵。
每片扫完立即落盘并写进度，中断后从断点续，不重扫前面的片喵。

输入: 无（联网；Kaggle notebook 里 proxy 传空）
输出: jsonl，每行 {qid, name, sitelinks, type, root}
预期: 同一 QID 跨类型只写一次；瞬时错误无限重试（退避封顶），不算次数；
      非瞬时错误立即抛；Ctrl-C 不吞喵。
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
UA = "moss-image-mini-encoder/0.1 (dataset preparation)"
DEFAULT_PROXY = "http://127.0.0.1:7890"

QID_STEP = 5_000_000
LABEL_BATCH = 400
MAX_EMPTY_SLICES = 3

# 只收锚点实测过的类型：每个 QID 至少被一个锚点的 P31 直接命中喵。
ROOT_TYPES: dict[str, str] = {
    "Q431289": "品牌",
    "Q4830453": "企业",
    "Q386208": "吉祥物",
    "Q76212517": "连锁咖啡店",
    "Q18509232": "快餐连锁餐厅",
    "Q47504516": "饮品店",
    "Q76220181": "冰淇淋连锁店",
    "Q114392939": "饮料品牌",
}
# 企业类里大量没有中文/英文名的空壳条目，抬高门槛压噪声喵。
MIN_SITELINKS = {"Q4830453": 1}

# 瞬时错误：网关抖动/限流/服务端忙，重试有意义；400 等是请求错，立即抛喵。
TRANSIENT_HTTP = frozenset({408, 429, 500, 502, 503, 504})
BASE_WAIT = 5
MAX_WAIT = 60


def _to_simplified(name: str) -> str:
    """繁体名转简体；没装 zhconv 时原样返回喵。"""
    try:
        from zhconv import convert
    except ImportError:
        return name
    return convert(name, "zh-cn")


def _opener(proxy: str) -> urllib.request.OpenerDirector:
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(*handlers)


def _is_transient(exc: Exception) -> bool:
    """判断异常是否值得重试喵。"""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError)):
        return True
    return False


DEFAULT_MAX_RETRIES = 5


def sparql(
    session: urllib.request.OpenerDirector,
    query: str,
    label: str = "",
    timeout: int = 180,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict]:
    """POST 一条 SPARQL，瞬时错误有限重试，返回 bindings 列表喵。

    输入: session、query、label 日志前缀、timeout 单次超时秒、max_retries 重试上限
    输出: [{"item": "...", "name": "...", ...}]
    预期: 408/429/5xx 与连接/超时/JSON 错最多重试 max_retries 次，指数退避封顶 60s
          加抖动，429/503 尊重 Retry-After；重试耗尽抛异常由调用方跳过该片；
          400 等非瞬时错立即抛；Ctrl-C 不吞。
    """
    body = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    req = urllib.request.Request(
        ENDPOINT, data=body,
        headers={"User-Agent": UA, "Accept": "application/sparql-results+json"},
    )
    for attempt in range(1, max_retries + 2):
        try:
            with session.open(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return [{k: v.get("value") for k, v in row.items()}
                    for row in payload["results"]["bindings"]]
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            if not _is_transient(exc) or attempt > max_retries:
                raise
            detail = getattr(exc, "code", "")
            wait = min(BASE_WAIT * (2 ** min(attempt - 1, 6)), MAX_WAIT)
            # 429/503 带 Retry-After 时听服务端的，避免被封 24h 喵
            retry_after = getattr(exc, "headers", {}) or {}
            try:
                if detail in (429, 503) and retry_after.get("Retry-After"):
                    wait = max(wait, float(retry_after["Retry-After"]))
            except (ValueError, TypeError):
                pass
            jitter = random.uniform(0, 1)
            print(f"  [{label or 'sparql'}] 第 {attempt}/{max_retries} 次失败 "
                  f"{type(exc).__name__} {detail}，{wait + jitter:.1f}s 后重试",
                  flush=True)
            time.sleep(wait + jitter)


def fetch_qids(
    session: urllib.request.OpenerDirector,
    type_qid: str,
    min_sitelinks: int,
    cache: Path,
    max_empty: int = MAX_EMPTY_SLICES,
) -> list[tuple[str, int]]:
    """按 QID 区间分片，只取 (qid, sitelinks)，不带名字喵。

    输入: session、type_qid、min_sitelinks 下限、cache 落盘路径、max_empty 连续空片上限
    输出: [(qid, sitelinks), ...]
    预期: 每片扫完立即落盘并写 .progress，中断后从 next_lo 续；
          内存去重防止进程在「写完数据、没写进度」间被杀导致重复追加喵。
    """
    floor = f"FILTER(?n >= {min_sitelinks})" if min_sitelinks else ""
    cache.parent.mkdir(parents=True, exist_ok=True)
    progress_path = cache.with_suffix(".progress")
    found: list[tuple[str, int]] = []
    lo = 0
    if cache.is_file():
        with cache.open("r", encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                found.append((row["qid"], row["sitelinks"]))
        if progress_path.is_file():
            try:
                meta = json.loads(progress_path.read_text(encoding="utf-8"))
                if meta.get("done"):
                    print(f"  [{type_qid}] 读到完整 ID 缓存 {len(found):,}", flush=True)
                    return found
                lo = int(meta.get("next_lo", 0))
                print(f"  [{type_qid}] 读到部分缓存 {len(found):,}，从 QID={lo:,} 续扫", flush=True)
            except Exception:
                lo = 0
        else:
            # 旧格式缓存（无 progress）视为完整，避免从 0 重扫导致缓存翻倍喵
            print(f"  [{type_qid}] 读到旧格式完整缓存 {len(found):,}", flush=True)
            return found

    known = {qid for qid, _ in found}
    empty_streak = 0
    failed: list[int] = []

    def scan_slice(lo: int) -> list[dict] | None:
        """扫一片；重试耗尽返回 None，由调用方记断点跳过，绝不无限卡喵。"""
        hi = lo + QID_STEP
        query = f"""
SELECT ?item ?n WHERE {{
  ?item wdt:P31 wd:{type_qid} .
  ?item wikibase:sitelinks ?n .
  {floor}
  BIND(xsd:integer(STRAFTER(STR(?item), "entity/Q")) AS ?qid)
  FILTER(?qid >= {lo} && ?qid < {hi})
}}
"""
        try:
            return sparql(session, query, label=f"QID {lo:,}-{hi:,}")
        except Exception as exc:
            print(f"  [{type_qid}] QID {lo:,}-{hi:,} 失败跳过，稍后补："
                  f"{type(exc).__name__} {getattr(exc, 'code', '')}", flush=True)
            return None

    while empty_streak < max_empty:
        rows = scan_slice(lo)
        if rows is None:
            failed.append(lo)
            lo += QID_STEP
            continue
        slice_rows = [(row["item"].rsplit("/", 1)[-1], int(row["n"])) for row in rows]
        fresh = [(qid, n) for qid, n in slice_rows if qid not in known]
        known.update(qid for qid, _ in fresh)
        found.extend(fresh)
        empty_streak = 0 if rows else empty_streak + 1
        print(f"  [{type_qid}] QID {lo:,}-{lo + QID_STEP:,} +{len(fresh)} "
              f"累计 {len(found):,}", flush=True)
        lo += QID_STEP
        if fresh:
            with cache.open("a", encoding="utf-8") as fp:
                for qid, n in fresh:
                    fp.write(json.dumps({"qid": qid, "sitelinks": n}) + "\n")
        progress_path.write_text(
            json.dumps({"next_lo": lo, "done": False}), encoding="utf-8"
        )

    # 回头补失败片一次：仍失败的明确列出，不静默、不死卡喵
    still_failed: list[int] = []
    for bad in failed:
        rows = scan_slice(bad)
        if rows is None:
            still_failed.append(bad)
            continue
        slice_rows = [(row["item"].rsplit("/", 1)[-1], int(row["n"])) for row in rows]
        fresh = [(qid, n) for qid, n in slice_rows if qid not in known]
        known.update(qid for qid, _ in fresh)
        found.extend(fresh)
        if fresh:
            with cache.open("a", encoding="utf-8") as fp:
                for qid, n in fresh:
                    fp.write(json.dumps({"qid": qid, "sitelinks": n}) + "\n")
        print(f"  [{type_qid}] 补片 QID {bad:,}-{bad + QID_STEP:,} +{len(fresh)}", flush=True)
    if still_failed:
        print(f"  [{type_qid}] 警告：以下 QID 片补后仍失败，数据不完整："
              f"{[f'{b}-{b + QID_STEP}' for b in still_failed]}", flush=True)

    progress_path.write_text(
        json.dumps({"next_lo": lo, "done": not still_failed}), encoding="utf-8"
    )
    print(f"  [{type_qid}] ID 缓存完成 {len(found):,}"
          f"（失败片 {len(still_failed)}）", flush=True)
    return found


def fetch_labels(
    session: urllib.request.OpenerDirector,
    qids: list[str],
) -> dict[str, str]:
    """用 VALUES 批量取名字，中文优先、英文兜底，最后转简体喵。

    输入: session、qids
    输出: {qid: name}，取不到的略过
    预期: 每批 LABEL_BATCH 个，瞬时错误无限重试
    """
    names: dict[str, str] = {}
    for start in range(0, len(qids), LABEL_BATCH):
        batch = qids[start:start + LABEL_BATCH]
        values = " ".join(f"wd:{qid}" for qid in batch)
        query = f"""
SELECT ?item ?zh ?en ?any WHERE {{
  VALUES ?item {{ {values} }}
  OPTIONAL {{ ?item rdfs:label ?zh FILTER(LANG(?zh) = "zh") }}
  OPTIONAL {{ ?item rdfs:label ?en FILTER(LANG(?en) = "en") }}
  OPTIONAL {{ ?item rdfs:label ?any }}
}}
"""
        rows = sparql(session, query, label=f"label {start}-{start + len(batch)}")
        for row in rows:
            qid = row["item"].rsplit("/", 1)[-1]
            name = row.get("zh") or row.get("en") or row.get("any") or ""
            name = _to_simplified(name.strip())
            if name and name != qid and qid not in names:
                names[qid] = name
        if (start // LABEL_BATCH) % 20 == 0:
            print(f"  label 进度 {start + len(batch):,}/{len(qids):,}", flush=True)
    return names


def already_done(out: Path) -> set[str]:
    """读已抓 QID 集合，供去重喵。坏行跳过不中断。"""
    done: set[str] = set()
    if not out.exists():
        return done
    with out.open("r", encoding="utf-8") as fp:
        for line in fp:
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                continue
    return done


def fetch(out: Path, proxy: str, progress: Path | None = None) -> int:
    """抓全部类型，写 jsonl喵。

    输入: out 输出路径；proxy（notebook 内传空）；progress 保留参数（兼容旧调用）
    输出: 落盘总条数
    预期: 每类型走 QID 分片 + 批量取名两步；缓存断点续；跨类型去重
    """
    session = _opener(proxy)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = already_done(out)
    print(f"已有 {len(seen):,} 条", flush=True)
    started = time.time()
    with out.open("a", encoding="utf-8") as fp:
        for type_qid, root_name in ROOT_TYPES.items():
            cache = out.with_name(f"{out.stem}_{type_qid}_ids.jsonl")
            pairs = fetch_qids(session, type_qid, MIN_SITELINKS.get(type_qid, 0), cache)
            qids = [qid for qid, _ in pairs]
            sits = {qid: n for qid, n in pairs}
            names = fetch_labels(session, qids)
            added = 0
            for qid in qids:
                if qid in seen:
                    continue
                name = names.get(qid)
                if not name or name == qid:
                    continue
                seen.add(qid)
                fp.write(json.dumps({
                    "qid": qid,
                    "name": name,
                    "sitelinks": sits[qid],
                    "type": type_qid,
                    "root": root_name,
                }, ensure_ascii=False) + "\n")
                added += 1
            fp.flush()
            print(f"[{root_name}] 新增 {added:,}，总计 {len(seen):,}，"
                  f"{time.time()-started:.0f}s", flush=True)
    return len(seen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="抓 Wikidata 品牌/吉祥物实体")
    parser.add_argument("--out", type=Path, default=Path("dataset/wikidata/entities.jsonl"))
    parser.add_argument("--proxy", default=DEFAULT_PROXY)
    args = parser.parse_args(argv)
    total = fetch(args.out, args.proxy)
    print(f"完成：{total:,} 条 -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
