"""从版本固定的官方仓库生成本地语料快照。

正文写入被 gitignore 的 ``kb_corpus/official/``；仓库只保留来源清单和
``official_corpus.manifest.json``（URL、revision、sha256、字符数，不含正文）。
脚本只管理 official/ 子目录，不会删除个人笔记语料。
"""

import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
DEFAULT_CATALOG = os.path.join(_KB, "configs", "official_sources.json")
DEFAULT_OUT = os.path.join(_KB, "kb_corpus", "official")
DEFAULT_MANIFEST = os.path.join(_KB, "official_corpus.manifest.json")
ALLOWED_HOSTS = {
    "raw.githubusercontent.com", "hadoop.apache.org", "spark.apache.org",
    "zookeeper.apache.org",
}
SENSITIVE_PATTERNS = {
    "api_key": re.compile(r"api[_-]?key", re.IGNORECASE),
    "password": re.compile(r"password", re.IGNORECASE),
    "secret": re.compile(r"\bsecret\b", re.IGNORECASE),
    "private_key": re.compile(r"private[_ -]?key", re.IGNORECASE),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_catalog(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        catalog = json.load(f)
    if catalog.get("schema_version") != 1:
        raise ValueError(f"不支持的 catalog schema: {catalog.get('schema_version')!r}")
    sources = catalog.get("sources") or []
    required = {"id", "topic", "title", "project", "revision", "license", "url"}
    seen = set()
    for i, source in enumerate(sources):
        missing = required - set(source)
        if missing:
            raise ValueError(f"sources[{i}] 缺字段: {sorted(missing)}")
        if source["id"] in seen:
            raise ValueError(f"重复 source id: {source['id']}")
        seen.add(source["id"])
        parsed = urllib.parse.urlparse(source["url"])
        if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError(f"非白名单官方源: {source['url']}")
        if source["revision"] in {"main", "master", "trunk", "latest"}:
            raise ValueError(f"{source['id']} 未固定 release/tag: {source['revision']}")
    if not sources:
        raise ValueError("catalog 没有 sources")
    return catalog


def _download(url: str, timeout: int) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "knowledge-base-corpus-freezer/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
    except urllib.error.HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}：{url}") from exc
    except urllib.error.URLError as exc:
        raise urllib.error.URLError(f"{url}: {exc.reason}") from exc
    if not data.strip():
        raise ValueError(f"下载为空: {url}")
    return data


class _HtmlTextParser(HTMLParser):
    """提取文档正文文本，丢弃站点导航并保留章节标题。"""

    _SKIP_TAGS = {"aside", "footer", "header", "nav", "script", "style", "noscript"}
    _SKIP_MARKERS = {
        "breadcrumb", "cookie", "footer", "header", "menu", "navbar", "navigation",
        "page-header", "sidebar", "site-nav", "table-of-contents", "toc",
    }
    _BLOCK = {"br", "dd", "div", "li", "p", "pre", "section", "tr"}
    _HEADINGS = {f"h{i}": "#" * i for i in range(1, 7)}
    _VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input",
             "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip_stack = []

    @classmethod
    def _is_skip_container(cls, tag, attrs):
        if tag in cls._SKIP_TAGS:
            return True
        values = " ".join(value for name, value in attrs
                           if name in {"class", "id"} and value).lower()
        tokens = set(re.findall(r"[a-z0-9_-]+", values))
        return bool(tokens & cls._SKIP_MARKERS)

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        parent_skipped = bool(self._skip_stack and self._skip_stack[-1])
        skipped = parent_skipped or self._is_skip_container(tag, attrs)
        if skipped:
            if tag not in self._VOID:
                self._skip_stack.append(True)
            return
        if tag in self._HEADINGS:
            self.parts.append("\n" + self._HEADINGS[tag] + " ")
        elif tag in self._BLOCK:
            self.parts.append("\n")
        if tag not in self._VOID:
            self._skip_stack.append(False)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        tag = tag.lower()
        skipped = self._skip_stack.pop() if self._skip_stack else False
        if skipped:
            return
        if tag in self._HEADINGS or tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not (self._skip_stack and self._skip_stack[-1]):
            self.parts.append(data)


def _normalise_html(raw: bytes, source: dict) -> str:
    parser = _HtmlTextParser()
    parser.feed(raw.decode("utf-8-sig"))
    text = "".join(parser.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return _with_provenance_header(text, source)


def _with_provenance_header(text: str, source: dict) -> str:
    """统一记录来源，避免清洗后的正文失去版本和许可证信息。"""
    header = (
        f"# {source['title']}\n\n"
        f"> Official source: {source['project']}\n"
        f"> Revision: {source['revision']}\n"
        f"> License: {source['license']}\n"
        f"> Upstream: {source['url']}\n\n"
    )
    return header + text + "\n"


def _normalise_markdown(raw: bytes, source: dict) -> str:
    text = raw.decode("utf-8-sig")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 去掉 YAML front matter；权威来源信息由下面的统一头部记录。
    text = re.sub(r"\A---\n.*?\n---\n", "", text, count=1, flags=re.DOTALL)
    # MDX import/export 与纯 JSX 标签对检索无意义；保留标签内的文字。
    text = re.sub(r"(?m)^(?:import|export)\s+.*$", "", text)
    text = re.sub(r"</?[A-Z][^>]*>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return _with_provenance_header(text, source)


def _scan(text: str) -> dict[str, int]:
    return {name: len(pattern.findall(text)) for name, pattern in SENSITIVE_PATTERNS.items()}


def build(catalog_path: str, out_dir: str, manifest_path: str,
          timeout: int, force: bool) -> dict:
    catalog = _load_catalog(catalog_path)
    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    if os.path.exists(out_dir) and not force:
        raise FileExistsError(f"{out_dir} 已存在；确认刷新官方快照请加 --force")

    tmp_dir = tempfile.mkdtemp(prefix="official-corpus-", dir=parent)
    records = []
    try:
        for i, source in enumerate(catalog["sources"], 1):
            raw = _download(source["url"], timeout)
            text = (_normalise_html(raw, source) if source.get("format") == "html"
                    else _normalise_markdown(raw, source))
            rel_path = f"official/{source['topic']}/{source['id']}.md"
            dst = os.path.join(tmp_dir, source["topic"], f"{source['id']}.md")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w", encoding="utf-8") as f:
                f.write(text)
            record = {
                **source,
                "path": rel_path,
                "raw_sha256": _sha256(raw),
                "sha256": _sha256(text.encode("utf-8")),
                "chars": len(text),
                "sensitive_term_counts": _scan(text),
            }
            records.append(record)
            print(f"  [{i:>2}/{len(catalog['sources'])}] {source['id']:<34} {len(text):>8,} chars")

        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.replace(tmp_dir, out_dir)
        tmp_dir = ""
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    by_topic: dict[str, dict[str, int]] = {}
    for record in records:
        stats = by_topic.setdefault(record["topic"], {"files": 0, "chars": 0})
        stats["files"] += 1
        stats["chars"] += record["chars"]
    manifest = {
        "schema_version": 1,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "catalog_sha256": _sha256(json.dumps(catalog, ensure_ascii=False, sort_keys=True).encode("utf-8")),
        "output_root": "kb_corpus/official",
        "totals": {"files": len(records), "chars": sum(r["chars"] for r in records)},
        "per_topic": by_topic,
        "sources": records,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="冻结版本固定的官方文档语料")
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--timeout", type=int, default=45)
    ap.add_argument("--force", action="store_true", help="只替换 kb_corpus/official 子目录")
    ap.add_argument("--validate-only", action="store_true", help="只验证来源清单，不访问网络")
    args = ap.parse_args()
    if args.validate_only:
        catalog = _load_catalog(args.catalog)
        print(f"✅ catalog schema 有效：{len(catalog['sources'])} 个版本固定的官方来源")
        return 0
    try:
        manifest = build(args.catalog, args.out, args.manifest, args.timeout, args.force)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"❌ 官方语料冻结失败：{exc}", file=sys.stderr)
        return 1
    print(f"✅ 官方快照：{manifest['totals']['files']} 文件 / {manifest['totals']['chars']:,} 字符")
    for topic, stats in sorted(manifest["per_topic"].items()):
        print(f"   {topic:<12} {stats['files']:>2} 篇  {stats['chars']:>8,} 字符")
    print(f"   manifest → {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
