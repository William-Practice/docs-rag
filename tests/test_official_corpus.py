"""官方语料冻结器的离线自检，不访问 GitHub。"""

import json
import os
import sys
import tempfile

_KB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _KB)

import tools.make_official_corpus as freezer


def main():
    catalog = freezer._load_catalog(freezer.DEFAULT_CATALOG)
    assert len(catalog["sources"]) == 17
    assert all(source["revision"] not in {"main", "master", "trunk", "latest"}
               for source in catalog["sources"])

    source = catalog["sources"][0]
    raw = b"---\ntitle: ignored\n---\nimport X from 'x'\n# Body\n<Component>Kafka</Component>\n"
    normalized = freezer._normalise_markdown(raw, source)
    assert "title: ignored" not in normalized
    assert "import X" not in normalized
    assert "<Component>" not in normalized
    assert "# Body" in normalized and "Kafka" in normalized
    assert source["revision"] in normalized and source["url"] in normalized

    html_source = {**source, "title": "HTML doc", "format": "html",
                   "url": "https://spark.apache.org/docs/4.3.0/example.html"}
    html = (b"<div class='sidebar'><div>nested menu</div>site menu</div><main><h1>Guide</h1>"
            b"<div class='toc'>toc</div><h2>Watermark</h2><p>Watermark&nbsp;details</p>"
            b"<script>bad()</script></main>")
    html_text = freezer._normalise_html(html, html_source)
    assert "site menu" not in html_text and "nested menu" not in html_text
    assert "toc" not in html_text and "bad()" not in html_text
    assert "Watermark details" in html_text and "# Guide" in html_text and "## Watermark" in html_text

    original_download = freezer._download
    freezer._download = lambda _url, _timeout: b"# Official body\n"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "official")
            manifest_path = os.path.join(tmp, "manifest.json")
            small_catalog_path = os.path.join(tmp, "catalog.json")
            small_catalog = {"schema_version": 1, "sources": [source]}
            with open(small_catalog_path, "w", encoding="utf-8") as fh:
                json.dump(small_catalog, fh)
            manifest = freezer.build(small_catalog_path, out_dir, manifest_path, 1, False)
            assert manifest["totals"] == {"files": 1, "chars": manifest["sources"][0]["chars"]}
            assert os.path.isfile(os.path.join(out_dir, "kafka", "kafka-design.md"))
            with open(manifest_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            assert saved["sources"][0]["raw_sha256"]
            assert saved["sources"][0]["sha256"]
    finally:
        freezer._download = original_download

    print("✅ 官方语料冻结器离线自检通过：catalog / MDX 清洗 / manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
