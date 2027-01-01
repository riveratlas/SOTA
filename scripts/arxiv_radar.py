"""Fetch latest AI/ML preprints from the official arXiv API for River Atlas SOTA."""

from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ARXIV_API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "riveratlas-sota-radar/1.0 (+https://github.com/riveratlas/SOTA)"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

DOMAINS: tuple[tuple[str, str, str], ...] = (
    ("cs.CV", "Computer Vision", "https://github.com/riveratlas/Computer-Vision"),
    ("cs.CL", "Natural Language Processing", "https://github.com/riveratlas/Natural-Language-Processing"),
    ("cs.LG", "Machine Learning & Generative", "https://github.com/riveratlas/Generative-Models"),
    ("cs.AI", "Multimodal & General AI", "https://github.com/riveratlas/Multimodal-Models"),
    ("cs.RO", "Reinforcement Learning & Robotics", "https://github.com/riveratlas/Reinforcement-Learning"),
    ("cs.SD", "Speech & Audio", "https://github.com/riveratlas/Speech-Recognition"),
)

_ID_RE = re.compile(r"arxiv\.org/abs/([^v]+?)(?:v\d+)?$", re.IGNORECASE)


@dataclass(frozen=True)
class ArxivPaper:
    """Single verified arXiv record extracted from the official Atom feed."""

    arxiv_id: str
    title: str
    authors: list[str]
    published: str
    category: str
    domain_label: str
    url: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_whitespace(text: str) -> str:
    return " ".join(text.split())


def parse_atom_feed(xml_text: str, category: str, domain_label: str) -> list[ArxivPaper]:
    """Parse an arXiv Atom XML response into deterministic :class:`ArxivPaper` items."""
    root = ET.fromstring(xml_text)
    papers: list[ArxivPaper] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        match = _ID_RE.search(raw_id)
        arxiv_id = match.group(1) if match else raw_id.rsplit("/", 1)[-1]
        if not arxiv_id:
            continue

        title = _clean_whitespace(
            entry.findtext("atom:title", default="", namespaces=ATOM_NS) or ""
        )
        if not title:
            continue

        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "")[:10]
        authors = [
            _clean_whitespace(a.text or "")
            for a in entry.findall("atom:author/atom:name", ATOM_NS)
            if (a.text or "").strip()
        ]
        url = f"https://arxiv.org/abs/{arxiv_id}"
        papers.append(
            ArxivPaper(
                arxiv_id=arxiv_id,
                title=title,
                authors=authors[:5],
                published=published,
                category=category,
                domain_label=domain_label,
                url=url,
            )
        )

    return sorted(papers, key=lambda p: (p.published, p.arxiv_id), reverse=True)


def fetch_category_feed(category: str, max_results: int = 5, timeout: float = 20.0) -> str:
    """Query the official arXiv Atom API for the newest papers in ``category``."""
    params = urlencode(
        {
            "search_query": f"cat:{category}",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "start": 0,
            "max_results": max_results,
        }
    )
    req = Request(f"{ARXIV_API_URL}?{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return str(resp.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Failed to query arXiv for {category}: {exc}") from exc


def render_radar_markdown(grouped: dict[str, list[ArxivPaper]]) -> str:
    """Render deterministic Markdown research radar (no volatile run timestamps)."""
    total = sum(len(items) for items in grouped.values())
    latest_date = max(
        (p.published for items in grouped.values() for p in items if p.published),
        default="—",
    )

    lines = [
        "# River Atlas — Automated arXiv AI/ML Research Radar",
        "",
        "> Automatically synced from the official [arXiv API](https://info.arxiv.org/help/api/index.html) across all six River Atlas domains. Commits occur **only** when new preprints appear.",
        "",
        f"- **Tracked domains:** {len(DOMAINS)}",
        f"- **Latest preprints listed:** {total}",
        f"- **Most recent submission date:** `{latest_date}`",
        f"- **Machine-readable feed:** [`data/arxiv_radar.json`](data/arxiv_radar.json)",
        "",
    ]

    for cat, label, repo_url in DOMAINS:
        papers = grouped.get(cat, [])
        lines.append(f"## {label} (`{cat}`)")
        lines.append("")
        lines.append(f"Domain catalog: [`{repo_url.rsplit('/', 1)[-1]}`]({repo_url})")
        lines.append("")
        lines.append("| Submitted | arXiv ID | Paper Title | Authors |")
        lines.append("|---|---|---|---|")
        for p in papers:
            safe_title = p.title.replace("|", r"\|")
            author_str = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
            safe_authors = author_str.replace("|", r"\|")
            lines.append(
                f"| {p.published} | [`{p.arxiv_id}`]({p.url}) | {safe_title} | {safe_authors} |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync latest arXiv papers for River Atlas.")
    parser.add_argument("--per-domain", type=int, default=5)
    parser.add_argument("--json-out", default="data/arxiv_radar.json")
    parser.add_argument("--md-out", default="RADAR.md")
    args = parser.parse_args(argv)

    grouped: dict[str, list[ArxivPaper]] = {}
    for idx, (cat, label, _) in enumerate(DOMAINS):
        if idx > 0:
            time.sleep(1.0)
        xml_text = fetch_category_feed(cat, max_results=args.per_domain)
        grouped[cat] = parse_atom_feed(xml_text, cat, label)

    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "https://export.arxiv.org/api/query",
        "domains": {
            cat: [p.to_dict() for p in grouped.get(cat, [])]
            for cat, _, _ in DOMAINS
        },
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    Path(args.md_out).write_text(render_radar_markdown(grouped), encoding="utf-8")

    total = sum(len(v) for v in grouped.values())
    print(f"Synced {total} latest arXiv papers across {len(DOMAINS)} domains.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
