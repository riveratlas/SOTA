"""Offline unit tests for River Atlas automated arXiv radar."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from arxiv_radar import parse_atom_feed, render_radar_markdown

SAMPLE_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2612.12345v1</id>
    <published>2026-12-30T18:00:00Z</published>
    <title>  Scaling Vision
      Transformers Safely  </title>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
  </entry>
</feed>
"""


def test_parse_atom_feed_normalizes_id_and_whitespace() -> None:
    papers = parse_atom_feed(SAMPLE_ATOM, "cs.CV", "Computer Vision")
    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "2612.12345"
    assert paper.title == "Scaling Vision Transformers Safely"
    assert paper.published == "2026-12-30"
    assert paper.authors == ["Ada Lovelace", "Alan Turing"]
    assert paper.url == "https://arxiv.org/abs/2612.12345"


def test_render_radar_markdown_is_deterministic() -> None:
    papers = parse_atom_feed(SAMPLE_ATOM, "cs.CV", "Computer Vision")
    md1 = render_radar_markdown({"cs.CV": papers})
    md2 = render_radar_markdown({"cs.CV": papers})
    assert md1 == md2
    assert "[`2612.12345`](https://arxiv.org/abs/2612.12345)" in md1
    assert "Scaling Vision Transformers Safely" in md1
