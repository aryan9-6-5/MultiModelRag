"""The browser version of the search must rank like the Python version."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.ranking.reranker import Candidate, fuse
from app.retrieval.keyword import KeywordIndex

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
CHUNKS = json.loads((FRONTEND / "sample" / "sample.json").read_text())["chunks"]
QUESTIONS = ["What did the roof repair cost?", "Which month had the most visitors?", "When is it open on Sundays?", "zebra"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_same_order_in_the_browser_and_on_the_server():
    script = f"""
      import {{ fuse, keywordSearch }} from {json.dumps((FRONTEND / 'search.js').as_uri())};
      const chunks = {json.dumps(CHUNKS)}.map((c, i) => ({{ ...c, id: String(i) }}));
      console.log(JSON.stringify({json.dumps(QUESTIONS)}.map((q) => {{
        const hits = keywordSearch(chunks, q, 10);
        return [hits.map((c) => c.id), fuse([hits, [...chunks].reverse()], 3).map((c) => c.id)];
      }})));"""
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    index = KeywordIndex([(str(i), c["text"]) for i, c in enumerate(CHUNKS)])

    def candidate(i: str) -> Candidate:
        return Candidate(i, CHUNKS[int(i)]["modality"], None, text=CHUNKS[int(i)]["text"])

    for question, (hits, fused) in zip(QUESTIONS, json.loads(out.stdout)):
        expected = [i for i, _ in index.search(question, 10)]
        assert hits == expected
        everything = [candidate(str(i)) for i in reversed(range(len(CHUNKS)))]
        assert fused == [c.chunk_id for c in fuse({"k": [candidate(i) for i in expected], "all": everything}, top_k=3)]


def test_the_sample_questions_find_the_right_page():
    index = KeywordIndex([(str(i), c["text"]) for i, c in enumerate(CHUNKS)])
    pages = [CHUNKS[int(index.search(q, 1)[0][0])]["page"] for q in QUESTIONS[:3]]
    assert pages == [2, 1, 1]
