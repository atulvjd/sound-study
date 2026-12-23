"""Evaluate answer decisions and caption matches against the sample Sound.pdf."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import main


def evaluate(path):
    client = TestClient(main.app)
    upload = client.post("/upload", files={"file": Path(path).read_bytes()})
    upload.raise_for_status()
    key = upload.json()["topicId"]
    print(upload.json())
    cases = json.loads(Path("tests/golden.json").read_text())
    counts = [0, 0]
    for q, answer, figure in cases:
        r = client.post("/chat", json=dict(topicId=key, question=q))
        r.raise_for_status()
        result = r.json()
        item = result["image"]
        title = item["title"] if item else None
        correct = figure in title if figure and title else figure == title
        counts[0] += result["grounded"] == answer
        counts[1] += correct
        print(q, result["grounded"], title, result["answer"][:75])
    print("Answer decision and figure matches:", counts, "out of", len(cases))


if __name__ == "__main__":
    evaluate(sys.argv[1])
