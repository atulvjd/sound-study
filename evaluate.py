"""Run from the repository root with the path to Sound.pdf."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

import main as m


def evaluate(path):
    client = TestClient(m.app)
    response = client.post("/upload", files={"file": Path(path).read_bytes()})
    response.raise_for_status()
    key = response.json()["topicId"]
    print(response.json())
    cases = json.loads(Path("tests/golden.json").read_text())
    counts = [0, 0, 0, 0]
    with m.np.load(m.topic(key)) as data:
        for q, yes, pic in cases:
            v, _, score = m.search(q, data["vectors"])
            sims = data["images"] @ v
            baseline = score >= .55
            initial = m.ART[int(sims.argmax())]["id"] if baseline and max(sims) >= .72 else None
            r = client.post("/chat", json=dict(topicId=key, question=q))
            r.raise_for_status()
            result = r.json()
            image = (result["image"] or {}).get("id")
            actual = [baseline, initial, result["grounded"], image]
            print(q, round(score, 3), actual, result["answer"])
            for i, expected in enumerate([yes, pic, yes, pic]):
                counts[i] += actual[i] == expected
    print("Baseline gate/image and final gate/image:", counts, "out of", len(cases))


if __name__ == "__main__":
    evaluate(sys.argv[1])
