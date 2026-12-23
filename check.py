import json
from pathlib import Path

root = Path("docs")
js = (root / "results.js").read_text(encoding="utf8")
data = json.loads(js.removeprefix("const results = ").removesuffix(";"))
m, rows = data["metrics"], data["options"]
assert len(rows) == 3
assert all(len(row) == 3 and all(row) for row in rows)
assert all(.5 < v <= 1 for v in m.values())
assert "results.js" in (root / "index.html").read_text(encoding="utf8")
print("Verified review-transfer")
