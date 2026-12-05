"""
Build the self-contained hosted demo: runs one real CKKS-encrypted federation
with app/engine.py and embeds its round log, trained weights, scaling
statistics and evaluation results into app/static/index.html.

    python app/build_demo.py     ->  app/dist/fedrare_demo.html

The resulting page replays that recorded run and runs the trained model in the
browser. It cannot train live; run app/server.py for that.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from app.engine import FederationEngine  # noqa: E402

SRC = os.path.join(ROOT, "app", "static", "index.html")
OUT = os.path.join(ROOT, "app", "dist", "fedrare_demo.html")
PLACEHOLDER = '<script id="bundle" type="application/json">null</script>'


def main():
    engine = FederationEngine()
    bundle = engine.bundle()
    data = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = open(SRC, encoding="utf-8").read()
    assert PLACEHOLDER in html
    html = html.replace(PLACEHOLDER, f'<script id="bundle" type="application/json">{data}</script>')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(os.path.dirname(OUT), "bundle.json"), "w") as f:
        json.dump(bundle, f)
    print(f"[build_demo] {OUT} ({len(html) // 1024} KB); model round "
          f"{bundle['model']['chosen_round']}, held-out AUROC {bundle['model']['test_auroc']}")


if __name__ == "__main__":
    main()
