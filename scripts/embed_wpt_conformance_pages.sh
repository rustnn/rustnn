#!/usr/bin/env bash
# Copy WPT conformance report artifacts into a MkDocs site tree at /wpt-conformance/.
set -euo pipefail

SITE_DIR="${1:-site}"
HTML_SRC="${WPT_HTML:-reports/wpt-conformance.html}"
JSON_SRC="${WPT_JSON:-reports/wpt-conformance.json}"
CANN_STATUS_SRC="${WPT_CANN_STATUS:-reports/cann-device-status.json}"
DEST_DIR="$SITE_DIR/wpt-conformance"

mkdir -p "$DEST_DIR"

if [ -f "$HTML_SRC" ]; then
  cp "$HTML_SRC" "$DEST_DIR/index.html"
  echo "Embedded WPT conformance HTML at $DEST_DIR/index.html"
else
  cat >"$DEST_DIR/index.html" <<'EOF'
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>RustNN WPT Conformance</title>
    <style>
      body { font-family: system-ui, sans-serif; max-width: 720px; margin: 48px auto; padding: 0 16px; color: #102a43; }
      h1 { font-size: 1.5rem; }
      p { line-height: 1.5; }
    </style>
  </head>
  <body>
    <h1>RustNN WPT Conformance</h1>
    <p>No conformance report is available yet. The nightly workflow publishes an updated dashboard here after running the in-repo WPT harness.</p>
  </body>
</html>
EOF
  echo "Wrote placeholder WPT conformance page at $DEST_DIR/index.html"
fi

if [ -f "$JSON_SRC" ]; then
  cp "$JSON_SRC" "$DEST_DIR/conformance.json"
  echo "Embedded WPT conformance JSON at $DEST_DIR/conformance.json"
fi

if [ -f "$CANN_STATUS_SRC" ]; then
  cp "$CANN_STATUS_SRC" "$DEST_DIR/cann-device.json"
  echo "Embedded CANN device status at $DEST_DIR/cann-device.json"
fi

# Add the last valid CANN device run to the dashboard.
python3 - "$DEST_DIR/index.html" "$CANN_STATUS_SRC" <<'PY'
import html
import json
import os
import sys
from datetime import datetime, timezone

page_path, status_path = sys.argv[1:3]
with open(page_path, encoding="utf-8") as f:
    page = f.read()

status = {}
if os.path.exists(status_path):
    with open(status_path, encoding="utf-8") as f:
        status = json.load(f)
if status.get("status") in (None, "skipped"):
    status = {}

def link(text, url):
    text = html.escape(str(text))
    return f'<a href="{html.escape(str(url), quote=True)}">{text}</a>' if url else text

if status:
    state = str(status.get("status", "unknown"))
    device = status.get("device") or {}
    cann = status.get("cann") or {}
    env = [
        str(value) for value in (
            device.get("model"),
            device.get("osBuild") or device.get("softwareVersion"),
            f"API {device['apiVersion']}" if device.get("apiVersion") else None,
            cann.get("version"),
        ) if value and value != "unknown"
    ]
    date = str(status.get("timestamp", ""))
    try:
        stamp = datetime.fromisoformat(date.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        date = stamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        pass
    detail = state + (f" ({' · '.join(env)})" if env else "")
    snippet = (
        f'<p class="hero-meta">CANN device: {link(date, status.get("runUrl"))} '
        f'on {link(str(status.get("commit", "unknown"))[:12], status.get("commitUrl"))} '
        f'— <strong>{html.escape(detail)}</strong></p>'
    )
else:
    snippet = '<p class="hero-meta">CANN device: no device run recorded yet</p>'

if "<!-- CANN_DEVICE_STATUS -->" in page:
    page = page.replace("<!-- CANN_DEVICE_STATUS -->", snippet, 1)
elif '<section class="cards">' in page:
    page = page.replace('<section class="cards">', f'{snippet}\n\n      <section class="cards">', 1)
else:
    page = page.replace("</body>", f"{snippet}\n</body>", 1)

with open(page_path, "w", encoding="utf-8") as f:
    f.write(page)
PY
