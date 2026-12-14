#!/usr/bin/env bash
# Guided live demo against a running API. Press Enter to advance between steps.
#   uv run embedding-api      # in another terminal
#   scripts/demo.sh [URL]
set -euo pipefail
URL="${1:-http://localhost:8000}"
PY="${PYTHON:-python3}"

bold=$'\e[1m'; dim=$'\e[2m'; green=$'\e[32m'; reset=$'\e[0m'
step() { printf "\n%s== %s ==%s\n" "$bold" "$1" "$reset"; }
show() { printf "%s$ %s%s\n" "$dim" "$1" "$reset"; }
pause() { [[ -t 0 ]] && read -r -p "${dim}(enter)${reset}" _ || true; }
post() { curl -s -i "$URL/v1/embed" -H 'content-type: application/json' -d "$1"; }
pretty() { "$PY" -c 'import json,sys
raw = sys.stdin.read(); head, _, body = raw.partition("\r\n\r\n")
print(head.splitlines()[0]); [print(l) for l in head.splitlines() if l.lower().startswith(("x-request-id", "retry-after"))]
d = json.loads(body)
if "embeddings" in d:
    d["embeddings"] = [f"[{v[0]:.4f}, {v[1]:.4f}, ... {len(v)} floats]" if isinstance(v, list) else v[:40] + "..." for v in d["embeddings"]]
print(json.dumps(d, indent=2, ensure_ascii=False))'; }

step "1. Ready? Which model, which revision, which device?"
show "curl $URL/health/ready && curl $URL/v1/models"
curl -s "$URL/health/ready"; echo; curl -s "$URL/v1/models" | "$PY" -m json.tool; pause

step "2. Embed a Danish and an English question"
body='{"texts": ["Hvornår kan jeg gå på pension?", "When can I retire?"], "input_type": "query"}'
show "POST /v1/embed $body"; post "$body" | pretty; pause

step "3. Semantic search, cross-lingual: English/German query -> Danish documents"
"$PY" - "$URL" <<'PY'
import json, sys, urllib.request
url = sys.argv[1]
def embed(texts, kind):
    req = urllib.request.Request(f"{url}/v1/embed", json.dumps({"texts": texts, "input_type": kind}).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req))["embeddings"]
docs = ["Folkepensionsalderen i Danmark er 67 år og stiger gradvist til 70 år i 2040.",
        "Med en ratepension får du udbetalt din opsparing i rater over mindst 10 år.",
        "Invaliditetsdækning giver en månedlig udbetaling, hvis du mister erhvervsevnen.",
        "Kaffe dyrkes primært i tropiske lande som Brasilien og Vietnam."]
D = embed(docs, "passage")
for q in ["What happens if I can no longer work due to illness?", "Ab welchem Alter bekomme ich die dänische Volksrente?",
          "Hvor længe får jeg udbetalt min ratepension?"]:
    qv = embed([q], "query")[0]
    scores = sorted(((sum(a * b for a, b in zip(qv, d)), t) for d, t in zip(D, docs)), reverse=True)
    print(f"\n  Q: {q}")
    for s, t in scores[:2]:
        print(f"     {s:.3f}  {t}")
PY
pause

step "4a. Validation: blank text + unknown field (typo)"
body='{"texts": ["ok", "   "], "normalise": true}'
show "POST /v1/embed $body"; post "$body" | pretty; pause

step "4b. Too long for the model, strict mode -> no silent truncation"
long=$("$PY" -c 'print("Pension er opsparing til alderdommen. " * 120)')
body="{\"texts\": [\"kort\", \"$long\"], \"truncate\": false}"
show "POST /v1/embed {\"texts\": [\"kort\", <~1000 tokens>], \"truncate\": false}"; post "$body" | pretty; pause

step "4c. Same text with truncate=true (default): embedded, truncation reported"
body="{\"texts\": [\"kort\", \"$long\"]}"
post "$body" | pretty; pause

step "5. Observability: Prometheus metrics"
show "curl $URL/metrics | grep embed_"
curl -s "$URL/metrics" | grep -E '^embed_(http_requests_total|errors_total|texts_total|truncated|model_ready|model_info)' | head -20
pause

step "6. Correctness canary: right answers, not just HTTP 200"
show "python scripts/canary.py --url $URL"
"$PY" "$(dirname "$0")/canary.py" --url "$URL"
printf "\n%sDone.%s Swagger UI: %s/docs\n" "$green" "$reset" "$URL"
