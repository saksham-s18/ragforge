"""Traffic for the rehearsal drills (standard library only; runs inside the network).

drill.py load PREFIX COUNT      ingest the facts below plus COUNT filler documents
drill.py idle SECONDS           wait until nothing is left to index
drill.py facts PREFIX           every fact is found by meaning, and cited
drill.py isolated PREFIX        no fact of PREFIX is visible to this key
drill.py status CODE            a query answers with this HTTP status
drill.py slow-query             one query that takes several seconds succeeds
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = os.environ.get("DRILL_API", "http://api:8000")
KEY = os.environ.get("DRILL_KEY", "")

FACTS = {
    "volcano": (
        "Mount Etna erupts frequently and covers Sicily in ash.",
        "Which volcano is active in Italy?",
    ),
    "coffee": (
        "Espresso is brewed by forcing hot water through finely ground beans.",
        "How do you prepare strong coffee?",
    ),
    "chess": (
        "Castling moves the king two squares towards a rook.",
        "What special move protects the king in chess?",
    ),
    "bridge": (
        "The Golden Gate suspension bridge spans the San Francisco strait.",
        "Which bridge is in California?",
    ),
    "vaccine": (
        "Immunization trains antibodies to recognize a virus.",
        "How does a vaccine prevent disease?",
    ),
    "orchestra": (
        "The conductor leads violins, cellos and trumpets on stage.",
        "Who directs the musicians of a symphony?",
    ),
    "invoice": (
        "Unpaid bills accrue interest after thirty days.",
        "What happens when a customer pays late?",
    ),
    "penguin": (
        "Emperor penguins huddle to survive the Antarctic winter.",
        "How do birds stay warm at the south pole?",
    ),
}


def call(method, path, body=None):
    request = urllib.request.Request(  # noqa: S310
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": KEY},
    )
    try:
        with urllib.request.urlopen(request, timeout=70) as response:  # noqa: S310
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")[:300]


def gauges():
    request = urllib.request.Request(  # noqa: S310
        API + "/metrics",
        headers={
            "Authorization": f"Bearer {os.environ['DRILL_METRICS_TOKEN']}",
            "Accept": "text/plain",
        },
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
        lines = response.read().decode().splitlines()
    return {
        name: float(value)
        for name, _, value in (line.rpartition(" ") for line in lines if line[:1] not in ("#", ""))
    }


def load(prefix, count):
    documents = [(f"{prefix}/{name}.md", text) for name, (text, _) in FACTS.items()]
    documents += [
        (f"{prefix}/filler-{i}.md", f"Inventory record {i}: shelf {i % 7}, box {i * 37 % 1000}.")
        for i in range(int(count))
    ]

    def ingest(document):
        path, content = document
        return call("POST", "/api/v1/ingest", {"source_path": path, "content": content})

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(ingest, documents))
    rejected = [r for r in results if r[0] != 202]
    print(f"{len(results) - len(rejected)} documents accepted")
    return not rejected or print(rejected[:3])


def idle(seconds):
    started = time.monotonic()
    while time.monotonic() - started < float(seconds):
        try:
            now = gauges()
        except OSError as exc:
            now = {"error": str(exc)}
        if (
            now.get("ragforge_backlog_scrape_success") == 1
            and now["ragforge_jobs_unfinished"] == 0
            and now["ragforge_outbox_pending"] == 0
        ):
            print(f"idle after {time.monotonic() - started:.1f}s")
            dead, failed = now["ragforge_outbox_dead_letter"], now["ragforge_jobs_failed"]
            print(f"{dead:.0f} dead letters, {failed:.0f} failed jobs")
            return dead == failed == 0
        time.sleep(0.5)
    print({k: v for k, v in now.items() if "http" not in k})
    return False


def cited(prefix, question):
    code, body = call(
        "POST", "/api/v1/query", {"question": question, "top_k": 20, "search_strategy": "dense"}
    )
    if code != 200:
        raise SystemExit(f"query answered {code}: {body}")
    return [s["source_path"] for s in body["sources"] if s["source_path"].startswith(prefix + "/")]


def facts(prefix):
    missing = [n for n, (_, q) in FACTS.items() if f"{prefix}/{n}.md" not in cited(prefix, q)]
    print(f"{len(FACTS) - len(missing)}/{len(FACTS)} facts found; missing: {missing}")
    return not missing


def isolated(prefix):
    leaked = [n for n, (_, q) in FACTS.items() if cited(prefix, q)]
    print(f"leaked: {leaked}")
    return not leaked


def status(expected):
    code, _ = call("POST", "/api/v1/query", {"question": "Which volcano is active?"})
    print(f"HTTP {code}")
    return code == int(expected)


def slow_query():
    code, body = call("POST", "/api/v1/query", {"question": "SLOW-ANSWER volcano"})
    print(f"HTTP {code}")
    return code == 200 and bool(body["answer"])


COMMANDS = {
    "load": load,
    "idle": idle,
    "facts": facts,
    "isolated": isolated,
    "status": status,
    "slow-query": slow_query,
}
if __name__ == "__main__":
    sys.exit(0 if COMMANDS[sys.argv[1]](*sys.argv[2:]) else 1)
