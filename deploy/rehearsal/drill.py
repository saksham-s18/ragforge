"""Traffic for the rehearsal drills (standard library only; runs inside the network).

drill.py load PREFIX COUNT      ingest the facts below plus COUNT filler documents
drill.py idle SECONDS           wait until nothing is left to index
drill.py facts PREFIX           every fact is found by meaning, and cited
drill.py isolated PREFIX        no fact of PREFIX is visible to this key
drill.py status CODE            a query answers with this HTTP status
drill.py slow-query             one query that takes several seconds succeeds
drill.py llm NAME MODE          provider NAME behaves like MODE from now on (llm_stub.py)
drill.py answers NAME N SECS    N questions at once are answered by NAME, each within SECS
drill.py unanswered CODE        a question gets this error and no answer
drill.py exhausted MOST          questions are answered until the budget ends, at most MOST
drill.py calls NAME MIN MAX     how often NAME was asked since its last MODE
drill.py back NAME SECS         answers come from NAME again within SECS
drill.py backup-age SECONDS     the last backup is known and not older than SECONDS
drill.py gauge NAME VALUE       a metric has this value
drill.py alert CHANNEL TEXT.. SECS  one message with all these texts arrives within SECS
drill.py alerts-once CHANNEL..  no message arrived twice in a channel
drill.py replicas COUNT LIMIT   COUNT API containers together admit LIMIT requests per minute
"""

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

API = os.environ.get("DRILL_API", "http://api:8000")
STUB = "http://llm:8080"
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


def call(method, path, body=None, api=API):
    request = urllib.request.Request(  # noqa: S310
        api + path,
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


def stub(path, method="GET"):
    request = urllib.request.Request(STUB + path, method=method)  # noqa: S310
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
        return json.loads(response.read())


def llm(name, mode):
    stub(f"/mode/{name}/{mode}", "POST")
    return True


def ask(_=None):
    started = time.monotonic()
    code, body = call("POST", "/api/v1/query", {"question": "Which volcano is active?"})
    provider = body["provider"] if code == 200 else None
    return code, provider, time.monotonic() - started


def answers(name, count, seconds):
    with ThreadPoolExecutor(int(count)) as pool:
        results = list(pool.map(ask, range(int(count))))
    slowest = max(r[2] for r in results)
    print(f"{Counter((r[0], r[1]) for r in results)}, slowest {slowest:.1f}s")
    return all(r[:2] == (200, name) for r in results) and slowest <= float(seconds)


def unanswered(expected):
    code, body = call("POST", "/api/v1/query", {"question": "Which volcano is active?"})
    print(f"HTTP {code}: {body}")
    return code == int(expected)


def exhausted(most):
    for answered in range(int(most) + 1):
        code, body = call("POST", "/api/v1/query", {"question": "Which volcano is active?"})
        if code != 200:
            print(f"HTTP {code} after {answered} answers: {body}")
            return answered > 0 and code == 503 and "tomorrow" in body
    print("the budget did not end")
    return False


def calls(name, least, most):
    count = stub("/calls").get(name, 0)
    print(f"{name} was asked {count} times")
    return int(least) <= count <= int(most)


def back(name, seconds):
    started = time.monotonic()
    while time.monotonic() - started < float(seconds):
        code, provider, _ = ask()
        if code != 200:
            print(f"HTTP {code} meanwhile")
            return False
        if provider == name:
            print(f"after {time.monotonic() - started:.0f}s, without an unanswered question")
            return True
        time.sleep(1)
    return False


def gauge(name, expected):
    value = gauges().get(name)
    print(f"{name} {value}")
    return value == float(expected)


def backup_age(seconds):
    now = gauges()
    age = time.time() - now["ragforge_backup_last_success_timestamp_seconds"]
    print(f"{age:.0f}s old, {now['ragforge_backup_last_size_bytes']:.0f} bytes")
    return age <= float(seconds)


def alert(channel, *texts):
    *texts, seconds = texts
    started = time.monotonic()
    while time.monotonic() - started < float(seconds):
        for message in stub(f"/alerts/{channel}"):
            sent = json.dumps(message)
            if all(text in sent for text in texts):
                print(f"received after {time.monotonic() - started:.0f}s")
                return True
        time.sleep(1)
    print(f"received: {json.dumps(stub(f'/alerts/{channel}'))[-1500:]}")
    return False


def alerts_once(*channels):
    sent = Counter(
        f"{channel}: {attachment['title']} {attachment['text']}"
        for channel in channels
        for message in stub(f"/alerts/{channel}")
        for attachment in message["attachments"]
    )
    print(f"{len(sent)} messages, sent twice: {[m for m, n in sent.items() if n > 1]}")
    return len(sent) > 0 and set(sent.values()) == {1}


def replicas(count, limit):
    """Far more requests than allowed, to every container at once."""
    hosts = sorted({info[4][0] for info in socket.getaddrinfo("api", 8000, socket.AF_INET)})
    if len(hosts) != int(count):
        print(f"{len(hosts)} containers")
        return False
    limit = int(limit)

    def request(host):
        return call("GET", f"/api/v1/jobs/{uuid.uuid4()}", api=f"http://{host}:8000")[0]

    started = time.monotonic()
    with ThreadPoolExecutor(32) as pool:
        codes = list(pool.map(request, hosts * (2 * limit // len(hosts))))
    seconds = time.monotonic() - started
    admitted = codes.count(404)
    most = limit * (1 + seconds / 60)  # the allowance grows while the requests arrive
    print(f"{admitted} of {len(codes)} admitted in {seconds:.1f}s, at most {most:.0f} allowed")
    return set(codes) == {404, 429} and 0.9 * limit <= admitted <= most


COMMANDS = {
    "load": load,
    "idle": idle,
    "facts": facts,
    "isolated": isolated,
    "status": status,
    "slow-query": slow_query,
    "llm": llm,
    "answers": answers,
    "unanswered": unanswered,
    "exhausted": exhausted,
    "calls": calls,
    "back": back,
    "backup-age": backup_age,
    "gauge": gauge,
    "alert": alert,
    "alerts-once": alerts_once,
    "replicas": replicas,
}
if __name__ == "__main__":
    sys.exit(0 if COMMANDS[sys.argv[1]](*sys.argv[2:]) else 1)
