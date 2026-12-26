"""Post-deployment verification of a running RAGForge API. Standard library only.

    RAGFORGE_SMOKE_API_KEY=rfk_... RAGFORGE_SMOKE_METRICS_TOKEN=... \
        python deploy/smoke_test.py https://ragforge.example

Use a key of a tenant that exists only for this purpose. The test writes one document and
uploads one file, waits until they are searchable, asks for the document, checks the citation,
deletes both, and checks that they are gone. Where uploads are switched off it checks that they
are refused. Exit code 0 only when every check passed.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid


class Api:
    def __init__(self, base_url: str, key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.key = key

    def call(self, method, path, body=None, headers=None, auth=True):
        """``body``: bytes are sent as they are, anything else as JSON."""
        merged = {"Content-Type": "application/json", **(headers or {})}
        if auth:
            merged["X-API-Key"] = self.key
        request = urllib.request.Request(  # noqa: S310 - operator-supplied base URL
            self.base_url + path,
            method=method,
            data=body if body is None or isinstance(body, bytes) else json.dumps(body).encode(),
            headers=merged,
        )
        try:
            with urllib.request.urlopen(request, timeout=70) as response:  # noqa: S310
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode(errors="replace")


failures = 0


def check(name: str, ok: bool, detail: object = "") -> None:
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  ({str(detail)[:300]})"))


def wait_for_job(api: Api, job_id: str, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    status = "unknown"
    while time.monotonic() < deadline:
        code, text = api.call("GET", f"/api/v1/jobs/{job_id}")
        if code == 200:
            status = json.loads(text)["status"]
            if status in ("completed", "failed"):
                return status
        time.sleep(0.5)
    return f"timeout ({status})"


def check_upload(api: Api, word: str, enabled: bool, index_timeout: float) -> None:
    """A file goes through extraction, storage and indexing, and can be read back."""
    path = f"smoke/{word}.html"
    data = f"<h1>Smoke test file</h1><p>The file says {word}.</p><script>no()</script>".encode()
    query = f"?source_path={path}"
    code, text = api.call("POST", f"/api/v1/ingest/files{query}", data)
    if not enabled:
        check("uploads are switched off", code == 503 and "disabled" in text, f"{code} {text}")
        return
    check("file is accepted", code == 202, f"{code} {text}")
    if code != 202:
        return
    file = json.loads(text)
    status = wait_for_job(api, file["job_id"], index_timeout)
    check("file is indexed", status == "completed", status)
    scope = f"collection_id={file['collection_id']}"
    document = file["document_id"]
    code, text = api.call("GET", f"/api/v1/documents/{document}/chunks?{scope}")
    check("its text is stored without scripts", word in text and "no()" not in text, text)
    code, text = api.call("DELETE", f"/api/v1/ingest/documents/{document}?{scope}")
    check("file is deleted", code == 202, text)
    if code == 202:
        status = wait_for_job(api, json.loads(text)["job_id"], index_timeout)
        check("its vectors are removed", status == "completed", status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url")
    parser.add_argument("--index-timeout", type=float, default=60.0)
    parser.add_argument("--no-llm", action="store_true", help="Skip checks that call the LLM.")
    args = parser.parse_args()
    key = os.environ.get("RAGFORGE_SMOKE_API_KEY")
    if not key:
        print("RAGFORGE_SMOKE_API_KEY is not set", file=sys.stderr)
        return 2
    api = Api(args.base_url, key)
    token = os.environ.get("RAGFORGE_SMOKE_METRICS_TOKEN")

    code, text = api.call("GET", "/health/ready", auth=False)
    check("ready: PostgreSQL (schema current) and Qdrant answer", code == 200, text)
    features = json.loads(text).get("features", {}) if code == 200 else {}
    print("      " + ", ".join(f"{name}: {state}" for name, state in features.items()))
    uploads = features.get("uploads", "enabled")
    check("the container has memory for uploads", uploads != "unavailable", uploads)

    query = {"question": "What is the smoke test code word?", "top_k": 3}
    check(
        "query without key is refused",
        api.call("POST", "/api/v1/query", query, auth=False)[0] == 401,
    )
    wrong = Api(args.base_url, "rfk_0000000000000000_" + "x" * 43)
    check("query with unknown key is refused", wrong.call("POST", "/api/v1/query", query)[0] == 403)
    for path in ("/docs", "/openapi.json"):
        check(f"{path} is not exposed", api.call("GET", path, auth=False)[0] == 404)
    check("metrics need a token", api.call("GET", "/metrics", auth=False)[0] in (401, 404))

    word = f"zebrafinch{uuid.uuid4().hex[:8]}"
    path = f"smoke/{word}.md"
    code, text = api.call(
        "POST",
        "/api/v1/ingest",
        {"source_path": path, "content": f"# Smoke test\n\nThe smoke test code word is {word}."},
    )
    check("document is accepted", code == 202, text)
    if code != 202:
        return 1
    doc = json.loads(text)
    started = time.monotonic()
    status = wait_for_job(api, doc["job_id"], args.index_timeout)
    check(f"document is indexed ({time.monotonic() - started:.1f}s)", status == "completed", status)

    def cited() -> tuple[bool, str]:
        code, text = api.call("POST", "/api/v1/query", query)
        if code != 200:
            return False, f"{code} {text}"
        answer = json.loads(text)
        # The fallback provider hides a primary that is down or no longer serves its model.
        print(f"      answered by {answer['provider']}, model {answer['model']}")
        cites = any(s["source_path"] == path for s in answer["sources"])
        return cites and bool(answer["answer"].strip()), text

    if not args.no_llm:
        found, detail = cited()
        check("answer cites the document", found, detail)

    code, text = api.call(
        "DELETE",
        f"/api/v1/ingest/documents/{doc['document_id']}?collection_id={doc['collection_id']}",
    )
    check("document is deleted", code == 202, text)
    if code == 202:
        job_id = json.loads(text)["job_id"]
        if not args.no_llm:  # effective at once: retrieval is authorized by PostgreSQL
            code, text = api.call("POST", "/api/v1/query", query)
            check("deleted document is not cited", code == 200 and path not in text, text)
        status = wait_for_job(api, job_id, args.index_timeout)
        check("vectors of the deleted document are removed", status == "completed", status)

    check_upload(api, word, uploads != "disabled", args.index_timeout)

    if token:
        code, text = api.call(
            "GET",
            "/metrics",
            auth=False,
            headers={"Authorization": f"Bearer {token}", "Accept": "text/plain"},
        )
        check("metrics report the backlog", "ragforge_backlog_scrape_success 1" in text, code)
    print(f"{'SMOKE TEST FAILED' if failures else 'SMOKE TEST PASSED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
