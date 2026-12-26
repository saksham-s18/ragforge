"""File uploads for the rehearsal drills; runs in the production image, inside the network.

uploads.py formats PREFIX       PDF, DOCX and HTML are stored, indexed, found and cited
uploads.py refused              damaged, disguised, oversized and hostile files
uploads.py scope                DRILL_KEY may query but not upload
uploads.py disabled             uploads are switched off, everything else works
uploads.py flood                one tenant sends far too much; DRILL_OTHER_KEY is served
uploads.py pressure [preview]   files made to use all memory, large files and questions at once
uploads.py leave                a client that goes away ends its extraction
uploads.py slow PAGES STATUS    one upload that takes seconds is answered with STATUS
uploads.py wait-running         until an extraction runs
"""

import http.client
import io
import json
import os
import sys
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor

from drill import KEY, call, gauges

OTHER = os.environ.get("DRILL_OTHER_KEY", "")
HOST = "api"
MB = 1024 * 1024


def pdf(pages):
    """A PDF of pages of text lines (written by hand: the image has no PDF writer)."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids = []
    for lines in pages:
        text = "BT /F1 10 Tf 12 TL 60 760 Td " + " ".join(f"({x}) Tj T*" for x in lines) + " ET"
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(text), text.encode()))
        kids.append(len(objects) + 1)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % len(objects)
        )
    names = " ".join(f"{kid} 0 R" for kid in kids).encode()
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (names, len(kids))
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer << /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    return bytes(out + b"startxref\n%d\n%%%%EOF\n" % start)


def docx(paragraphs, filler=b"", padding_mb=0):
    import docx as library

    document = library.Document()
    document.core_properties.title = "Rehearsal"
    document.add_heading("Animals", 1)
    for text in paragraphs:
        document.add_paragraph(text)
    table = document.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (("City", "Limit"), ("Berlin", "140")), strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    plain, output = io.BytesIO(), io.BytesIO()
    document.save(plain)
    with (
        zipfile.ZipFile(plain) as source,
        zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for name in source.namelist():
            content = source.read(name)
            if name == "word/document.xml":
                content = content.replace(b"<w:sectPr", filler + b"<w:sectPr", 1)
            archive.writestr(name, content)
        if padding_mb:
            with archive.open("word/media/image1.png", "w") as entry:
                for _ in range(padding_mb):
                    entry.write(bytes(MB))
    return output.getvalue()


def slow_pdf(pages, seed=0):
    line = "The quarterly report of section {} describes invoice {} in every detail."
    return pdf([[line.format(p, seed * 1000 + i) for i in range(55)] for p in range(int(pages))])


def upload(path, data, key=KEY, *, chunked=False, preview=False, headers=None):
    """Status, body and headers. ``chunked`` does not announce the size."""
    connection = http.client.HTTPConnection(HOST, 8000, timeout=150)
    route = "/api/v1/documents/preview" if preview else "/api/v1/ingest/files"
    name = "file_name" if preview else "source_path"
    url = f"{route}?{urllib.parse.urlencode({name: path})}"
    body = (data[i : i + 65536] for i in range(0, len(data), 65536)) if chunked else data
    try:
        connection.request(
            "POST", url, body, {"X-API-Key": key, **(headers or {})}, encode_chunked=chunked
        )
        response = connection.getresponse()
        text = response.read().decode()
    finally:
        connection.close()
    try:
        return response.status, json.loads(text), dict(response.headers)
    except ValueError:
        return response.status, text, dict(response.headers)


def metric(name):
    return gauges().get(name, 0.0)


def expect(name, ok, detail=""):
    print(f"{'ok ' if ok else 'BAD'} {name} {'' if ok else str(detail)[:300]}")
    return bool(ok)


def finished(job_id, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        code, job = call("GET", f"/api/v1/jobs/{job_id}")
        if code == 200 and job["status"] in ("completed", "failed"):
            return job["status"]
        time.sleep(0.3)
    return "timeout"


def formats(prefix):
    lighthouse = "The lighthouse keeper paints the tower white every seventh spring."
    files = {
        f"{prefix}/lighthouse.pdf": (
            pdf([["Harbour manual"], [lighthouse], ["Nothing else."]]),
            "How often does the lighthouse get new paint?",
            "seventh spring",
        ),
        f"{prefix}/badger.docx": (
            docx(["Badgers dig setts with up to fifty entrances."]),
            "What do badgers dig and how many entrances does it have?",
            "fifty entrances",
        ),
        f"{prefix}/saffron.html": (
            b"<html><head><title>Spices</title><script>steal()</script></head><body><h1>Saffron"
            b"</h1><p>Saffron is picked by hand from crocus flowers at dawn.</p></body></html>",
            "How is saffron harvested?",
            "crocus flowers",
        ),
    }
    good = True
    for path, (data, question, words) in files.items():
        code, answer, _ = upload(path, data)
        if not expect(f"{path} accepted", code == 202, (code, answer)):
            good = False
            continue
        good &= expect("  indexed", finished(answer["job_id"]) == "completed")
        document = answer["document_id"]
        code, chunks = call("GET", f"/api/v1/documents/{document}/chunks")
        text = " ".join(c["content"] for c in chunks) if code == 200 else ""
        good &= expect("  stored", words in " ".join(text.split()) and "steal" not in text, chunks)
        code, answered = call("POST", "/api/v1/query", {"question": question, "top_k": 5})
        sources = answered["sources"] if code == 200 else []
        cited = next((s for s in sources if s["source_path"] == path), None)
        good &= expect("  cited", cited is not None, answered)
        if cited and path.endswith(".pdf"):
            good &= expect("  with its page", cited["page_number"] in (1, 2), cited)
        code, again, _ = upload(path, data)
        same = code == 202 and again["status"] == "skipped" and again["document_id"] == document
        good &= expect("  unchanged file is recognized", same, again)
    code, listed = call("GET", "/api/v1/documents?limit=200")
    paths = {d["source_path"] for d in listed["documents"]} if code == 200 else set()
    return expect("listed", set(files) <= paths, paths) and good


def refused():
    before = gauges()
    many_runs = b"<w:p>" + b"<w:r/>" * 12_000_000 + b"</w:p>"
    bomb = docx([], padding_mb=201)
    memory = docx([], many_runs)
    paragraphs = b"<p>a</p>" * 60_000
    valid = docx(["x"])
    cases = [
        ("damaged PDF", "a.pdf", b"%PDF-1.7\nnothing", 422),
        ("cut-off PDF", "a.pdf", slow_pdf(2)[:900], 422),
        ("damaged DOCX", "a.docx", b"PK\x03\x04nothing", 422),
        ("cut-off DOCX", "a.docx", valid[: len(valid) // 2], 422),
        ("HTML without text", "a.html", b"<html><script>x()</script></html>", 422),
        ("binary HTML", "a.html", b"\x00\x01\x02" * 100, 415),
        ("PDF named DOCX", "a.docx", slow_pdf(1), 415),
        ("unknown type", "a.exe", b"MZ", 415),
        ("empty file", "a.pdf", b"", 422),
        ("control character in the name", "a\nb.pdf", b"x", 422),
        ("decompression bomb", "a.docx", bomb, 413),
        (f"{len(memory) // 1024} KB that need over 1 GB", "a.docx", memory, 413),
        ("too many paragraphs", "a.html", paragraphs, 413),
        ("11 MB", "a.pdf", b"%PDF-" + b"x" * 11 * MB, 413),
    ]
    good = True
    for name, path, data, status in cases:
        started = time.monotonic()
        code, answer, _ = upload(path, data)
        detail = f"{name}: {code} in {time.monotonic() - started:.1f}s"
        good &= expect(detail, code == status, answer)
    code, answer, _ = upload("a.pdf", b"%PDF-" + b"x" * 11 * MB, chunked=True)
    good &= expect("11 MB, size not announced", code == 413, answer)
    code, answer, _ = upload("../../etc/passwd.html", b"<p>harmless</p>", preview=True)
    good &= expect("a path is only a name", code == 200, answer)
    code, answer, _ = upload("a.html", b"<p>x</p>", key="")
    good &= expect("without a key", code == 401, answer)
    now = gauges()
    limit = now["ragforge_extraction_memory_limit_bytes"]
    outcome = 'ragforge_extractions_total{outcome="memory"}'
    good &= expect("memory limit is counted", now.get(outcome, 0) > before.get(outcome, 0))
    peak = now["ragforge_extraction_peak_memory_bytes"]
    good &= expect(f"peak {peak / MB:.0f} of {limit / MB:.0f} MB", 0 < peak <= limit)
    return good


def scope():
    code, _ = call("POST", "/api/v1/query", {"question": "x"})
    return expect("may query", code == 200, code) & expect(
        "may not upload", upload("a.html", b"<p>x</p>")[0] == 403
    )


def disabled():
    started = time.monotonic()
    good = True
    for preview in (False, True):
        code, answer, _ = upload("a.pdf", b"%PDF-" + b"x" * 5 * MB, preview=preview)
        good &= expect("file refused", (code, answer) == (503, {"detail": OFF}), answer)
    good &= expect(f"in {time.monotonic() - started:.1f}s", time.monotonic() - started < 5)
    good &= expect("a key is still needed", upload("a.pdf", b"x", key="")[0] == 401)
    code, answer = call("POST", "/api/v1/query", {"question": "How is saffron harvested?"})
    good &= expect("questions are answered", code == 200 and answer["answer"], answer)
    body = {"source_path": "disabled/text.md", "content": "Text without a file."}
    good &= expect("text is accepted", call("POST", "/api/v1/ingest", body)[0] == 202)
    code, ready = call("GET", "/health/ready")
    good &= expect("ready, and says so", code == 200 and ready["features"]["uploads"] == "disabled")
    return good


OFF = "File uploads are disabled."


def flood():
    """12 files at once from one tenant, while the other one uploads and asks questions."""
    files = [slow_pdf(25, seed) for seed in range(12)]
    with ThreadPoolExecutor(16) as pool:
        flooding = [pool.submit(upload, f"flood/{i}.pdf", data) for i, data in enumerate(files)]
        time.sleep(1.0)
        busy = metric("ragforge_extraction_running")
        started = time.monotonic()
        code, answer, _ = upload("calm/a.html", b"<h1>Calm</h1><p>Tenant B</p>", key=OTHER)
        seconds = time.monotonic() - started
        good = expect(f"the other tenant is served in {seconds:.1f}s", code == 202, answer)
        latency = []
        while not all(f.done() for f in flooding):
            started = time.monotonic()
            code, answer = call("POST", "/api/v1/query", {"question": "Which volcano erupts?"})
            latency.append(time.monotonic() - started)
            good &= code == 200 or expect("query during the flood", False, answer)
            time.sleep(0.2)
        results = [f.result() for f in flooding]
    codes = sorted(code for code, _, _ in results)
    good &= expect(f"extractions ran ({busy:.0f})", busy >= 1)
    good &= expect(f"answers: {codes}", set(codes) == {202, 429}, results)
    waits = [h.get("retry-after") for code, _, h in results if code != 202]
    good &= expect("every refusal says when to retry", all(waits))
    good &= expect(f"{len(latency)} queries, slowest {max(latency):.1f}s", max(latency) < 15)
    # What was refused can be sent again.
    for i, (code, _, _) in enumerate(results):
        if code == 429:
            good &= upload(f"flood/{i}.pdf", files[i])[0] == 202
            break
    return good


def pressure(mode="ingest"):
    """What two tenants can do at worst: hungry files, files of almost 10 MB and long questions.

    ``preview`` does the same to the API without leaving a backlog to the indexer.
    """
    preview = mode == "preview"
    accepted = 200 if preview else 202
    hungry = docx([], b"<w:p>" + b"<w:r/>" * 6_000_000 + b"</w:p>")
    # Many blocks: the largest result that the API itself has to hold.
    wide = b"<p>" + b"</p><p>".join(b"word %d" % i for i in range(49_000)) + b"</p>"
    large = b"<!--" + b"a" * int(4.9 * MB) + b"--><p>large</p>" + b" " * int(4.9 * MB)
    allowed, good = {accepted, 413, 429, 503}, True
    with ThreadPoolExecutor(24) as pool:
        uploads = [
            pool.submit(upload, f"pressure/{name}-{i}.{kind}", data, key=key, preview=preview)
            for i in range(3)
            for key in (KEY, OTHER)
            for name, kind, data in (
                ("a", "docx", hungry),
                ("b", "html", wide),
                ("c", "html", large),
            )
        ]
        asked = 0
        while not all(f.done() for f in uploads) and asked < 200:
            question = {"question": "Which volcano erupts? " * 150}
            answers = [pool.submit(call, "POST", "/api/v1/query", question) for _ in range(6)]
            failed = [f.result() for f in answers if f.result()[0] != 200]
            good &= not failed or expect("questions are answered", False, failed)
            asked += len(answers)
        codes = sorted(f.result()[0] for f in uploads)
    good &= expect(f"{asked} questions answered; uploads: {codes}", set(codes) <= allowed)
    return expect("some files were processed", {accepted, 413} <= set(codes), codes) and good


def leave():
    data = slow_pdf(150)
    outcome = 'ragforge_extractions_total{outcome="cancelled"}'
    before = metric(outcome)
    connection = http.client.HTTPConnection(HOST, 8000, timeout=30)
    path = "/api/v1/ingest/files?source_path=leave/a.pdf"
    connection.request("POST", path, data, {"X-API-Key": KEY})
    good = wait_running()
    connection.close()
    started = time.monotonic()
    while metric("ragforge_extraction_running") and time.monotonic() - started < 20:
        time.sleep(0.1)
    seconds = time.monotonic() - started
    good &= expect(f"extraction ended {seconds:.1f}s after the client left", seconds < 5)
    good &= expect("counted as cancelled", metric(outcome) == before + 1)
    code, listed = call("GET", "/api/v1/documents?limit=200")
    paths = [d["source_path"] for d in listed["documents"]]
    return expect("nothing was stored", code == 200 and "leave/a.pdf" not in paths) and good


def slow(pages, status):
    try:
        code, answer, _ = upload(f"slow/{pages}.pdf", slow_pdf(pages))
    except (OSError, http.client.HTTPException) as exc:
        code, answer = 0, type(exc).__name__
    return expect(f"answered with {code}", str(code) in status.split("|"), answer)


def wait_running():
    for _ in range(150):
        if metric("ragforge_extraction_running"):
            return expect("an extraction runs", True)
        time.sleep(0.1)
    return expect("an extraction runs", False)


COMMANDS = {
    "formats": formats,
    "refused": refused,
    "scope": scope,
    "disabled": disabled,
    "flood": flood,
    "pressure": pressure,
    "leave": leave,
    "slow": slow,
    "wait-running": wait_running,
}
if __name__ == "__main__":
    sys.exit(0 if COMMANDS[sys.argv[1]](*sys.argv[2:]) else 1)
