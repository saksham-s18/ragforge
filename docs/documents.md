# Documents and cited answers

How files become searchable text, and how answers refer back to them. For users of the API and
for operators.

## Uploading a file

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/ingest/files?source_path=policies/travel.pdf&title=Travel%20policy" \
  -H "X-API-Key: $KEY" -H "Content-Type: application/octet-stream" --data-binary @travel.pdf
```

The body is the file itself; `source_path` identifies the document and its extension names the
format. The answer (202) comes when the file has been extracted and stored in PostgreSQL. Indexing
follows in the background; `GET /api/v1/jobs/{job_id}` shows its progress.

| Format | Kept | Not kept |
|---|---|---|
| PDF | pages, headings (by font size and outline), paragraphs, lists, tables, two-column order, turned pages | images; tables without lines whose columns interleave can become plain text |
| DOCX | headings, lists, tables with merged cells, title and dates | page numbers: Word files do not contain them |
| HTML | headings, lists, tables, links' text | scripts, styles, navigation; nothing is ever fetched |
| Markdown, text | headings, tables, paragraphs | |

- An unchanged file is answered with `skipped` and not parsed again. `force=true` processes it
  again. A changed setting or extractor version is noticed too.
- A changed file replaces its predecessor only when its new chunks are completely indexed.
- Upload the same `source_path` to replace a document, `DELETE /api/v1/ingest/documents/{id}` to
  remove it.

### Limits

Each file is parsed in a process of its own that has no secrets and can be killed.

| Setting | Default | When exceeded |
|---|---|---|
| `RAGFORGE_EXTRACTION_MAX_FILE_BYTES` | 10 MiB | 413 |
| `RAGFORGE_EXTRACTION_MAX_PAGES` | 500 | 413 |
| `RAGFORGE_EXTRACTION_TIMEOUT_SECONDS` | 120 | process killed, 422 |
| `RAGFORGE_EXTRACTION_MAX_MEMORY_MB` | 1024 | file refused |
| `RAGFORGE_EXTRACTION_MAX_CONCURRENT`, `..._MAX_WAITING` | 2, 8 | 503, try again later |

Other file types, and files whose content contradicts their extension, are answered with 415;
damaged or encrypted ones with 422 and the reason.

The memory limit is enforced by the kernel on Linux only; on Windows only the timeout protects.
Real reports of 30 to 130 pages took 8 to 23 seconds and up to 121 MB. The production compose file
gives the API 1 GB: raise `RAGFORGE_API_MEMORY` or lower the limit if strangers upload files.
The body size limit `RAGFORGE_MAX_REQUEST_BODY_BYTES` and the reverse proxy must allow the file.

### Scanned pages

Pages without text are reported as a warning. Recognition is off by default. To use it, install
`ragforge[ocr]` and set `RAGFORGE_OCR_ENABLED=true`; at most `RAGFORGE_OCR_MAX_PAGES` (20) pages per
document are recognized. The models are part of the package, nothing is downloaded. The container
image does not contain them.

## Looking at the result

```bash
ragforge documents inspect travel.pdf     # pages, headings, tables, warnings
ragforge documents tables travel.pdf      # tables as recognized
ragforge documents chunks travel.pdf --page 3
```

Nothing is stored or sent. `POST /api/v1/documents/preview?file_name=travel.pdf` does the same
through the API. What is stored: `GET /api/v1/documents`, `/documents/{id}` and
`/documents/{id}/chunks` (scope `query`), for example with `?chunk_id=` of a citation.

Chunks follow the structure: a chunk does not cross a section, begins with the title and headings
it stands under, and a long table is divided between rows with its header repeated. On real reports
this raised the share of questions whose answer is in the first five chunks from 65 % to 79 %
([measurements](evaluation.md#real-documents)). Text sent to `POST /api/v1/ingest` is chunked as
before. Documents ingested earlier keep their chunks until they are uploaded again.

## Answers with citations

`RAGFORGE_RAG_PROMPT_VERSION=2` asks the model to cite. The response of `POST /api/v1/query` then has
three more fields:

```json
{
  "answer": "Flights over six hours may be booked in premium economy [2].",
  "status": "answered",
  "citations": [{"number": 2, "document_title": "Travel policy", "source_path": "policies/travel.pdf",
                 "page_number": 3, "section_path": ["Flights", "Classes"], "chunk_id": "..."}],
  "claims": [{"text": "Flights over six hours may be booked in premium economy.",
              "status": "supported", "citations": [2], "evidence": [2]}]
}
```

- `status`: `answered`, `partial`, `conflicting` (documents contradict each other) or `insufficient`
  (refused; no citations). It is what the model says about its answer.
- `citations` are built from the retrieved chunks, not from the model's words. A number that was not
  given to the model is removed, so a citation cannot name an invented document or page.
- `claims` compares every sentence with the documents: `supported`, `weak` (similar words, or no
  citation that supports it), `unsupported`, `contradictory`. By default words, numbers and
  negation are compared. `RAGFORGE_CLAIM_VERIFICATION=llm` asks the model instead, with one more
  paid call per answer.
- `RAGFORGE_WITHHOLD_UNSUPPORTED_ANSWERS=true` refuses if no claim has any support.

**These checks are warning signs, not proof.** Comparing words calls some correct paraphrases weak. A
claim is `supported` if one document supports it, even if another one disagrees. In the evaluation,
the model sometimes answered from an outdated document although a newer one was in the context
([results](evaluation.md#real-answers)). Delete superseded documents rather than relying on the
model to notice.

## Text in documents is data

Document text is enclosed in a marker it cannot forge, invisible characters are removed, and the
model is told, before and after the documents, not to follow instructions in it. No prompt makes this
certain: an earlier wording of prompt 2 failed against three of five attacks
([test](evaluation.md#real-answers)). What holds regardless of the model: an answer can only cite
chunks of the caller's tenant and collection, and RAGForge gives the model no tools, so a manipulated
answer cannot cause an action or reach other data.

Text that is present but invisible in a PDF (white on white) is extracted like any other. Preview
files from untrusted sources.
