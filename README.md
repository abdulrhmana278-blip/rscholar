# rscholar

**English** | [العربية](README.ar.md)

[![tests](https://github.com/abdulrhmana278-blip/rscholar/actions/workflows/tests.yml/badge.svg)](https://github.com/abdulrhmana278-blip/rscholar/actions/workflows/tests.yml)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

rscholar is a Python program that does two jobs: it builds a literature review around a topic, or it critically reviews a paper you give it. In both cases it produces a report where every statement is tied to a source it actually retrieved, plus the files that let you check that claim yourself.

It runs as five agents in a fixed order. One coordinates, one searches for sources, one extracts evidence, one criticises, and one writes the report and the reference list. Every side-effecting action goes through an approval gate and is written to a JSONL audit log.

The whole thing uses only the Python standard library. `pypdf` is optional and is only used to read PDF text.

Two things to know before you start:

- **The generated report is written in Arabic.** The report headings, findings and prose are hard-coded Arabic strings in `rscholar/agents/synthesis.py`, regardless of the language of your topic or paper. Source titles and quotes stay in their original language.
- **This is not an LLM system.** No model is called. Extraction is rule-based: section headings are matched against keyword lists, and sentences are picked by keyword scoring. It is a retrieval and checking pipeline, not a writer.

## What problem it solves

Searching for literature and then writing about it has two failure modes that are easy to miss. The first is citing something you did not read, or citing a number that was never in the paper. The second is quietly trusting a source whose full text you never actually opened.

rscholar is built around blocking both. Every quote it puts in the report has to be found verbatim in a document it downloaded. Every `[S#]` or `[E#]` marker in the report has to point at a source or evidence item that exists. Every number in your own draft has to appear somewhere in the retrieved text. Sources it could only see the abstract of are labelled as such, in the matrix and in the report, instead of being treated as fully read.

## Why the work is split across agents

Each agent gets one job and one output type, and is not allowed to do the next agent's job:

| Agent | Reads | Writes | Does not |
| --- | --- | --- | --- |
| `OrchestratorAgent` | task state | phase order, step budget, transition decisions, run summary | extract evidence itself |
| `BrowserResearchAgent` | queries | `SourceRecord` objects and source snapshots | judge methodology |
| `ReaderEvidenceAgent` | source text | `EvidenceItem` with a verbatim quote and a location | draw conclusions |
| `CriticalReviewerAgent` | evidence and your draft | `ReviewFinding` with a severity | write the report |
| `SynthesisCitationAgent` | sources, evidence, findings | `report.md`, comparison matrix, references | add text that was not retrieved |

The separation is what makes the checks meaningful. The agent that writes the report cannot invent a source, because it only sees the sources the research agent stored. The agent that criticises cannot soften its findings to make the report read better, because it does not write the report. And the coordinator cannot skip a phase: each transition has an entry condition, and a run that produces no sources or no evidence is marked `blocked` rather than continuing with an empty report.

## Why there is an approval gate

`HumanApprovalGate` classifies each action by risk and returns a decision. It never performs the action itself; the caller has to honour the decision, and the decision is written to the audit log.

| Action | Risk | Default behaviour |
| --- | --- | --- |
| network read on an allow-listed domain | safe | auto-approved, audited |
| network read on a domain outside the list | sensitive | asks the approver, then is still refused (see Limitations) |
| write inside the run directory | safe | auto-approved |
| write outside the run directory | restricted | denied |
| `publish_artifact` (declaring the run finished) | sensitive | asks the approver |
| external post, external account, external model call | sensitive / restricted | asks the approver / denied |
| `shell_exec` | restricted | always denied |

The `--approval` flag picks who answers those questions: `auto` approves everything the policy does not deny, `deny` refuses every action that needs approval, `interactive` prompts on stdin, where only an explicit yes (`y`, `yes`, `نعم`) approves; `n`, `no`, `لا`, an unrecognised answer (asked again), and a closed stdin all deny. **The default is `auto`, so out of the box nothing actually stops.** Use `--approval deny` if you want the gate to block publication and leave an `approval_request.json` for a human, or `--approval interactive` if you want to sit at the prompt.

## Requirements

- Python 3.9 or newer (tested on 3.10).
- No runtime dependencies.
- For the test suite: `pytest` and `reportlab`.
- For PDF input and two of the tests: `pypdf`.

## Install and first run

From a clean clone:

```bash
git clone https://github.com/abdulrhmana278-blip/rscholar.git
cd rscholar

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test,pdf]"
```

`.[test]` alone installs `pytest` and `reportlab` but not `pypdf`, and two tests then fail. `.[test,pdf]` gives 47 passing tests.

Run the offline demo. It needs no network and uses the four documents in `fixtures/corpus`:

```bash
python3 -m rscholar.cli --root runs demo --corpus fixtures/corpus
```

Expected output:

```
status: completed
  phase plan: خطة: retrieval augmented generation evaluation
  phase research: collected 4 sources (4 full text)
  phase read: extracted 22 evidence items from 10 chunks
  phase review: 8 findings (0 high severity)
  phase synthesize: report written with 4 sources and 8 findings
  phase finalize: published
report: runs/demo-001/report.md
artifacts: runs/demo-001
```

Read the audit trail of that run:

```bash
python3 -m rscholar.cli --root runs audit --task-id demo-001 --tail 5
```

Run the tests:

```bash
python3 -m pytest
# 47 passed
```

`--root` is optional. Without it, a run is written to `runs/` under the current working directory, and the `RSCHOLAR_RUNS_DIR` environment variable overrides that default.

## Command reference

```
rscholar [--root PATH] [--approval {auto,interactive,deny}] <command> [options]
```

`--root` is the output directory, `runs` under the current working directory by default; each task gets a subdirectory named after its task id. `--approval` selects the approver as described above.

Three equivalent entry points exist after installation: the `rscholar` console script, `python3 -m rscholar`, and `python3 -m rscholar.cli`.

### `lit-review`: literature review on a topic

| Flag | Default | Meaning |
| --- | --- | --- |
| `--topic` | required | the research question |
| `--task-id` | derived from a hash of the topic | output directory name |
| `--sources` | 6 | maximum number of sources kept |
| `--pages` | 12 | maximum number of network fetches |
| `--steps` | 12 | phase budget |
| `--style` | `apa` | `apa`, `chicago`, `mla`, `bibtex` |
| `--offline` | off | use only a local corpus, no network |
| `--corpus` | none | directory of `.txt` fixtures for offline mode |

```bash
python3 -m rscholar.cli --root runs lit-review \
  --topic "retrieval augmented generation evaluation" \
  --sources 6 --pages 16 --style chicago --task-id rag-001
```

`--offline` without `--corpus` produces zero sources and the run is blocked. The demo command is the reliable offline path.

### `review-paper`: critical review of one paper

| Flag | Default | Meaning |
| --- | --- | --- |
| `--paper` | required | path to a PDF, or an `http(s)` URL |
| `--draft` | none | a Markdown draft to check for fabricated citations and unsupported numbers |
| `--task-id` | derived from a hash | output directory name |
| `--sources`, `--pages`, `--steps`, `--style` | 4, 8, 12, `apa` | as above |

```bash
python3 -m rscholar.cli --root runs review-paper \
  --paper paper.pdf --draft draft.md --task-id paper-001
```

The draft checks are the point of this mode. A marker like `[S9]` that does not exist, or a number that appears nowhere in the paper, becomes a high-severity finding.

### `demo`: the offline reference scenario

| Flag | Default |
| --- | --- |
| `--task-id` | `demo-001` |
| `--corpus` | `fixtures/corpus` |
| `--sources` | 5 |
| `--pages` | 6 |
| `--steps` | 12 |
| `--style` | `apa` |

The demo always runs offline and takes no `--topic` or `--offline` flag.

### `audit`: print an existing audit trail

| Flag | Default | Meaning |
| --- | --- | --- |
| `--task-id` | required | which run to read |
| `--tail` | 20 | how many trailing events to print |

The exit code is 0 when the run is `completed` or `blocked`, and 1 when it failed.

## What a run produces

Everything lands in `<root>/<task-id>/`:

| File | Contents |
| --- | --- |
| `report.md` | the report: summary, method, thematic results, comparison table, critical findings, gaps, limitations, references, attribution appendix, audit appendix. Written in Arabic. |
| `literature_matrix.csv` | one row per source: id, title, year, venue, DOI, method, dataset, key finding, limitation, evidence count, verification status |
| `references_<style>.txt` | formatted references in the chosen style |
| `references.bib` | BibTeX for every source (also produced when the style is not BibTeX) |
| `attribution_audit.csv` | one row per evidence item: source, location, whether the quote matched verbatim, confidence, excerpt |
| `state.json` | the full shared state: sources, evidence, findings, steps used, diagnostics |
| `audit.jsonl` | one JSON object per action: agent, action, timestamp, input hash, output summary, approval status, duration, error, metadata |
| `human_review_checklist.md` | the sign-off list a human has to work through before the report is used |
| `run_summary.json` | status, counts, artifact list, diagnostics, approvals |
| `sources/S#.txt` | the retrieved text of each source, with its metadata header |
| `evidence/E#.json` | each evidence item, with its quote and locator |
| `approval_request.json` | only when the gate blocked publication: the pending decision |

## How the anti-hallucination checks work

Five checks, all in `rscholar/guardrails.py` and the reviewer:

1. **Verbatim quotes.** Each evidence item carries a quote. Before the report is written, the quote is normalised (Unicode NFKC, Arabic diacritics and tatweel removed, alef variants unified, Arabic-Indic and Persian digits converted to ASCII, lowercased) and searched for in the normalised source text. If the first 80 normalised characters match, it also counts as a match, which tolerates a truncated quote.
2. **Unmatched quotes are findings, not silent errors.** A quote that fails the check is stored with `verified: false` and raises a high-severity `unsupported_claim` finding naming the source. The item stays in the report with a "no" in the attribution appendix.
3. **Citation markers.** `[S#]` and `[E#]` markers in the generated report are validated against the retrieved ids before the file is saved. Unknown markers are replaced with `(مرجع غير معتمد)` ("unapproved reference") and the removal is logged in the audit trail.
4. **Numbers in your draft.** Every number in the draft (percentages, `n = 42`, `p < 0.05`, any two-digit number) is looked up in the concatenated text of all retrieved sources. A number that appears nowhere becomes a high-severity finding.
5. **Numbers without citations.** A draft sentence of 60 characters or more that contains a number and no marker becomes a medium-severity finding.

Two supporting behaviours matter for the same goal. Login and paywall pages are detected by marker heuristics and thrown away, so the words "Sign in with:" never become a research finding. And every source carries a verification status: `verified` when the full text was retrieved, `partial` when only the abstract was, `unverifiable` when only metadata was. That status appears in the matrix and in a dedicated report section, so a review built on abstracts does not look like a review built on papers.

## How a run is sequenced

`plan → research → read → review → synthesize → finalize`. Each phase spends one step from `--steps`, so a budget below 6 always blocks.

Two transitions have hard conditions. Research must produce at least one source before reading starts. Reading must produce at least one evidence item before review starts. When either fails, the run is marked `blocked`, the reason is written to `state.json` diagnostics, and the partial artifacts stay on disk.

Research builds four queries from the topic (the topic itself, plus `survey`, `evaluation benchmark`, and `limitations`), sends each to Crossref, arXiv and Semantic Scholar, and merges the results round-robin so one registry cannot fill the whole quota. Duplicates are removed by DOI or normalised title. Sources are capped at `--sources`.

## Retrieval

- **Backends.** Crossref REST, arXiv Atom, Semantic Scholar Graph, and a local corpus reader for offline runs. Crossref returns metadata and abstracts; arXiv returns metadata and a PDF link; Semantic Scholar returns metadata and abstracts.
- **Network limits.** Domain allow-list (`api.crossref.org`, `export.arxiv.org`, `arxiv.org`, `www.semanticscholar.org`, `api.semanticscholar.org`, `doi.org`, `www.doi.org`), a 25 second request timeout, a 6 MB response cap, a page budget, a visited-URL guard against loops, `robots.txt` checks, and a 1 second delay between requests.
- **Chunking and search.** Documents are split on paragraph boundaries at 1400 characters with 180 characters of overlap. PDFs keep page numbers as locators. Retrieval is BM25 implemented in `rscholar/tools/retrieval.py`, with Arabic handling: diacritics and tatweel stripped, alef/ya/ta-marbuta unified, Arabic-Indic digits normalised, common prefixes (`ال`, `وال`, `بال`, `لل`) and suffixes (`ات`, `ون`, `ين`, `ها`, `هم`) removed, and Arabic stopwords filtered.
- **Extraction.** For each source the reader detects sections (abstract, method, dataset, results, limitations, conclusion, with Arabic heading keywords included) and takes at most one sentence per section, chosen by keyword score. That is the whole evidence base for a source.

## Tests

`python3 -m pytest` runs 47 tests in seven files, all passing on Python 3.10:

| File | Tests | Covers |
| --- | --- | --- |
| `test_schemas.py` | 9 | contract validation, content hashing |
| `test_approval.py` | 11 | risk classification, denial, workspace boundaries, interactive answers |
| `test_browser.py` | 6 | allow-list, page budget, loop guard, auditing, HTML extraction |
| `test_guardrails.py` | 6 | verbatim matching, fabricated markers, unsupported numbers |
| `test_retrieval.py` | 6 | Arabic normalisation, chunking, PDF page locators, BM25 ranking |
| `test_pipeline.py` | 7 | two end-to-end scenarios, step-budget block, publish-gate block, report text |
| `test_config.py` | 2 | the default run directory and its environment override |

The two end-to-end paper tests need `pypdf`, and the pipeline tests need `reportlab`. The paper-review scenario with the test's own draft produces exactly 6 findings, 2 of them high severity: one fabricated citation marker and one unsupported number.

## Limitations

These are current properties of the code, not a roadmap.

- **The report is Arabic-only.** Headings, prose and findings are hard-coded Arabic. An English topic produces an Arabic report with English titles and quotes inside it. The CLI's own phase messages are mixed Arabic and English.
- **No model is used.** Extraction picks one keyword-scored sentence per detected section. It does not summarise, compare arguments, or understand a paper. A paper with no recognisable headings falls back to a single evidence item taken from its opening sentences.
- **The gate is off by default.** `--approval auto` auto-approves `publish_artifact`, so a default run always publishes. The gate only blocks under `--approval deny` or a "no" at an interactive prompt.
- **Unknown domains are refused even when approved.** `BrowserTool.fetch` checks the gate and then refuses any URL outside the allow-list because `allow_unknown_domain` is never set to `True` anywhere in the codebase. The gate's "sensitive, ask a human" path for network reads therefore cannot succeed. Adding a domain means editing `ResearchConstraints.allowed_domains`.
- **The verbatim check accepts a fabricated tail.** Matching succeeds when the first 80 normalised characters match, so a quote that opens correctly and then invents an ending passes. It also matches a quote that appears anywhere in the source, not necessarily in the section it claims to come from.
- **Number checking is corpus-wide, not claim-level.** A number passes if it appears anywhere in any retrieved source, even if it is attached to the wrong claim. Any two-digit number in a draft triggers a lookup, which produces noise on ordinary prose.
- **Contradiction and coverage detection are keyword heuristics.** Contradictions are positive/negative word pairs around one shared metric term. Coverage gaps are topic tokens absent from the corpus. Both are crude and can be wrong in either direction.
- **A failed PDF parse is recorded as verified.** If `pypdf` is missing or a PDF cannot be read, the source is still stored with status `verified` and the note "full text parsed from the submitted document", and the run then blocks at the read phase for lack of evidence. The status is misleading in that case.
- **Semantic Scholar returned nothing in testing.** In a live run, Crossref and arXiv returned 6 hits each per query and Semantic Scholar returned 0 for all four queries, which is typical of its unauthenticated rate limit. There is no retry or backoff, only a silent empty list.
- **Runs are not reproducible.** Live results depend on what the registries return that day, and an omitted `--task-id` is derived from Python's randomised `hash()`, so the output directory name changes between runs.
- **One known text bug in the generated report.** The summary line contains the nonsense phrase `محله الدوام` where a year range was intended.
- **Repository hygiene.** One commit, version 1.0.0, no `LICENSE` file, no CI configuration, no packaging test. `pyproject.toml` declares `rscholar` and its two subpackages, so an editable install works, but nothing verifies a wheel build.

## Repository layout

```
rscholar/
  cli.py            argument parsing, run wiring, audit printing
  config.py         RunConfig: output root, chunk size, timeouts, politeness delay
  schemas.py        dataclass contracts and runtime validation (SchemaError)
  state.py          SharedState: step budget, id sequences, artifact registry
  approval.py       risk map, approvers, HumanApprovalGate
  audit.py          append-only JSONL audit log
  guardrails.py     verbatim matching, marker and number checks
  citations.py      APA, Chicago, MLA, BibTeX formatters
  reporting.py      writers for report, references, matrix, checklist, summary
  agents/
    orchestrator.py phase loop and transition checks
    research.py     query building, backend fan-out, document fetch
    reader.py       section detection, evidence extraction
    reviewer.py     attribution, methodology, contradiction, coverage, draft audits
    synthesis.py    matrix, Arabic report, references, appendices
  tools/
    browser.py      bounded HTTP fetch with allow-list, robots.txt, page budget
    sources.py      Crossref, arXiv, Semantic Scholar, local corpus backends
    retrieval.py    chunker, BM25, Arabic tokenisation
    text.py         HTML extraction, Arabic normalisation, paywall detection
tests/              47 tests
fixtures/corpus/    four documents, one of them Arabic
```

## Status

Version 1.0.0. The pipeline runs end to end offline and against the live registries. The report it writes is Arabic, and extraction is rule-based, so the findings are only as good as the section headings and keywords they are matched against. Read the limitations before trusting a run in anything that matters.
