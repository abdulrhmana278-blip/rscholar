# rscholar: multi-agent system for academic research and paper review

**English** | [العربية](README.ar.md)

[![tests](https://github.com/abdulrhmana278-blip/rscholar/actions/workflows/tests.yml/badge.svg)](https://github.com/abdulrhmana278-blip/rscholar/actions/workflows/tests.yml)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

rscholar is a Python program with two jobs: it builds a literature review around a topic, or it
critically reviews a paper you give it. In both cases it produces a report where every statement
is tied to a source it actually retrieved, plus the files that let you check that claim yourself.

It runs as five agents in a fixed order: one coordinates, one retrieves sources, one extracts
evidence, one criticises, one writes the report and the reference list. Every side-effecting
action passes a human approval gate and is written to a JSONL audit log.

The whole thing uses only the Python standard library. `pypdf` is optional and is only used to
read PDF text.

Since 2.0.0 the pipeline can also call a language model for reading, critique and synthesis. By
default (`--llm auto`) it uses the first supported provider whose key it finds in the environment,
and it stays on the deterministic path when there is no key. Either way it never writes anything
the code has not checked against the retrieved text.

---

## 1. What is implemented

| Stage in the specification | What was built | Files |
| --- | --- | --- |
| 1. Contracts and state | ResearchTask, SourceRecord, EvidenceItem, ReviewFinding, AuditEvent and RunState as dataclasses with strict runtime validation (SchemaError), plus one shared state object | rscholar/schemas.py, rscholar/state.py |
| 2. Orchestrator and browser tool | plan, research, read, review, synthesize, finalize loop with a step counter and checked phase transitions; BrowserTool with timeouts, page caps, a domain allow-list and robots.txt handling | rscholar/agents/orchestrator.py, rscholar/tools/browser.py |
| 3. Reading and retrieval | Chunking that keeps a source locator (page or section), a BM25 index that handles Arabic (diacritics and tatweel removed, alef unified), and evidence retrieval through LocalIndex | rscholar/tools/retrieval.py, rscholar/agents/reader.py |
| 4. Critical review and writing | Verbatim attribution check, methodology checks (sample, data, statistics, limitations, code availability), contradiction and coverage detection, draft checks (fabricated citation, unsupported number), then the comparison matrix and APA/Chicago/MLA/BibTeX references | rscholar/agents/reviewer.py, rscholar/agents/synthesis.py, rscholar/citations.py |
| 5. Governance and tests | HumanApprovalGate with risk levels (safe/sensitive/restricted), a JSONL audit trail for every action, and 274 tests covering contracts, units, attribution against hallucination, the two reference scenarios and the model layer | rscholar/approval.py, rscholar/audit.py, tests/ |

---

## 2. Roles and knowledge separation

| Agent | Reads | Writes | Does not |
| --- | --- | --- | --- |
| OrchestratorAgent | task state | the plan, transition decisions, the run summary | extract evidence itself |
| BrowserResearchAgent | queries | SourceRecord objects and source snapshots | judge methodology |
| ReaderEvidenceAgent | source text | EvidenceItem with a verbatim quote and a location | draw conclusions |
| CriticalReviewerAgent | evidence and your draft | ReviewFinding with a severity | write the report |
| SynthesisCitationAgent | sources, evidence and findings | report.md, the comparison matrix, the references | add text that is not in the retrieved material |

## 3. Data contracts

~~~python
ResearchTask(task_id, topic_or_paper, mode, constraints, status)
ResearchConstraints(max_steps, max_sources, max_pages, request_timeout_s,
                    allowed_domains, citation_style, languages, offline)
SourceRecord(source_id, title, authors, year, url_or_path, doi, venue, abstract,
             source_type, language, retrieved_at, content_hash, verification_status)
EvidenceItem(evidence_id, source_id, section_or_page, quote_excerpt, extracted_claim,
             methodology_note, dataset_note, result_note, limitation_note, confidence,
             locator, verified)
ReviewFinding(finding_id, target_ref, category, severity, rationale, recommendation,
              evidence_ids, supported, detected_by)
AuditEvent(agent_name, action, timestamp, input_hash, output_summary,
           approval_required, approval_status, duration_ms, error, metadata)
~~~

Every message is validated at the boundary: a SourceRecord without a title, an EvidenceItem with
a confidence outside 0 to 1, or ResearchConstraints with an unknown citation style raises
SchemaError instead of propagating silently.

## 4. Governance: the human approval gate

| Action | Risk | Default behaviour |
| --- | --- | --- |
| Network read on an allowed domain (Crossref, arXiv, Semantic Scholar) | safe | automatic approval, logged |
| Network read outside the allow-list | sensitive | stops until a human approves |
| Publishing an artefact (`publish_artifact`) | sensitive | stops unless the approver is automatic (`--approval auto`); `interactive` asks, `deny` blocks |
| Shell execution (`shell_exec`) | restricted | always refused |
| Writing outside the run folder | restricted | refused (the gate derives it from the path) |
| Model call (`llm_call_external`) | sensitive | passes through the same gate and is logged; if it is blocked the run continues on the deterministic path |

The gate does not execute anything itself: it returns a decision and the agent has to honour it.
When it blocks, `approval_request.json` is written and the task moves to `blocked` with every
artefact still on disk.

**What the publish gate stops, and what it does not.** It decides whether the run may declare
itself finished, not whether files may be written. `report.md`, the matrix, the references, the
CSV audits and the audit trail are all written before `finalize` runs, so a refused run leaves a
complete set of artefacts on disk and a status of `blocked`: you can read everything it produced,
and you cannot mistake it for a run that was approved. If the files themselves must not exist
before a human agrees, run with a `--root` you can delete afterwards, or point the run at a
temporary directory; withholding the write is not what this gate does.

### What the audit log guarantees, and what it does not

`audit.jsonl` is append-only by construction: every event is written as one JSON line when it
happens, in order, and nothing in the program rewrites or deletes a line. That is what makes it
useful - it is a faithful record of what this process did, written by the process that did it.

It is not tamper-evident. There is no hash chain, no signature and no external witness, so anyone
with write access to the task folder can change a line, remove one, or replace the file, and
nothing in the program would notice. Treat it as a log for the person who ran the task, not as
evidence against someone who can write to that folder. If you need the stronger property, copy
`audit.jsonl` somewhere else when the run ends, or hash it and keep the hash outside the folder;
the program does neither for you.

## 5. Anti-hallucination

1. Every quote goes through a verbatim match against the source text (`quote_is_verbatim`), tolerant of diacritics and tatweel.
2. A quote that does not match is marked `verified=false` and produces an `unsupported_claim` finding at high severity.
3. Every citation marker in the report (`[S#]` for sources, `[E#]` for evidence) is validated against the retrieved set before the report is saved. Any marker in another form, such as `[C1]` or `[R2]`, is counted per scheme, removed from the body and named in the limits section, so a report can never read "clean" while carrying one.
4. Numbers in your draft are compared with the retrieved text; a number that is not there is raised as an `unsupported_claim` at high severity. A number that is in the corpus but not in the source the sentence cites is raised as well, at medium severity, with the provenance marked undetermined: a citation that does not name a source cannot clear a number.
5. Login and paywall pages are refused explicitly, so the text "Sign in with:" never becomes a search result.
6. Model output is checked by the same rules: a quote that is not verbatim is dropped, a finding citing evidence that does not exist is dropped with a named reason, a sentence carrying an ungrounded number is marked, and every removal is counted in the report.
7. Grounding is per source, not per corpus. A sentence that cites `[S2]` is checked against the text of S2 - and of every other source it names, so a comparison of two sources still passes. A sentence that cites `[E3]` is checked against that evidence and the source it came from. A year is accepted only as metadata of a source the sentence cites. A sentence with no citation at all falls back to the whole corpus, because a missing citation is not by itself a false claim: a transitional sentence carries nothing to ground, while a quote or a number without a citation still has to exist somewhere in the retrieved material.
8. Quotes are recognised in `«…»`, `“…”`, `‘…’` and `"…"`. The plain apostrophe is not a quote, so "the model's output" is not read as a quotation of anything.
9. Model output is shape checked before it is used: a field the prompt described as a list of short strings is rejected item by item if it is a string, an object or a number, the number of items and their length are capped, and every rejection is written to the audit trail with its reason. Theme names the model writes are cleaned and capped, and the report's own theme names still come from the deterministic pass.

## 6. Running it

~~~bash
# from the repository root

# literature review (real network: Crossref + arXiv + Semantic Scholar)
python3 -m rscholar.cli --root runs lit-review \
    --topic "retrieval augmented generation evaluation" \
    --sources 6 --pages 16 --style chicago --task-id live-rag-001

# critical review of a submitted paper (PDF or URL), with a draft
python3 -m rscholar.cli --root runs review-paper \
    --paper paper.pdf --draft draft.md --task-id paper-demo-001

# offline reference scenario (the fixture corpus)
python3 -m rscholar.cli --root runs demo --corpus fixtures/corpus

# audit trail of a run
python3 -m rscholar.cli --root runs audit --task-id live-rag-001

# tests
python3 -m pytest -q
~~~

## 7. Outputs per task

| File | Content |
| --- | --- |
| report.md | the report: summary, methodology, synthesis, comparison matrix, critical review, research gaps, limits, references, attribution appendix, audit appendix |
| literature_matrix.csv | the comparison matrix (method, sample, key finding, limitations, evidence count, verification level) |
| references_apa.txt / references.bib | the reference list, formatted |
| attribution_audit.csv | for each evidence item: source, location, whether the quote is verbatim, confidence |
| number_provenance.csv | for each number in the report: line, number, kind, and where it came from (evidence quote, source text, metadata, system value, structure) |
| state.json | the full shared state (sources, evidence, findings) |
| audit.jsonl | a chronological, append-only log of every action: agent, action, input hash, summary, approval status. Not tamper-evident - see section 4 |
| run_summary.json | status, counts, the arm that wrote the critique, the category distribution, how many labels were corrected |
| human_review_checklist.md | the items a human signs off before publication |
| sources/S*.txt and evidence/E*.json | source snapshots and evidence files |

## 8. Tests (274)

* Contracts: incomplete messages, or messages of the wrong type, are refused.
* Units: the gate, page caps, loop prevention, robots.txt, BM25, chunking, Arabic normalisation.
* Attribution against hallucination: verbatim quote matching, fabricated markers, numbers that are not in the source.
* Scenario A: a PDF review with a draft, which produces findings including two at high severity (a fabricated `[S7]` and an unsupported 97%).
* Scenario B: a literature review, where every marker resolves and every evidence item is `verified=true`.
* Governance: an exhausted step budget stops the task (`blocked`), and so does a gate refusal.
* The gate's answer: only `y`, `yes` and `نعم` approve; `n`, `no`, `لا`, an empty line, a closed stdin and Ctrl-C all deny, and the status always agrees with the decision.
* The workspace boundary: a normal path, the root itself, a parent, a sibling, a symlink that points out, a nested symlink, and a path that cannot be resolved (refused).
* The network edge: a redirect off the allow-list (gate), a redirect to a loopback or private address (refused), a chain longer than five (refused), a decompressed body over its cap (failed, no partial text), robots.txt read once per origin through the same bounded path, and a URL judged by scheme, host and credentials rather than by its first four characters.
* PDF caps: a remote and a local PDF stop at the page cap and at the character cap, keep the document's own page numbers, and are marked partial.
* Grounding per source: a quote or a number from one source in a sentence that cites another, a comparison that cites both, a year as metadata, and a sentence with no citation falling back to the corpus.
* The shape of model output: a field that is not a list, an item that is not text, too many items, a theme that is not an object, a repeated theme name, and a theme name that is only markup.
* The model layer: extraction, critique and synthesis against a stub transport and a local HTTP server that replies in the shape a provider really sends, plus the provider adapters and the language of the report.
* The report itself: section numbering, section 6 not repeating section 5, the category definitions and the automatic correction, and the arm line that says what the rules still check.

## 9. Declared limits

* Without `--llm` the extraction is rule based (sections and keyword cues), and it does not read a paper the way a researcher does. With a model configured it reads deeper, but every quote is still matched verbatim and dropped when it does not match.
* The report says which arm wrote the critique. In the `llm` arm the methodology critique is the model's, so its quality follows the model.
* Coverage is bounded by retrieval: short excerpts per source, not a full appraisal of each paper.
* Crossref and arXiv give metadata and full papers through PDF; publisher pages behind a paywall are recorded as "abstract only" and are not used as evidence.
* Springer, OpenAlex and other APIs need human approval before they are added outside `allowed_domains`.
* The model's own turn is not reproducible: the same input can give a different critique. The checks around it are deterministic, and the comparison script exists to make the difference visible.

## 10. The language model layer

### Where the model is called and where the code still decides

| Place | The model's role | What stays in code |
| --- | --- | --- |
| ReaderEvidenceAgent | deeper extraction of the claim, methodology, sample and limitations | every quote is matched verbatim against the source text; a quote that does not match is dropped |
| CriticalReviewerAgent | indirect methodological weaknesses, and contradictions between hypothesis and result | the cited evidence must exist and belong to the target source; a number that is not in the text marks the finding unverified |
| SynthesisCitationAgent | a connected academic narrative and an objective comparison | any sentence carrying an ungrounded number, quote or citation marker is removed and counted |
| Orchestrator and Browser | not called | the budget, loop prevention and the `blocked` state stay in code |
| HumanApprovalGate | not called | the risk decision stays in code; the model call itself is a `sensitive` action that passes the gate |
| GroundingGuard | not called | checks every output: verbatim quote, existing number, resolvable marker |

### The four modes

`--llm-evidence-mode` decides who writes the critique and what the rules still check. Its default
is `auto`.

| Mode | Critique | Rule checks that still run |
| --- | --- | --- |
| `auto` (default) | resolves to `llm` when a model is available (named with `--llm` or detected by it), to `deterministic` when none is | as the mode it resolves to |
| `llm` | the model only; the methodology rules do not run, even when the model returns nothing (the run records `llm_critique_fallback`) | contradictions between sources, and search coverage |
| `both` | the rule engine and the model together | all of them: methodology, contradictions, coverage |
| `deterministic` | the rule engine only, with no model call anywhere in the run | all of them |

Attribution checking (verbatim quote matching) and the check of your draft are verification, not
critique, so they run in every mode. Section 5 of the report opens with the arm that produced the
critique, so a reader never has to guess which one ran.

### The five categories, and the automatic correction

Every finding carries exactly one category:

| Category | What it is about |
| --- | --- |
| `methodology` | how the study was designed, run or reported: sampling, a control, a baseline held fixed, a setup never described, reproducibility, external validity, a statistic that is not reported |
| `unsupported_claim` | a conclusion the measured evidence does not support |
| `gap` | what the body of literature does not contain: no prior work covers the question, a population or setting no source addresses |
| `clarity` | the writing or the structure hides the content |
| `citation_error` | a reference is missing, wrong, or does not support the sentence it is attached to |

The prompt defines each one with an example and a counter-example, and says plainly that a flaw
inside a paper is never a gap. On top of the prompt, the code checks the label: a finding marked
`gap` whose text describes a design or reporting defect, and does not describe a missing area of
the literature, is corrected to `methodology`. The original value and the word that moved it are
written to the audit trail as `finding_category_corrected`, and the report states how many labels
were corrected. The correction runs one way on purpose: a silent correction in the other direction
has no evidence behind it yet.

### Providers

| Provider | Protocol | Default base URL | Key environment variable |
| --- | --- | --- | --- |
| OpenAI | openai-compatible | https://api.openai.com/v1 | OPENAI_API_KEY |
| Groq | openai-compatible | https://api.groq.com/openai/v1 | GROQ_API_KEY |
| OpenRouter | openai-compatible (with HTTP-Referer and X-OpenRouter-Title) | https://openrouter.ai/api/v1 | OPENROUTER_API_KEY |
| Google Gemini | gemini (native generateContent) | https://generativelanguage.googleapis.com/v1beta | GEMINI_API_KEY |
| Ollama (local) | openai-compatible | http://127.0.0.1:11434/v1 | not needed |
| vLLM (local) | openai-compatible | http://127.0.0.1:8000/v1 | not needed |
| LM Studio (local) | openai-compatible | http://127.0.0.1:1234/v1 | not needed |
| Any compatible server | openai-compatible | passed explicitly with `--llm-base-url` | optional |

Each provider has a default model name that `--llm-model` overrides, and the default for Groq is
`openai/gpt-oss-120b`.

### How the provider is chosen

`--llm` defaults to `auto`. In that mode the run looks for a key in the environment, in this order:
`OPENAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`. The first one it finds
decides the provider. When none is found, no model is called and the run is the deterministic
pipeline, with no error. A named backend always wins over `auto`.

The choice is recorded twice: `audit.jsonl` gets an `llm_provider_selected` event with the provider,
the model and the name of the variable that was recognised, and section 5 of the report says which
provider was chosen and why. Only the name of the variable is written, never its value.

A key file does not participate in `auto`, because a file names a key but not the provider it
belongs to. With `--llm-key-file` and no named backend, the run stays deterministic and the report
says so. Name the provider to use a file: `--llm groq --llm-key-file ~/groq.key`.

### Setting the key

The key is never passed on the command line. It comes from the provider's environment variable, or
from a file with `--llm-key-file PATH` for a local experiment. A missing or empty file stops the
run with a clear message before any call, and the key is never printed or written to an output.

~~~bash
# key from the environment
export GROQ_API_KEY=...
python3 -m rscholar.cli --root runs lit-review --topic "..." --llm groq

# key from a file, kept out of the environment
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm groq --llm-key-file ~/groq.key
~~~

### Report language

The report language is a task setting (`ResearchConstraints.language`, `--lang ar` or `--lang en`)
and it covers every heading, table, explanation and finding in the report, the human review
checklist, the limits list, and the prompt sent to the model. Evidence text stays verbatim in the
language of the source.

~~~bash
python3 -m rscholar.cli --root runs lit-review --topic "..." --lang en
python3 -m rscholar.cli --root runs lit-review --topic "..." --lang ar
~~~

### The single interface

~~~python
response = client.complete(LLMRequest(
    system_prompt=...,   # extraction, critique or synthesis instructions
    user_payload=...,    # the bounded context only: ordered chunks plus evidence
    temperature=0.0,     # 0.0 to 0.2 for analysis and critique
    max_tokens=1200,
    timeout_s=60.0,
    response_format="json"))
~~~

Any OpenAI-compatible endpoint (local Ollama, vLLM, LM Studio, or a cloud API) goes through
OpenAICompatibleClient, Gemini through GeminiClient, and a NullClient keeps the deterministic path
when no model is configured.

### Bounded context

BoundedContext picks the best chunks from the BM25 index up to `--llm-context-chars` (6000 by
default). Evidence items keep their real `[E#]` ids, which are the ids the guard validates; a
retrieved chunk is shown as `[C#]` and is not citable, and a finding that cites one has the marker
counted and removed.

### What stops the model from bypassing the grounding layer

1. Extraction: a quote is kept only if it occurs verbatim in the source text, otherwise it is dropped and logged.
2. Critique: a finding citing evidence that does not exist, or belonging to another source, is dropped with a named reason (`no_valid_evidence`, `evidence_from_other_source`, `target_not_retrieved`, `category_out_of_set`, `severity_out_of_set`, `empty_rationale`, `no_evidence_cited`). A finding with an ungrounded number is marked `supported=false` and carried to the human review list. The model's own text is stored with every rejection.
3. Synthesis: a sentence carrying an ungrounded number, quote or citation marker is removed, and the removals are counted in Appendix C of the report.
4. Governance: every call passes the approval gate as `llm_call_external` and is written to `audit.jsonl`; if the gate blocks it, the run continues on the deterministic path instead of failing.
5. The model never produces a reference, a number or a quote on its own: it proposes, and the code decides.

### What sections 5 and 6 contain

Section 5 prints every finding, numbered by the subsections that are actually printed, and opens
with the arm and the categories in use. Section 6 carries only what section 5 has not said: the
gaps the model wrote that are not one of its findings, what the retrieved set itself cannot settle
(a source with no verified evidence, a matrix dimension no source fills), and one line pointing at
the findings classified as research gaps. When there is nothing new, it says so in one line.

### Running it

~~~bash
# a local model (Ollama or vLLM)
python3 -m rscholar.cli --root runs lit-review --topic "retrieval augmented generation evaluation" \
    --llm ollama --llm-model qwen2.5:7b --llm-base-url http://127.0.0.1:11434/v1

# a cloud model, key from the environment
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm openai --llm-model gpt-4o-mini --llm-key-env OPENAI_API_KEY

# Groq
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm groq --llm-model openai/gpt-oss-120b --llm-key-env GROQ_API_KEY

# OpenRouter
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm openrouter --llm-model anthropic/claude-sonnet-4 --llm-key-env OPENROUTER_API_KEY

# Google Gemini
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm gemini --llm-model gemini-2.0-flash --llm-key-env GEMINI_API_KEY

# the rule engine and the model together
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm groq --llm-evidence-mode both

# a report in English
python3 -m rscholar.cli --root runs lit-review --topic "..." --lang en

# the offline scripted provider, to see the refusal path without a key
python3 examples/llm_assisted_run.py --scripted --task-id llm-demo
~~~

Budget and retry controls: `--llm-timeout` (60 s), `--llm-temperature` (0.0), `--llm-context-chars`
(6000), `--llm-max-tokens` (0 keeps 4096), `--max-evidence-per-source` (0 keeps 8).

### The comparison script

`examples/llm_compare.py` runs the same fixtures twice, once deterministic and once with the model,
prints a difference table and writes JSON with both arms, token use and every error with its body
and request id.

~~~bash
python3 examples/llm_compare.py --api-key-file ~/groq.key --out compare.json
python3 examples/llm_compare.py --scripted --out compare-scripted.json   # no network, checks the script itself
python3 examples/llm_compare.py --api-key-file ~/groq.key --probe        # one small call, to check the key
~~~

## 11. Arabic summary

rscholar نظام بايثون متعدد الوكلاء: يبني مراجعة أدبية حول موضوع، أو يراجع ورقة نقديًا، ويخرج تقريرًا
كل جملة فيه مرتبطة بمصدر استرجعه فعلًا، ومعه الملفات التي تتيح التحقق. يعمل كخمسة وكلاء بترتيب ثابت
تحت بوابة موافقة بشرية وسجل تدقيق، وبالمكتبة القياسية فقط. منذ الإصدار 2.0.0 يمكنه الاستعانة بنموذج
لغوي في القراءة والنقد والصياغة، والنموذج لا يُستدعى إلا بتسمية مزوّد بـ`--llm`، وكل ما ينتجه يمر على
فحص برمجي: اقتباس حرفي، رقم موجود في النص، وعلامة استشهاد محلولة، وما لا يُسنَد يُحذف ويُحصى.

## 12. Version 2.0.1

A hardening release. No new dependency, no change to the five agents or their order, no change to
the command line, and no change to the report's schema.

* The console gate read `n` as approval; it now approves only on `y`, `yes` or `نعم`, and denies on everything else including an empty line and a closed stdin.
* The workspace check resolves symlinks (`realpath` plus `commonpath`) and fails closed, so a link inside the run folder can no longer carry a write outside it.
* Redirects are inspected hop by hop: http/https only, the domain re-checked at each hop, loopback and private addresses refused, embedded credentials refused, the gate consulted when a hop leaves the allow-list, the chain written to the audit trail, and a hard cap of five.
* A compressed response is inflated incrementally against its own cap (`max_decompressed_bytes`); a body that would exceed it fails the fetch instead of being materialised, and a partial body is never returned.
* robots.txt is read through the same fetcher, timeout, size cap, gate and audit trail as any other request, once per origin; an unreadable robots.txt allows the fetch and says so in the audit trail instead of hanging the run.
* Grounding is source aware (see section 5), the quote patterns actually match, a year is metadata of the cited source only, and model output is shape checked with caps.
* The draft check distinguishes a number nobody retrieved (high) from a number that is in the corpus but not in the cited source (medium, provenance undetermined).
* A PDF is read to a page cap and a character cap, remote and local, and marked partial beyond them.
* In `both` evidence mode the model's notes are merged into the deterministic item instead of being discarded with the duplicate quote.
* README: the publish gate and the audit log now state what they actually guarantee.

## 13. Version 2.0.0

### Upgrading from v1

* `--llm` now defaults to `auto`: if a supported provider key is in your environment, v2 will use that provider where v1 called no model at all. Pass `--llm none` to guarantee the v1 behaviour.
* When a model is in play, the critique is the model's by default (`llm`), where v1 mixed the rules with the model. Add `--llm-evidence-mode both` to get the old mix back.

### What changed

* A language model can drive reading, critique and synthesis, behind the same grounding checks.
* `--llm auto` picks the provider from the environment, and the choice is recorded in the audit trail and the report.
* Eight provider backends, one interface, a key from the environment or from a file.
* `--llm-evidence-mode` with four values, and the arm printed in the report.
* Five finding categories with definitions, and an automatic correction from `gap` to `methodology` when the text describes a design defect.
* Section 6 no longer repeats section 5: it carries the gaps that are not findings, what the set cannot settle, and a pointer to the findings classified as gaps.
* The marker guard sees any `[letter+digit]` form, not only `[S#]` and `[E#]`.
* The comparison script, and a run summary that records the arm, the category distribution and the corrections.
