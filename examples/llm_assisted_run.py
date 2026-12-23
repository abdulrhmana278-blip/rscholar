"""Reference harness: running rscholar with a language model in the loop.

Two modes:

  # a real endpoint (any OpenAI-compatible server: Ollama, vLLM, LM Studio, cloud)
  python3 examples/llm_assisted_run.py --llm ollama --llm-model qwen2.5:7b \
      --llm-base-url http://127.0.0.1:11434/v1 --task-id llm-demo

  # a deterministic stand-in that mimics a model's shape (no network at all)
  python3 examples/llm_assisted_run.py --scripted --task-id llm-demo

The scripted mode is not a mock of the pipeline: it is a mock of the *model*.
Everything else - retrieval, extraction, verification, critique, synthesis,
approval gate, audit - is the production code path, and the scripted answers
deliberately contain one fabricated quote and one ungrounded number so the
report shows the grounding guard removing them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rscholar.cli import run_task
from rscholar.config import RunConfig
from rscholar.llm.client import LLMClient, LLMRequest, LLMResponse
from rscholar.schemas import ResearchConstraints, ResearchTask, TaskMode

VERBATIM_QUOTE = ("We compare five chunking strategies on the same corpus and the same retriever, "
                   "and we hold the generator fixed, so that the measured differences are "
                   "attributable to the chunking decisions alone.")

SCRIPTED_EXTRACTION = json.dumps({"evidence": [
    {"section": "abstract", "quote_excerpt": VERBATIM_QUOTE,
     "claim": "The study isolates chunking as the only variable.",
     "methodology_note": "The embedding model and the generator are held fixed.",
     "dataset_note": "", "result_note": "", "limitation_note": "",
     "confidence": 0.8},
    {"section": "results", "quote_excerpt": "The retriever improved every metric by 42 points.",
     "claim": "fabricated result", "confidence": 0.9},
]})

SCRIPTED_CRITIQUE = json.dumps({"findings": [
    {"category": "methodology", "severity": "medium", "target_ref": "S1",
     "rationale": "التصميم يثبّت نموذج التوليد، فلا يمكن الحكم على قابلية النتائج للنقل إلى نماذج أكبر.",
     "recommendation": "أعد التقييم عند حجمين مختلفين من النموذج.",
     "evidence_ids": []},
    {"category": "unsupported_claim", "severity": "high", "target_ref": "S1",
     "rationale": "The paper claims a 97% improvement, which does not appear in the extracted evidence.",
     "recommendation": "تحقق من الرقم من النص الأصلي.", "evidence_ids": []},
]})

SCRIPTED_NARRATIVE = json.dumps({
    "executive_bullets": [
        "تتّفق الدراسات على أن إعداد المُجزِّئات يفسّر معظم التباين في جودة الاسترجاع [S1].",
        "The corpus reached 99% coverage and every baseline was beaten [S1].",
    ],
    "themes": [{"theme": "chunking", "paragraph": "تقارن الدراسة أثر المُجزِّئات مع تثبيت نموذج التوليد [S1]."}],
    "gaps": ["لا يوجد تغطية لخطوط الطول العربية [S1]."],
})


class ScriptedModel(LLMClient):
    """Stands in for a real model; the answers are fixed and reproducible."""

    name = "scripted"

    def complete(self, request: LLMRequest) -> LLMResponse:
        if "evidence extraction engine" in request.system_prompt:
            return LLMResponse(text=SCRIPTED_EXTRACTION, model="scripted", provider=self.name)
        if "critical reviewer" in request.system_prompt:
            return LLMResponse(text=SCRIPTED_CRITIQUE, model="scripted", provider=self.name)
        if "academic synthesis" in request.system_prompt:
            return LLMResponse(text=SCRIPTED_NARRATIVE, model="scripted", provider=self.name)
        return LLMResponse(text="{}", model="scripted", provider=self.name)


def main() -> int:
    parser = argparse.ArgumentParser(description="run rscholar with a model in the loop")
    parser.add_argument("--task-id", default="llm-demo")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--corpus", default="fixtures/corpus")
    parser.add_argument("--scripted", action="store_true",
                        help="use the deterministic stand-in instead of a real endpoint")
    parser.add_argument("--llm", default="ollama")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-key-env", default="")
    args = parser.parse_args()

    config = RunConfig(root=args.root)
    task = ResearchTask(
        task_id=args.task_id,
        topic_or_paper="retrieval augmented generation evaluation",
        mode=TaskMode.LITERATURE_REVIEW,
        constraints=ResearchConstraints(max_sources=3, max_pages=6, max_steps=12, offline=True),
    )
    client = ScriptedModel() if args.scripted else None
    if client is None:
        config.llm_backend = args.llm
        config.llm_model = args.llm_model
        config.llm_base_url = args.llm_base_url
        config.llm_api_key_env = args.llm_key_env

    outcome = run_task(task, config, corpus_dir=args.corpus, llm_client=client)
    print("status: " + outcome["status"])
    for phase in outcome["phases"]:
        print("  phase " + phase.phase + ": " + phase.summary)
    print("report: " + outcome["report"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
