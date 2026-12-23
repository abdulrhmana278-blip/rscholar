"""Bilingual report layer (Arabic / English).

Every user visible string of the report, the critical findings and the human
sign-off checklist lives here, so a run can be produced in either language
without touching the agents.

The report language is a task level setting (ResearchConstraints.language):
the deterministic text follows it, and the model prompts ask for the same
language.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

__all__ = ["SUPPORTED_LANGUAGES", "STRINGS", "t", "normalize_language", "language_label"]

SUPPORTED_LANGUAGES = ("ar", "en")

STRINGS: Dict[str, Tuple[str, str]] = {
    # -- report frame ---------------------------------------------------
    "report_title_paper": ("تقرير مراجعة نقدية لورقة بحثية", "Critical review of a submitted paper"),
    "report_title_review": ("مراجعة أدبية موثّقة", "Documented literature review"),
    "th_item": ("البند", "Item"),
    "th_value": ("القيمة", "Value"),
    "lbl_task_id": ("معرّف المهمة", "Task id"),
    "lbl_topic": ("الموضوع/الورقة", "Topic / paper"),
    "lbl_mode": ("النمط", "Mode"),
    "lbl_started": ("تاريخ التشغيل", "Run date"),
    "lbl_sources": ("عدد المصادر", "Sources"),
    "lbl_evidence": ("عدد الأدلة المستخرجة", "Extracted evidence items"),
    "lbl_findings": ("عدد الملاحظات النقدية", "Critical findings"),
    "lbl_citation_style": ("نمط التوثيق", "Citation style"),
    "lbl_language": ("لغة التقرير", "Report language"),

    # -- sections --------------------------------------------------------
    "sec_exec": ("الملخص التنفيذي", "Executive summary"),
    "sec_method": ("منهجية البحث", "Search methodology"),
    "sec_queries": ("الاستعلامات المستخدمة", "Queries used"),
    "sec_retrieval": ("قواعد الاسترجاع", "Retrieval rules"),
    "sec_unverified": ("ما لم يتحقق", "What was not verified"),
    "sec_synthesis": ("النتائج المجمّعة", "Synthesis of results"),
    "sec_unverified_evidence": ("الأدلة غير المتحققة (غير متحقق)", "Unverified evidence (unverified)"),
    "sec_matrix": ("جدول المقارنة (Literature Matrix)", "Comparison matrix (literature matrix)"),
    "sec_critical": ("المراجعة النقدية", "Critical review"),
    "sec_gaps": ("فجوات البحث", "Research gaps"),
    "sec_limits": ("حدود هذا التقرير", "Limits of this report"),
    "sec_refs": ("المراجع", "References"),
    "sec_attr": ("ملحق أ: سجل التحقق من الإسناد", "Appendix A: attribution audit"),
    "sec_audit": ("ملحق ب: سجل التدقيق", "Appendix B: audit trail"),
    "sec_model_guard": ("ملحق ج: رقابة مخرجات النموذج اللغوي", "Appendix C: grounding guard on model output"),

    # -- executive summary ----------------------------------------------
    "exec_cover": ("تغطي هذه المراجعة {count} مصدرًا{span}.", "This review covers {count} sources{span}."),
    "exec_span": (" محله الدوام {from}-{to}", " spanning {from}-{to}"),
    "exec_venues": ("venues المصادر: {venues}.", "Venues covered: {venues}."),
    "exec_evidence": ("استُخرج {count} دليلًا نصيًا مرتبطًا بموقعه داخل المصدر، وأُسندت إليها {verified} اقتباسًا محققًا حرفيًا.",
                      "{count} evidence items were extracted with their location inside the source, {verified} of them with a verbatim verified quote."),
    "exec_findings": ("رصيد الملاحظات النقدية: {high} عالية الخطورة، {medium} متوسطة، {low} منخفضة.",
                      "Findings balance: {high} high severity, {medium} medium, {low} low."),
    "exec_claims": ("كل رقم أو ادعاء في هذا التقرير مأخوذ من نص مسترجع.",
                    "Every number or claim in this report comes from retrieved text."),
    "exec_model_used": ("استُخدم نموذج لغوي للمساعدة في القراءة والتحليل والصياغة، وخضع كل مخرجه لرقابة إسناد برمجية: قُبل ما كان حرفيًا من المصادر، وحُذف ما لم يُسند.",
                        "A language model assisted reading, critique and synthesis, and every one of its outputs passed a programmatic grounding check: only what was verbatim in the sources was kept, the rest was removed."),
    "exec_no_model": ("لم يُستخدم أي نموذج خارجي في توليد المضمون؛ المسار حتمي بالكامل.",
                      "No external model was used to generate the content; the pipeline ran fully deterministic."),

    # -- methodology ------------------------------------------------------
    "method_backends": ("المصادر من: {backends}.", "Sources came from: {backends}."),
    "method_caps": ("سقف المصادر: {sources}، وسقف الصفحات: {pages}، ومهلة الطلب: {timeout} ثانية.",
                    "Source cap: {sources}, page cap: {pages}, request timeout: {timeout}s."),
    "method_dedupe": ("إزالة التكرار بمعرّف DOI أو بالعنوان المطبَّع، والتحقق من DOI عبر Crossref عند توفره.",
                      "De-duplication by DOI or normalised title, with DOI resolution through Crossref when available."),
    "method_audit": ("كل عملية شبكة تُسجَّل في سجل التدقيق، وأي نطاق خارج القائمة المسموحة يمرّ ببوابة الموافقة البشرية.",
                     "Every network call is written to the audit trail, and any domain outside the allow-list passes the human approval gate."),
    "unverified_none": ("لم يُستثنَ مصدر: جميع المصادر متحققة عبر معرّف معتمد (DOI أو واجهة رسمية).",
                        "No source was excluded: all of them were resolved through a registered identifier (DOI or an official API)."),
    "unverified_item": ("{sid}: {notes} (المستوى: {level}) [{sid}]",
                        "{sid}: {notes} (level: {level}) [{sid}]"),
    "fetch_errors": ("أخطاء الاسترجاع: {count} (سجل التدقيق يحتوي التفاصيل).",
                     "Retrieval errors: {count} (details are in the audit trail)."),

    # -- matrix ------------------------------------------------------------
    "mx_id": ("المعرّف", "Id"),
    "mx_title": ("العنوان", "Title"),
    "mx_year": ("السنة", "Year"),
    "mx_method": ("المنهجية", "Method"),
    "mx_dataset": ("العينة/البيانات", "Sample / data"),
    "mx_finding": ("النتيجة الرئيسية", "Key finding"),
    "mx_limitation": ("القيود", "Limitations"),
    "mx_evidence": ("الأدلة", "Evidence"),
    "full_copy_matrix": ("(النسخة الكاملة في literature_matrix.csv)", "(full version in literature_matrix.csv)"),
    "full_copy_attr": ("(النسخة الكاملة في attribution_audit.csv)", "(full version in attribution_audit.csv)"),

    # -- critical review ----------------------------------------------------
    "sev_high": ("خطورة عالية", "high severity"),
    "sev_medium": ("خطورة متوسطة", "medium severity"),
    "sev_low": ("خطورة منخفضة", "low severity"),
    "findings_of": ("ملاحظات", "findings at"),
    "findings_none": ("لم تُرصد ملاحظات نقدية على المصادر المسترجعة.",
                      "No critical findings were raised against the retrieved sources."),
    "synthesis_para": ("تركيب تحليلي", "Synthesis"),
    "cat_methodology": ("منهجية", "methodology"),
    "cat_unsupported_claim": ("ادعاء غير مسنود", "unsupported claim"),
    "cat_gap": ("فجوة بحثية", "research gap"),
    "cat_clarity": ("وضوح", "clarity"),
    "cat_citation_error": ("خطأ في التوثيق", "citation error"),
    "note_system_analytic": (" (ملاحظة تحليلية من النظام، تحتاج تحققًا بشريًا)",
                             " (analytical note produced by the system, needs human verification)"),
    "rec_label": ("التوصية: ", "Recommendation: "),

    # -- what the critique is made of -------------------------------------
    "review_mode_llm": ("نقد المصادر يكتبه النموذج اللغوي، ويعمل معه الفحص القاعدي في التناقضات بين المصادر والتغطية فقط؛ وفحص الإسناد وفحص المسودة يعملان في كل الأحوال.",
                        "The critique is written by the language model; the deterministic checks running alongside it are cross-source contradictions and coverage only. The attribution and draft checks run in every mode."),
    "review_mode_both": ("نقد المصادر يأتي من النموذج اللغوي ومن محرك القواعد معًا، وفحص الإسناد وفحص المسودة يعملان دائمًا.",
                         "The critique comes from the language model and the rule engine together; the attribution and draft checks always run."),
    "review_mode_deterministic": ("نقد المصادر من محرك القواعد وحده، بلا أي نداء نموذج.",
                                  "The critique comes from the rule engine alone, with no model call."),
    "review_category_dist": ("التصنيفات المستخدمة في هذا القسم: {dist}.", "Categories used in this section: {dist}."),
    "review_provider_auto": ("مزوّد النموذج: {provider} (الموديل {model})، اختاره النظام تلقائيًا لأن المتغير {key_env} موجود.",
                             "Model provider: {provider} (model {model}), chosen automatically because {key_env} is set."),
    "review_provider_none": ("لم يُعثر على مفتاح لأي مزوّد مدعوم، فلم يُنادَ أي نموذج.",
                             "No key was found for any supported provider, so no model was called."),
    "review_category_corrected": ("صُحّح تصنيف {count} ملاحظة من النموذج من «فجوة بحثية» إلى «منهجية»، لأن متنها يصف خللًا في التصميم أو الإبلاغ لا نقصًا في الأدبيات.",
                                  "{count} model findings were reclassified from research gap to methodology: their text describes a flaw in the design or the reporting, not a missing piece of literature."),

    # -- gaps and limits ------------------------------------------------------
    "gaps_none": ("لم يرصد النظام فجوة بحثية صريحة في التغطية الحالية.",
                  "The system did not detect an explicit research gap in the current coverage."),
    "gaps_nothing_new": ("لا توجد فجوة في هذه المجموعة لم تُذكر في المراجعة النقدية أعلاه.",
                         "The set leaves no gap that the critical review above does not already state."),
    "gaps_pointer": ("الملاحظات المصنّفة «فجوة بحثية» مذكورة في المراجعة النقدية أعلاه ولا تُعاد هنا.",
                     "The findings classified as research gaps are stated in the critical review above and are not repeated here."),
    "gaps_new_label": ("فجوات في الأدبيات لم تُذكر كملاحظة:", "Gaps in the literature that are not a finding above:"),
    "gaps_unsettled_label": ("ما لا تستطيع هذه المجموعة حسمه:", "What this set cannot settle:"),
    "gaps_source_no_evidence": ("{sid}: لم يُستخرج منه دليل نصي متحقق، فما يقوله هذا التقرير عنه محدود.",
                                "{sid}: no verified evidence was extracted from it, so this report says little about it."),
    "gaps_dimension_empty": ("لا مصدر في المجموعة يوثّق «{dimension}»، فالمراجعة لا تقارن الأعمال على هذا البعد.",
                             "No source in the set documents \"{dimension}\", so the review cannot compare the work on that axis."),

    "footer_auto": ("*أُنتج هذا التقرير آليًا ضمن نظام وكلاء متعددين؛ التوقيع البشري مطلوب قبل الاعتماد عبر قائمة human_review_checklist.md.*",
                    "*This report was produced automatically by a multi-agent system; human sign-off is required through human_review_checklist.md before it is used.*"),

    # -- appendices -------------------------------------------------------------
    "attr_id": ("الدليل", "Evidence"),
    "attr_source": ("المصدر", "Source"),
    "attr_place": ("الموضع", "Location"),
    "attr_verbatim": ("اقتباس حرفي", "Verbatim"),
    "attr_confidence": ("الثقة", "Confidence"),
    "yes": ("نعم", "yes"),
    "no": ("لا", "no"),
    "audit_total": ("إجمالي أحداث السجل: {total}، أخطاء: {errors}، أحداث موافقة: {approvals}.",
                    "Audit events: {total}, errors: {errors}, approval events: {approvals}."),
    "audit_dist": ("توزيع الأحداث: {dist}.", "Event distribution: {dist}."),
    "audit_file": ("السجل الكامل: audit.jsonl", "Full log: audit.jsonl"),
    "guard_count": ("عدد المقاطع المرفوضة لعدم الإسناد: {count}.", "Fragments removed for lack of grounding: {count}."),
    "guard_kinds": ("أنواع الرفض: {kinds}.", "Rejection kinds: {kinds}."),
    "guard_none": ("لم يُستخدم نموذج لغوي في هذا التشغيل.", "No language model was used in this run."),
    "guard_type": ("النوع", "Kind"),
    "guard_excerpt": ("المقطع المرفوض", "Rejected fragment"),
    "guard_reason": ("السبب", "Reason"),
    "attr_status": ("الحالة", "Status"),
    "verified_word": ("متحقق", "verified"),
    "unverified_word": ("غير متحقق", "unverified"),
    "reason_quote_mismatch": ("غير متحقق: الاقتباس غير مطابق للنص المصدر (تطابق {matched} من {length} حرفًا ثم اختلف)",
                              "unverified: the quote does not match the source text (matched {matched} of {length} characters, then diverged)"),
    "reason_unverified": ("غير متحقق: لم يمرّ على فحص المطابقة", "unverified: has not passed the matching check"),
    "unverified_evidence_none": ("لا توجد أدلة غير متحققة في هذا التشغيل.",
                                 "No unverified evidence in this run."),
    "unverified_evidence_item": ("{eid} · {sid} · {reason} — «{quote}»",
                                 "{eid} · {sid} · {reason} — \"{quote}\""),
    "number_unsupported_mark": (" (غير مسند)", " (unsupported)"),
    "integrity_heading": ("حالة التحقق:", "Verification status:"),
    "integrity_status_partial": ("جزئي — التقرير مكتمل مع عناصر معلَّمة أدناه.",
                                 "partial - the report is complete, with the items below marked."),
    "integrity_unverified": ("أدلة غير متحققة: {count} (في القسم 3، مكتوب عليها «غير متحقق»).",
                             "Unverified evidence: {count} (listed in section 3 as unverified)."),
    "integrity_numbers": ("أرقام مفحوصة: {scanned}، منها غير مسند: {flagged}.",
                          "Numbers checked: {scanned}, unsupported: {flagged}."),
    "integrity_markers": ("مراجع معلّقة حُذفت من المتن: {count} ({markers}).",
                          "Unresolved citation markers removed from the body: {count} ({markers})."),
    "integrity_findings": ("ملاحظات نقدية تشير إلى أدلة غير موجودة: {count}.",
                           "Critical findings citing evidence that does not exist: {count}."),
    "limits_unknown_markers": ("وُجدت في مسودة التقرير مراجع بصيغة غير معروفة وأُزيلت: {schemes}. الصيغتان المسموحتان هما [S#] للمصادر و[E#] للأدلة فقط، وأي صيغة أخرى لا تصلح للإسناد ولا تُعدّ مرجعًا صحيحًا.",
                               "The draft cited markers in an unknown scheme and they were removed: {schemes}. Only [S#] for sources and [E#] for evidence are permitted; any other form carries no attribution and does not count as a valid citation."),
    "integrity_unknown_markers": ("مراجع بصيغة غير معروفة (غير [S#] و[E#]) حُذفت من المتن: {count} ({schemes}).",
                                  "Citation markers in an unknown scheme (not [S#] or [E#]) removed from the body: {count} ({schemes})."),

    # -- checklist -------------------------------------------------------------
    "checklist_title": ("قائمة المراجعة البشرية (Human-in-the-Loop sign-off)",
                        "Human-in-the-Loop sign-off checklist"),
    "checklist_task": ("المهمة: ", "Task: "),
    "checklist_blocking": ("بنود لا يجوز نشر التقرير قبل مراجعتها",
                            "Items that must be resolved before the report is used"),
    "checklist_none": ("- لا توجد ملاحظات عالية الخطورة.", "- No high severity findings."),

    # -- reviewer rationales -------------------------------------------------
    "attr_missing_rationale": ("الاقتباس المرتبط بالمصدر {sid} لم يُعثر عليه نصيًا في المستند المسترجع، ما يعني أن الاستخراج غير موثوق ويجوز أن يكون مفبركًا.",
                               "The quote attached to source {sid} was not found verbatim in the retrieved document, so the extraction is unreliable and may be fabricated."),
    "attr_missing_rec": ("إعادة استخراج الاقتباس من المستند الأصلي والتحقق منه يدويًا قبل الاعتماد عليه.",
                         "Re-extract the quote from the original document and verify it by hand before relying on it."),
    "m_no_dataset_rationale": ("{sid}: لا يوجد وصف واضح للعينة أو قاعدة البيانات، وهو نقص يمنع الحكم على قابلية التعميم.",
                               "{sid}: no clear description of the sample or dataset, which blocks any judgement about generalisability."),
    "m_no_dataset_rec": ("أضف وصفًا صريحًا لحجم العينة ومصدرها وتوزيعها.",
                         "Add an explicit description of the sample size, its origin and its distribution."),
    "m_no_method_rationale": ("{sid}: التصميم المنهجي غير موثق في الأدلة المستخرجة.",
                              "{sid}: the methodological design is not documented in the extracted evidence."),
    "m_no_method_rec": ("وضّح التصميم التجريبي أو التحليلي وقارن بخط الأساس.",
                        "Document the experimental or analytical design and compare against a baseline."),
    "m_no_stats_rationale": ("{sid}: لا توجد معالجة إحصائية للنتائج (دلالة، فترات ثقة، أو حجم أثر).",
                             "{sid}: no statistical treatment of the results (significance, confidence intervals or effect size)."),
    "m_no_stats_rec": ("أضف الفحص الإحصائي المناسب ومستوى الدلالة مع حجم الأثر.",
                       "Add the appropriate statistical test, the significance level and the effect size."),
    "m_no_repro_rationale": ("{sid}: لا مؤشر على إتاحة الشيفرة أو البيانات.",
                             "{sid}: no indication that the code or data are available."),
    "m_no_repro_rec": ("احفظ رابط الشيفرة والبيانات ونسخة من إعدادات التجريب.",
                       "Publish the code and data links plus a snapshot of the experimental settings."),
    "m_no_limits_rationale": ("{sid}: لم يُستخرج أي قيد أو محدودية.",
                              "{sid}: no limitation was extracted."),
    "m_no_limits_rec": ("أضف قسمًا صريحًا للقيود وحدود الصلاحية.",
                        "Add an explicit limitations section and the boundaries of validity."),
    "contradiction_rationale": ("تباين في النتائج حول المقياس ({metric}) بين {a} و{b}؛ قد يعكس اختلافًا في الإعداد المنهجي أو تعارضًا يستحق التوضيح.",
                                "The results disagree on the metric ({metric}) between {a} and {b}; this may reflect a different setup or a contradiction worth clarifying."),
    "contradiction_rec": ("قارن الإعدادات التجريبية (العينة، المقياس، خط الأساس) قبل تفسير التباين.",
                          "Compare the experimental settings (sample, metric, baseline) before interpreting the divergence."),
    "coverage_missing_rationale": ("محاور من موضوع البحث لم تغطيها المصادر المسترجعة: {terms}.",
                                   "Aspects of the research topic are not covered by the retrieved sources: {terms}."),
    "coverage_missing_rec": ("وسّع الاستعلامات لتشمل هذه المحاور وأعد البحث في قواعد بيانات إضافية.",
                             "Broaden the queries to cover these aspects and search additional databases."),
    "coverage_few_rationale": ("عدد المصادر المسترجعة قليل ({count})، ما يجعل التعميم في المراجعة الأدبية ضعيفًا.",
                               "Only {count} sources were retrieved, which makes the generalisation in the review weak."),
    "coverage_few_rec": ("وسّع نطاق البحث وزدّ ميزانية المصادر والصفحات.",
                         "Broaden the search and raise the source and page budgets."),
    "draft_fabricated_rationale": ("الاقتباس ({marker}) في المسودة يشير إلى مصدر غير موجود في قائمة المصادر المسترجعة.",
                                    "The citation ({marker}) in the draft points to a source that is not in the retrieved source list."),
    "draft_fabricated_rec": ("احذف الاقتباس أو أضف المصدر المقابل من المصادر المسترجعة.",
                             "Remove the citation or add the matching source from the retrieved set."),
    "draft_number_rationale": ("الرقم ({claim}) الوارد في المسودة لا يظهر في أي نص مسترجع.",
                               "The number ({claim}) used in the draft does not appear in any retrieved text."),
    "draft_number_rec": ("تحقق من الرقم من المصدر الأصلي أو أزله من المسودة.",
                         "Verify the number against the original source or remove it from the draft."),
    "draft_number_undetermined_rationale": ("الرقم ({claim}) في المسودة موجود في نص مسترجع لكن ليس في المصدر الذي تستشهد به الجملة؛ مصدره غير محسوم.",
                                            "The number ({claim}) in the draft appears somewhere in the retrieved text but not in the source the sentence cites; its provenance is undetermined."),
    "draft_number_undetermined_rec": ("أضف استشهادًا بالمصدر الذي يحمل الرقم فعلًا، أو أزل الرقم.",
                                      "Cite the source that actually carries the number, or remove it."),
    "draft_uncited_rationale": ("جملة رقمية في المسودة بلا استشهاد: {sentence}",
                                 "A numeric sentence in the draft carries no citation: {sentence}"),
    "draft_uncited_rec": ("أضف استشهادًا ([S#]) لكل ادعاء رقمي.",
                          "Attach a citation ([S#]) to every numeric claim."),
    "llm_number_note": (" (يحتوي على رقم غير موجود في المصادر المسترجعة: {numbers})",
                         " (contains a number that is not in the retrieved sources: {numbers})"),
}


LISTS: Dict[str, Dict[str, list]] = {
    "limits_list": {
        "ar": [
            "الاستخراج منهجي وقائم على القواعد (أقسام، عبارات مفتاحية)، ولا يحل محل قراءة الباحث المتأنية.",
            "لم يُقَبَل من مخرجات النموذج إلا ما طابق النص المسترجع حرفيًا، وحُذف ما لم يُسند.",
            "المراجع والأرقام مستخرجة من البيانات الوصفية المسترجعة فقط.",
            "لم تُفحص جودة النشر أو حالة مراجعة الأقران لكل مصدر.",
            "قائمة المراجع كاملة بقدر ما كان الاسترجاع كاملًا؛ فأي نقص فيها نقص في الاسترجاع.",
            "توفّر Crossref وarXiv بيانات وصفية ونصًا كاملًا عبر PDF، أما صفحات الناشر خلف الدفع فتُسجَّل «ملخص فقط» ولا تُستخدم كدليل.",
        ],
        "en": [
            "The extraction is rule based (sections, keyword cues) and does not replace a close reading by the researcher.",
            "Only verbatim model output was kept; ungrounded fragments were removed.",
            "References and numbers are rendered from the retrieved metadata only.",
            "Publication quality and peer review status were not assessed per source.",
            "The citation list is as complete as the retrieval was; gaps there are retrieval gaps.",
            "Crossref and arXiv provide metadata and full text over PDF; publisher pages behind a paywall are recorded as abstract only and never used as evidence.",
        ],
    },
    "checklist_items": {
        "ar": [
            "- [ ] التحقق من أن كل اقتباس في التقرير موجود حرفيًا في المصدر (سجل الإسناد).",
            "- [ ] مراجعة الاستعلامات المستخدمة وتوسيعها إن لزم.",
            "- [ ] التحقق من دقة أرقام النتائج في الجداول من مصادرها الأصلية.",
            "- [ ] اعتماد نمط التوثيق المطلوب (APA/Chicago/MLA/BibTeX).",
            "- [ ] مراجعة ما لم يتحقق منه النظام: صفحات لم تُفتح، مصادر بلا نص كامل.",
        ],
        "en": [
            "- [ ] Confirm that every quote in the report exists verbatim in its source (attribution audit).",
            "- [ ] Review the queries used and widen them if needed.",
            "- [ ] Verify the accuracy of every number in the tables against the original sources.",
            "- [ ] Approve the requested citation style (APA/Chicago/MLA/BibTeX).",
            "- [ ] Review what the system could not verify: pages that failed to open, sources without full text.",
        ],
    },
}


def t_list(key: str, language: str = "ar") -> list:
    if key not in LISTS:
        raise KeyError("unknown list key: " + key)
    return list(LISTS[key][normalize_language(language)])


def normalize_language(language: Optional[str]) -> str:
    code = (language or "ar").strip().lower()[:2]
    return code if code in SUPPORTED_LANGUAGES else "ar"


def language_label(language: str) -> str:
    return {"ar": "العربية", "en": "English"}.get(normalize_language(language), language)


def t(key: str, language: str = "ar", **fmt) -> str:
    """Return the string for the given language, formatted with the arguments."""
    if key not in STRINGS:
        raise KeyError("unknown string key: " + key)
    ar, en = STRINGS[key]
    text = ar if normalize_language(language) == "ar" else en
    if fmt:
        return text.format(**fmt)
    return text
