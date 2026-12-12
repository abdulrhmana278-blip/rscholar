# rscholar — نظام متعدد الوكلاء للبحث الأكاديمي ومراجعة الأبحاث

نظام بايثون متعدد الوكلاء يعمل كفريق: **منسق عام** يوزّع العمل، و**وكيل بحث** يسترجع المصادر،
و**وكيل قراءة** يستخرج الأدلة، و**وكيل مراجعة نقدية** يفحص المنهجية والإسناد، و**وكيل توليف**
يبني التقرير والمراجع — تحت حوكمة موافقة بشرية وسجل تدقيق كامل.

الاعتماديات: المكتبة القياسية فقط (بلا أي حزمة خارجية)؛ حزمة pypdf اختيارية وتُستخدم لاستخراج نص PDF فقط.

---

## 1. خارطة التنفيذ → ما نُفِّذ فعليًا

| المرحلة في المواصفة | ما نُفِّذ | الملفات |
| --- | --- | --- |
| 1. العقود والحالة | ResearchTask و SourceRecord و EvidenceItem و ReviewFinding و AuditEvent و RunState كـ dataclasses مع تحقق صارم وقت التشغيل (SchemaError)، وحالة مشتركة واحدة | rscholar/schemas.py، rscholar/state.py |
| 2. المنسق + أداة المتصفح | حلقة plan ثم research ثم read ثم review ثم synthesize ثم finalize مع عدّاد خطوات، وفحص شروط الانتقال بين المراحل، وBrowserTool بمهلات وحدود صفحات وقائمة نطاقات مسموحة واحترام robots.txt | rscholar/agents/orchestrator.py، rscholar/tools/browser.py |
| 3. القراءة والاسترجاع | تقسيم إلى مقاطع مع بيانات مصدر (صفحة/قسم)، فهرس BM25 محلي يدعم العربية (حذف التشكيل والتطويل وتوحيد الألف)، واسترجاع الأدلة عبر LocalIndex | rscholar/tools/retrieval.py، rscholar/agents/reader.py |
| 4. المراجعة النقدية + الصياغة | فحص الإسناد الحرفي، وفحص المنهجية (العينة والبيانات والإحصاء والقيود وإتاحة الشيفرة)، وكشف التناقضات وفجوات التغطية، وفحص المسودة (اقتباس مُختلق ورقم غير مسنود)، ثم مصفوفة المقارنة ومراجع APA/Chicago/MLA/BibTeX | rscholar/agents/reviewer.py، rscholar/agents/synthesis.py، rscholar/citations.py |
| 5. الحوكمة والاختبار | HumanApprovalGate بمستويات خطورة (safe/sensitive/restricted)، وسجل تدقيق JSONL لكل فعل، و39 اختبارًا يغطي العقود والوحدة والإسناد ضد الهلوسة وسيناريوهين مرجعين | rscholar/approval.py، rscholar/audit.py، tests/ |

---

## 2. الأدوار والفصل المعرفي

| الوكيل | يقرأ | يكتب | لا يفعل |
| --- | --- | --- | --- |
| OrchestratorAgent | حالة المهمة | الخطة وقرارات الانتقال وملخص التشغيل | لا يستخرج أدلة بنفسه |
| BrowserResearchAgent | الاستعلامات | SourceRecord ولقطات المصدر | لا يحكم على المنهجية |
| ReaderEvidenceAgent | نصوص المصادر | EvidenceItem بمقتطف حرفي وموقع | لا يصوغ استنتاجات |
| CriticalReviewerAgent | الأدلة والمسودة | ReviewFinding مصنّفة بالخطورة | لا ينسّق التقرير |
| SynthesisCitationAgent | المصادر والأدلة والملاحظات | report.md ومصفوفة المقارنة والمراجع | لا يضيف نصًا غير مسترجع |

## 3. عقود البيانات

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

كل رسالة تُتحقَّق عند الحدود: SourceRecord بلا عنوان، أو EvidenceItem بثقة خارج المدى 0-1،
أو ResearchConstraints بنمط توثيق غير معروف، ترفع SchemaError بدل أن تنتشر صامتة.

## 4. الحوكمة: بوابة الموافقة البشرية

| الإجراء | الخطورة | السلوك الافتراضي |
| --- | --- | --- |
| قراءة شبكة على نطاق مسموح (Crossref وarXiv وSemantic Scholar) | safe | موافقة تلقائية مع تدقيق |
| قراءة نطاق خارج القائمة | sensitive | يوقف حتى موافقة بشرية |
| نشر المخرجات publish_artifact | sensitive | يوقف عند أي موظف يدوي (خيارا approval: interactive أو deny) |
| تنفيذ أوامر طرفية shell_exec | restricted | مرفوضة دائمًا |
| كتابة خارج مجلد العمل | restricted | مرفوضة (تستنتجها البوابة من المسار) |

البوابة لا تنفّذ شيئًا بنفسها: تُرجع قرارًا فقط، والوكيل يلتزم به. عند المنع تُكتب
approval_request.json وتتحول حالة المهمة إلى blocked مع بقاء كل المخرجات على القرص.

## 5. منع الهلوسة

1. كل اقتباس يُخضع لمطابقة حرفية مع نص المصدر (quote_is_verbatim) مع تسامح التشكيل والتطويل.
2. أي اقتباس لا يطابق يُوسم verified=false ويُنتج ملاحظة unsupported_claim بخطورة عالية.
3. كل علامة استشهاد في التقرير ([S#] للمصادر و[E#] للأدلة) تُتحقَّق مقابل المصادر المسترجعة
   قبل حفظ التقرير، وأي علامة مجهولة تُحذف وتُسجَّل في التدقيق.
4. الأرقام الواردة في مسودة المستخدم تُقارن بالمتن المسترجع؛ الرقم غير الموجود يُرفع كـ
   unsupported_claim بخطورة عالية.
5. صفحات الدخول والدفع (login/paywall) تُرفض صراحةً فلا يتحول نص "Sign in with:" إلى نتيجة بحث.

## 6. التشغيل

~~~bash
cd research-agent

# مراجعة أدبية (شبكة حقيقية: Crossref + arXiv + Semantic Scholar)
python3 -m rscholar.cli --root runs lit-review \
    --topic "retrieval augmented generation evaluation" \
    --sources 6 --pages 16 --style chicago --task-id live-rag-001

# مراجعة نقدية لورقة مرفوعة (PDF أو رابط) مع مسودة
python3 -m rscholar.cli --root runs review-paper \
    --paper paper.pdf --draft draft.md --task-id paper-demo-001

# سيناريو مرجعي دون شبكة (مجموعة fixtures)
python3 -m rscholar.cli --root runs demo --corpus fixtures/corpus

# سجل التدقيق
python3 -m rscholar.cli --root runs audit --task-id live-rag-001

# الاختبارات
python3 -m pytest -q
~~~

## 7. المخرجات لكل مهمة

| الملف | المحتوى |
| --- | --- |
| report.md | التقرير بالعربية: ملخص، منهجية، نتائج مجمّعة، جدول مقارنة، مراجعة نقدية، فجوات، حدود، مراجع، ملحق الإسناد، ملحق التدقيق |
| literature_matrix.csv | مصفوفة المقارنة (منهجية وعينة ونتيجة وقيود وعدد الأدلة ومستوى التحقق) |
| references_apa.txt / references.bib | المراجع منسّقة |
| attribution_audit.csv | لكل دليل: المصدر، الموضع، هل الاقتباس حرفي، الثقة |
| state.json | الحالة المشتركة الكاملة (مصادر وأدلة وملاحظات) |
| audit.jsonl | سجل زمني لكل فعل: الوكيل، الإجراء، تجزئة الإدخال، الملخص، حالة الموافقة |
| human_review_checklist.md | بنود التوقيع البشري قبل النشر |
| sources/S*.txt و evidence/E*.json | لقطات المصدر وملفات الأدلة |

## 8. الاختبارات (39 اختبارًا)

* العقود: رفض الرسائل الناقصة أو غير المطابقة للأنواع.
* الوحدة: البوابة، وحدود الصفحات، ومنع الحلقات، وrobots.txt، وBM25، والتقطيع، وتطبيع العربية.
* الإسناد ضد الهلوسة: مطابقة الاقتباس الحرفي، وكشف العلامات المُختلقة، وكشف الأرقام غير الموجودة.
* سيناريو (أ): مراجعة ورقة PDF مع مسودة ← 6 ملاحظات منها اثنتان عاليتا الخطورة
  (اقتباس [S7] مُختلق ورقم 97% غير مسنود).
* سيناريو (ب): مراجعة أدبية ← تقرير كامل، كل العلامات تُحل، وكل الأدلة verified=True.
* الحوكمة: نفاد ميزانية الخطوات يوقف المهمة (blocked)، ومنع البوابة للنشر يوقفها أيضًا.

## 9. الحدود المعلنة

* الاستخراج قائم على القواعد (أقسام وعبارات مفتاحية)، ولا يقرأ الأوراق كما يقرأها باحث.
* لم يُستدعَ نموذج خارجي؛ كل نص في التقرير出自 من المستندات المسترجعة.
* التوثيق يقتصر على مقتطفات قصيرة لكل مصدر، لا على تقييم شامل لكل ورقة.
* Crossref وarXiv يعطيان بيانات وصفية ومقالات كاملة عبر PDF؛ أما صفحات الناشر خلف الدفع
  فتُسجَّل كـ «ملخص فقط» ولا تُستخدم كدليل.
* Springer وOpenAlex وواجهات أخرى تحتاج موافقة بشرية عند إضافتها خارج allowed_domains.

## 10. English summary

rscholar is a dependency-free multi-agent pipeline for academic research and paper review.
An orchestrator enforces the phase order (plan, research, read, review, synthesize, finalize),
the step budget and the transition conditions. A browser agent retrieves sources from Crossref,
arXiv and Semantic Scholar under a domain allow-list with timeouts, page caps and robots.txt.
A reader agent chunks and indexes documents (BM25, Arabic-aware normalisation) and extracts
verbatim evidence. A critical reviewer audits attribution, methodology, contradictions and
coverage, and checks a user draft for fabricated citations and unsupported numbers. A synthesis
agent builds the literature matrix and reference list and validates every citation marker before
the report is written. Every side-effecting action passes through a human approval gate, and
every action is written to a JSONL audit trail. Running python3 -m pytest -q executes 39 tests
covering contracts, the gate, attribution against hallucination, and the two reference scenarios.
