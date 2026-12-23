# rscholar: نظام متعدد الوكلاء للبحث الأكاديمي ومراجعة الأبحاث

**العربية** | [English](README.md)

نظام بايثون يؤدي مهمتين: يبني مراجعة أدبية حول موضوع بحثي، أو يراجع ورقة تعطيه إياها مراجعة نقدية.
في الحالتين يخرج تقريرًا كل جملة فيه مرتبطة بمصدر استرجعه النظام فعلًا، ومعه الملفات التي تتيح لك
التحقق من الادعاء بنفسك.

يعمل كخمسة وكلاء بترتيب ثابت: وكيل ينسّق، ووكيل يسترجع المصادر، ووكيل يستخرج الأدلة، ووكيل ينقد،
ووكيل يكتب التقرير وقائمة المراجع. كل إجراء ذي أثر يمرّ عبر بوابة موافقة بشرية ويُكتب في سجل تدقيق
بصيغة JSONL.

الاعتماديات: المكتبة القياسية فقط. حزمة `pypdf` اختيارية ولا تُستخدم إلا لاستخراج نص PDF.

منذ الإصدار 2.0.0 يمكن للخط أن يستعين بنموذج لغوي في القراءة والنقد والصياغة. الافتراضي (`--llm auto`)
أن يستخدم أول مزوّد مدعوم يجد مفتاحه في البيئة، ويبقى على المسار الحتمي إذا لم يجد مفتاحًا. وفي
الحالتين لا يكتب شيئًا لم يتحقق منه الكود مقابل النص المسترجع.

---

## 1. خارطة التنفيذ → ما نُفِّذ فعليًا

| المرحلة في المواصفة | ما نُفِّذ | الملفات |
| --- | --- | --- |
| 1. العقود والحالة | ResearchTask و SourceRecord و EvidenceItem و ReviewFinding و AuditEvent و RunState كـ dataclasses مع تحقق صارم وقت التشغيل (SchemaError)، وحالة مشتركة واحدة | rscholar/schemas.py، rscholar/state.py |
| 2. المنسق + أداة المتصفح | حلقة plan ثم research ثم read ثم review ثم synthesize ثم finalize مع عدّاد خطوات وفحص شروط الانتقال بين المراحل، وBrowserTool بمهلات وحدود صفحات وقائمة نطاقات مسموحة واحترام robots.txt | rscholar/agents/orchestrator.py، rscholar/tools/browser.py |
| 3. القراءة والاسترجاع | تقسيم إلى مقاطع مع موضع داخل المصدر (صفحة أو قسم)، وفهرس BM25 يدعم العربية (حذف التشكيل والتطويل وتوحيد الألف)، واسترجاع الأدلة عبر LocalIndex | rscholar/tools/retrieval.py، rscholar/agents/reader.py |
| 4. المراجعة النقدية والصياغة | فحص الإسناد الحرفي، وفحص المنهجية (العينة والبيانات والإحصاء والقيود وإتاحة الشيفرة)، وكشف التناقضات وفجوات التغطية، وفحص المسودة (اقتباس مُختلق ورقم غير مسنود)، ثم مصفوفة المقارنة ومراجع APA/Chicago/MLA/BibTeX | rscholar/agents/reviewer.py، rscholar/agents/synthesis.py، rscholar/citations.py |
| 5. الحوكمة والاختبار | HumanApprovalGate بمستويات خطورة (safe/sensitive/restricted)، وسجل تدقيق JSONL لكل فعل، و162 اختبارًا تغطي العقود والوحدة والإسناد ضد الهلوسة والسيناريوهين المرجعيين وطبقة النموذج | rscholar/approval.py، rscholar/audit.py، tests/ |

---

## 2. الأدوار والفصل المعرفي

| الوكيل | يقرأ | يكتب | لا يفعل |
| --- | --- | --- | --- |
| OrchestratorAgent | حالة المهمة | الخطة وقرارات الانتقال وملخص التشغيل | لا يستخرج أدلة بنفسه |
| BrowserResearchAgent | الاستعلامات | SourceRecord ولقطات المصدر | لا يحكم على المنهجية |
| ReaderEvidenceAgent | نصوص المصادر | EvidenceItem بمقتطف حرفي وموقع | لا يصوغ استنتاجات |
| CriticalReviewerAgent | الأدلة والمسودة | ReviewFinding مصنّفة بالخطورة | لا يكتب التقرير |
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
| نشر المخرجات publish_artifact | sensitive | يوقف إلا إذا كان المقرِّر تلقائيًا (`--approval auto`)؛ `interactive` يسأل، و`deny` يرفض |
| تنفيذ أوامر طرفية shell_exec | restricted | مرفوضة دائمًا |
| كتابة خارج مجلد التشغيل | restricted | مرفوضة (تستنتجها البوابة من المسار) |
| نداء النموذج llm_call_external | sensitive | يمرّ بنفس البوابة ويُسجَّل؛ وإذا مُنع يكمل التشغيل على المسار الحتمي |

البوابة لا تنفّذ شيئًا بنفسها: تُرجع قرارًا فقط، والوكيل يلتزم به. عند المنع تُكتب
approval_request.json وتتحول حالة المهمة إلى blocked مع بقاء كل المخرجات على القرص.

## 5. منع الهلوسة

1. كل اقتباس يُخضع لمطابقة حرفية مع نص المصدر (quote_is_verbatim) مع تسامح التشكيل والتطويل.
2. أي اقتباس لا يطابق يُوسم verified=false ويُنتج ملاحظة unsupported_claim بخطورة عالية.
3. كل علامة استشهاد في التقرير ([S#] للمصادر و[E#] للأدلة) تُتحقَّق مقابل المصادر المسترجعة قبل
   حفظ التقرير. وأي علامة بصيغة أخرى، مثل [C1] أو [R2]، تُحصى لكل بادئة، وتُزال من المتن،
   وتُذكر في قسم الحدود، فلا يمكن أن يُقرأ التقرير «نظيفًا» وهي موجودة.
4. الأرقام الواردة في مسودة المستخدم تُقارن بالمتن المسترجع؛ والرقم غير الموجود يُرفع كـ
   unsupported_claim بخطورة عالية.
5. صفحات الدخول والدفع (login/paywall) تُرفض صراحةً فلا يتحول نص "Sign in with:" إلى نتيجة بحث.
6. مخرجات النموذج تخضع لنفس القواعد: اقتباس غير حرفي يُحذف، وملاحظة تستشهد بدليل غير موجود تُحذف
   بسبب مسمّى، وجملة تحمل رقمًا غير مسنود تُوسم، وكل حذف يُحصى في التقرير.

## 6. التشغيل

~~~bash
# من جذر المستودع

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
| report.md | التقرير: ملخص، منهجية، نتائج مجمّعة، جدول مقارنة، مراجعة نقدية، فجوات، حدود، مراجع، ملحق الإسناد، ملحق التدقيق |
| literature_matrix.csv | مصفوفة المقارنة (منهجية وعينة ونتيجة وقيود وعدد الأدلة ومستوى التحقق) |
| references_apa.txt / references.bib | المراجع منسّقة |
| attribution_audit.csv | لكل دليل: المصدر، الموضع، هل الاقتباس حرفي، الثقة |
| number_provenance.csv | لكل رقم في التقرير: السطر، الرقم، نوعه، ومن أين جاء (اقتباس دليل / نص المصدر / بيانات وصفية / قيمة نظام / بنية) |
| state.json | الحالة المشتركة الكاملة (مصادر وأدلة وملاحظات) |
| audit.jsonl | سجل زمني لكل فعل: الوكيل، الإجراء، تجزئة الإدخال، الملخص، حالة الموافقة |
| run_summary.json | الحالة والأعداد، والوضع الذي كتب النقد، وتوزيع التصنيفات، وعدد التصحيحات |
| human_review_checklist.md | بنود التوقيع البشري قبل النشر |
| sources/S*.txt و evidence/E*.json | لقطات المصدر وملفات الأدلة |

## 8. الاختبارات (162 اختبارًا)

* العقود: رفض الرسائل الناقصة أو غير المطابقة للأنواع.
* الوحدة: البوابة، وحدود الصفحات، ومنع الحلقات، وrobots.txt، وBM25، والتقطيع، وتطبيع العربية.
* الإسناد ضد الهلوسة: مطابقة الاقتباس الحرفي، وكشف العلامات المُختلقة، وكشف الأرقام غير الموجودة.
* سيناريو (أ): مراجعة ورقة PDF مع مسودة، وتنتج ملاحظات منها اثنتان عاليتا الخطورة
  (اقتباس [S7] مُختلق ورقم 97% غير مسنود).
* سيناريو (ب): مراجعة أدبية، وكل العلامات تُحل، وكل الأدلة verified=True.
* الحوكمة: نفاد ميزانية الخطوات يوقف المهمة (blocked)، ومنع البوابة للنشر يوقفها أيضًا.
* طبقة النموذج: الاستخراج والنقد والصياغة مقابل نقل محاكى وسيرفر HTTP محلي يرد بالشكل الذي يبعته
  المزوّد فعلًا، ومعها محوّلات المزوّدين ولغة التقرير.
* التقرير نفسه: ترقيم الأقسام، وألا يعيد القسم ٦ ما في القسم ٥، وتعريفات التصنيفات والتصحيح
  التلقائي، وسطر الوضع الذي يقول ما يبقى من القواعد.

## 9. الحدود المعلنة

* بلا `--llm` يكون الاستخراج قائمًا على القواعد (أقسام وعبارات مفتاحية)، ولا يقرأ الورقة كما يقرأها
  باحث. ومع نموذج مضبوط يقرأ أعمق، لكن كل اقتباس يبقى خاضعًا للمطابقة الحرفية ويُحذف إن لم يطابق.
* التقرير يقول أي وضع كتب النقد. في وضع `llm` نقد المنهجية من النموذج، فجودته تتبع جودة النموذج.
* التغطية محدودة بالاسترجاع: مقتطفات قصيرة لكل مصدر، لا تقييم شامل لكل ورقة.
* Crossref وarXiv يعطيان بيانات وصفية ومقالات كاملة عبر PDF؛ أما صفحات الناشر خلف الدفع
  فتُسجَّل كـ «ملخص فقط» ولا تُستخدم كدليل.
* Springer وOpenAlex وواجهات أخرى تحتاج موافقة بشرية عند إضافتها خارج allowed_domains.
* دور النموذج نفسه غير قابل للتكرار: نفس الإدخال قد يعطي نقدًا مختلفًا. الفحوص حوله حتمية،
  وسكربت المقارنة موجود ليجعل الفرق ظاهرًا.

## 10. طبقة النموذج اللغوي (LLM)

### أين يُستدعى النموذج وأين يبقى القرار في الكود

| الموضع | دور النموذج | ما يبقى في الكود |
| --- | --- | --- |
| ReaderEvidenceAgent | استخراج أعمق للفكرة والمنهجية ونوع العينة والقيود | مطابقة كل اقتباس حرفيًا مع نص المصدر؛ وما لا يطابق يُحذف |
| CriticalReviewerAgent | اكتشاف ثغرات منهجية غير مباشرة وتناقض بين الفرضية والنتيجة | الدليل المُستشهَد به لا بد أن يكون موجودًا ويخص المصدر المستهدف؛ والرقم غير الموجود يُوسم unverified |
| SynthesisCitationAgent | سرد أكاديمي مترابط ومقارنة موضوعية بين الأوراق | حذف أي جملة فيها رقم أو اقتباس أو علامة استشهاد غير مُسنَدة، وإحصاؤها |
| Orchestrator + Browser | لا يُستدعى | الميزانية ومنع الحلقات وحالة blocked تبقى في الكود |
| HumanApprovalGate | لا يُستدعى | قرار الصلاحية في الكود؛ ونداء النموذج نفسه إجراء sensitive يمرّ بالبوابة |
| GroundingGuard | لا يُستدعى | فحص كل مخرج: اقتباس حرفي، رقم موجود، علامة استشهاد محلولة |

### الأوضاع الأربعة

`--llm-evidence-mode` يحدد من يكتب النقد وما الذي يبقى من القواعد. قيمته الافتراضية `auto`.

| الوضع | النقد | ما يبقى من فحص القواعد |
| --- | --- | --- |
| `auto` (الافتراضي) | يُحلّ إلى `llm` عند توفّر نموذج، مسمّى بـ`--llm` أو مكتشَف به، وإلى `deterministic` عند غيابه | بحسب الوضع الذي يُحلّ إليه |
| `llm` | النموذج وحده؛ والقواعد المنهجية لا تعمل، حتى لو رجع النموذج فاضيًا (يُسجَّل `llm_critique_fallback`) | التناقضات بين المصادر، وتغطية البحث |
| `both` | محرك القواعد والنموذج معًا | كلها: المنهجية والتناقضات والتغطية |
| `deterministic` | محرك القواعد وحده، بلا أي نداء نموذج في الرحلة | كلها |

فحص الإسناد (مطابقة الاقتباس الحرفي) وفحص المسودة تحقق لا نقد، فيعملان في كل الأوضاع. والقسم ٥
من التقرير يبدأ بالوضع الذي كتب النقد، فلا يحتاج القارئ أن يخمّن أي وضع عمل.

### التصنيفات الخمسة والتصحيح التلقائي

كل ملاحظة تحمل تصنيفًا واحدًا فقط:

| التصنيف | عمّ يتحدث |
| --- | --- |
| `methodology` | كيف صُممت الدراسة أو نُفِّذت أو أُبلغ عنها: العينة، الضابط، خط أساس مثبَّت، إعداد لم يُوصف، قابلية التكرار، الصلاحية الخارجية، إحصاءة غير مذكورة |
| `unsupported_claim` | استنتاج لا تسنده الأدلة المقاسة |
| `gap` | ما لا تحتويه الأدبيات: لا عمل سابق يتناول السؤال، أو شريحة أو سياق لا يتناوله أي مصدر |
| `clarity` | الصياغة أو البنية تحجب المحتوى |
| `citation_error` | مرجع ناقص أو خاطئ أو لا يسند الجملة المعلَّق عليها |

الـprompt يعرّف كل تصنيف بمثال ومثال مضاد، ويقول صريحًا إن الخلل داخل الورقة ليس فجوة. وفوق
الـprompt يفحص الكود التسمية: ملاحظة مصنّفة `gap` ومتنها يصف خللًا في التصميم أو الإبلاغ ولا يصف
نقصًا في الأدبيات تُصحَّح إلى `methodology`. والقيمة الأصلية والكلمة التي حرّكت التصنيف تُكتب في
سجل التدقيق كحدث `finding_category_corrected`، ويذكر التقرير عدد ما صُحّح. والتصحيح في اتجاه واحد
عن قصد: التصحيح الصامت في الاتجاه الآخر لا دليل عليه بعد.

### المزوّدون

| المزوّد | البروتوكول | العنوان الافتراضي | متغير البيئة للمفتاح |
| --- | --- | --- | --- |
| OpenAI | openai-compatible | https://api.openai.com/v1 | OPENAI_API_KEY |
| Groq | openai-compatible | https://api.groq.com/openai/v1 | GROQ_API_KEY |
| OpenRouter | openai-compatible (مع HTTP-Referer و X-OpenRouter-Title) | https://openrouter.ai/api/v1 | OPENROUTER_API_KEY |
| Google Gemini | gemini (generateContent الأصلي) | https://generativelanguage.googleapis.com/v1beta | GEMINI_API_KEY |
| Ollama (محلي) | openai-compatible | http://127.0.0.1:11434/v1 | لا يحتاج |
| vLLM (محلي) | openai-compatible | http://127.0.0.1:8000/v1 | لا يحتاج |
| LM Studio (محلي) | openai-compatible | http://127.0.0.1:1234/v1 | لا يحتاج |
| أي خادم متوافق | openai-compatible | يُمرَّر صراحةً بـ`--llm-base-url` | اختياري |

لكل مزوّد اسم نموذج افتراضي يمكن تجاوزه بـ`--llm-model`، والافتراضي في Groq هو
`openai/gpt-oss-120b`.

### كيف يُختار المزوّد

`--llm` افتراضيًا `auto`. في هذا الوضع يبحث التشغيل عن مفتاح في البيئة بهذا الترتيب:
`OPENAI_API_KEY`، `GROQ_API_KEY`، `OPENROUTER_API_KEY`، `GEMINI_API_KEY`. وأول مفتاح يجده هو الذي
يحدد المزوّد. وإذا لم يجد شيئًا فلا يُنادَى أي نموذج، ويجري التشغيل على المسار الحتمي بلا خطأ.
والمزوّد المسمّى صراحةً يتقدّم على `auto` دائمًا.

الاختيار يُسجَّل مرتين: في `audit.jsonl` كحدث `llm_provider_selected` وفيه المزوّد والموديل واسم
المتغيّر الذي تعرّف عليه النظام، وفي القسم ٥ من التقرير كسطر يقول أي مزوّد اختير ولماذا. واسم
المتغيّر وحده هو الذي يُكتب، لا قيمته.

ملف المفتاح لا يدخل في `auto`، لأن الملف يسمّي مفتاحًا ولا يسمّي المزوّد الذي يخصه. فمع
`--llm-key-file` بلا مزوّد مسمّى، يبقى التشغيل حتميًا والتقرير يقول ذلك. وللاستفادة من الملف سمِّ
المزوّد: `--llm groq --llm-key-file ~/groq.key`.

### إعداد المفتاح

المفتاح لا يُمرَّر في سطر الأوامر أبدًا. يُقرأ من متغير بيئة المزوّد، أو من ملف بـ`--llm-key-file PATH`
لتجربة محلية. وملف مفقود أو فارغ يوقف التشغيل برسالة واضحة قبل أي نداء، والمفتاح لا يُطبع ولا يُكتب
في أي مخرج.

~~~bash
# المفتاح من متغير البيئة
export GROQ_API_KEY=...
python3 -m rscholar.cli --root runs lit-review --topic "..." --llm groq

# المفتاح من ملف، بعيدًا عن متغيرات البيئة
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm groq --llm-key-file ~/groq.key
~~~

### لغة التقرير

لغة التقرير خيار على مستوى المهمة (`ResearchConstraints.language`، و`--lang ar` أو `--lang en`)،
ويشمل كل عنوان وجدول وشرح وملاحظة نقدية، وقائمة المراجعة البشرية، وقائمة حدود التقرير، وطلب
النموذج نفسه. ونص الأدلة يبقى حرفيًا بلغة المصدر.

~~~bash
python3 -m rscholar.cli --root runs lit-review --topic "..." --lang en
python3 -m rscholar.cli --root runs lit-review --topic "..." --lang ar
~~~

### الواجهة الواحدة

~~~python
response = client.complete(LLMRequest(
    system_prompt=...,   # تعليمات الاستخراج أو النقد أو الصياغة
    user_payload=...,    # السياق المقيَّد فقط: مقاطع مرتّبة + أدلة
    temperature=0.0,     # من 0.0 إلى 0.2 للتحليل والنقد
    max_tokens=1200,
    timeout_s=60.0,
    response_format="json"))
~~~

أي نقطة متوافقة مع OpenAI (Ollama محلي، vLLM، LM Studio، أو سحابة) تمرّ عبر
OpenAICompatibleClient، وGemini عبر GeminiClient، وNullClient يحفظ المسار الحتمي عند غياب نموذج.

### السياق المقيَّد

BoundedContext يختار من فهرس BM25 أفضل المقاطع حتى سقف `--llm-context-chars` (6000 افتراضيًا).
وعناصر الأدلة تحتفظ بمعرّفاتها الحقيقية `[E#]`، وهي نفسها التي يتحقق منها الحارس؛ أما المقطع
المسترجع فيُعرض `[C#]` وغير قابل للاستشهاد، ولو استشهد به النموذج تُحصى العلامة وتُزال.

### ما يمنع النموذج من تجاوز طبقة الإسناد

1. الاستخراج: يُقبل الاقتباس فقط إذا وُجد حرفيًا في نص المصدر، وإلا يُحذف ويُسجَّل في التدقيق.
2. النقد: تُحذف الملاحظة التي تستشهد بدليل غير موجود، أو بدليل يخص مصدرًا آخر، بسبب مسمّى
   (`no_valid_evidence`، `evidence_from_other_source`، `target_not_retrieved`، `category_out_of_set`،
   `severity_out_of_set`، `empty_rationale`، `no_evidence_cited`). والملاحظة التي تحتوي رقمًا غير
   موجود تُوسم supported=false وتُحمَل إلى قائمة المراجعة البشرية. ونص النموذج نفسه يُحفظ مع كل رفض.
3. الصياغة: تُحذف الجملة كاملة إذا حملت رقمًا أو اقتباسًا أو علامة استشهاد غير مُسنَدة، وتُحصى
   المحذوفات في ملحق ج داخل التقرير.
4. الحوكمة: كل استدعاء يمرّ على بوابة الموافقة كإجراء `llm_call_external` ويُسجَّل في audit.jsonl؛
   فإذا مُنع النموذج يعود النظام إلى المسار الحتمي دون أن يفشل التشغيل.
5. لا يولّد النموذج أبدًا مرجعًا أو رقمًا أو اقتباسًا: هو يقترح، والكود هو الذي يقرّر.

### ماذا يحمل القسمان ٥ و٦

القسم ٥ يطبع كل الملاحظات، مرقّمة بالبنود المطبوعة فعليًا، ويبدأ بالوضع الذي كتب النقد وبالتصنيفات
المستخدمة. والقسم ٦ يحمل ما لم يقله القسم ٥ فقط: فجوات النموذج التي ليست ملاحظة عنده، وما لا
تستطيع المجموعة حسمه (مصدر بلا دليل متحقق، أو بُعد في المصفوفة لا يملأه أي مصدر)، وسطرًا واحدًا
يشير إلى الملاحظات المصنّفة «فجوة بحثية». وإذا لم يكن هناك جديد يقوله في سطر واحد.

### التشغيل

~~~bash
# نموذج محلي (Ollama أو vLLM)
python3 -m rscholar.cli --root runs lit-review --topic "retrieval augmented generation evaluation" \
    --llm ollama --llm-model qwen2.5:7b --llm-base-url http://127.0.0.1:11434/v1

# نموذج سحابي، والمفتاح من متغير بيئة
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

# محرك القواعد والنموذج معًا
python3 -m rscholar.cli --root runs lit-review --topic "..." \
    --llm groq --llm-evidence-mode both

# تقرير بالإنجليزية
python3 -m rscholar.cli --root runs lit-review --topic "..." --lang en

# مزوّد مكتوب بلا شبكة، لرؤية مسار الرفض دون مفتاح
python3 examples/llm_assisted_run.py --scripted --task-id llm-demo
~~~

ضبط الميزانية وإعادة المحاولة: `--llm-timeout` (60 ثانية)، `--llm-temperature` (0.0)،
`--llm-context-chars` (6000)، `--llm-max-tokens` (0 يعني 4096)، `--max-evidence-per-source`
(0 يعني 8).

### سكربت المقارنة

`examples/llm_compare.py` يشغّل نفس الـfixtures مرتين، مرة حتمية ومرة بالنموذج، ويطبع جدول فرق
ويكتب JSON فيه الرجلان واستهلاك التوكن وكل خطأ بجسمه وrequest id.

~~~bash
python3 examples/llm_compare.py --api-key-file ~/groq.key --out compare.json
python3 examples/llm_compare.py --scripted --out compare-scripted.json   # بلا شبكة، لفحص السكربت نفسه
python3 examples/llm_compare.py --api-key-file ~/groq.key --probe        # نداء واحد صغير لفحص المفتاح
~~~

## 11. English summary

rscholar is a dependency-free multi-agent pipeline for academic research and paper review. Five
agents in a fixed order retrieve sources, extract verbatim evidence, criticise methodology and
attribution, and write the report and the references, all behind a human approval gate and a JSONL
audit trail. Since 2.0.0 it can also call a language model for reading, critique and synthesis: the
model stays off until a backend is named with `--llm`, and every quote, number and citation marker
it produces is re-checked in code against the retrieved sources, with the removals counted in the
report. Eight provider backends share one interface, the key comes from the environment or from a
file, and the report can be written in Arabic or English.

## 12. الإصدار 2.0.0

### الترقية من v1

* `--llm` أصبح افتراضيًا `auto`: إذا كان في بيئتك مفتاح لأحد المزوّدين المدعومين، فسيستخدمه v2 في موضع لم يكن v1 ينادي فيه أي نموذج. استخدم `--llm none` لضمان سلوك v1.
* وعندما يكون هناك نموذج، فالنقد الآن من النموذج افتراضيًا (`llm`)، بينما كان v1 يمزج القواعد بالنموذج. أضف `--llm-evidence-mode both` لاستعادة المزيج القديم.

### ما تغيّر

* نموذج لغوي يمكنه تولّي القراءة والنقد والصياغة، خلف نفس فحوص الإسناد.
* `--llm auto` يختار المزوّد من البيئة، والاختيار مسجَّل في سجل التدقيق وفي التقرير.
* ثمانية مزوّدين بواجهة واحدة، والمفتاح من متغير بيئة أو من ملف.
* `--llm-evidence-mode` بأربع قيم، والوضع مطبوع في التقرير.
* خمسة تصنيفات بتعريفات، وتصحيح تلقائي من `gap` إلى `methodology` حين يصف المتن خللًا في التصميم.
* القسم ٦ لم يعد يعيد القسم ٥: يحمل الفجوات التي ليست ملاحظات، وما لا تستطيع المجموعة حسمه، وإشارة
  إلى الملاحظات المصنّفة فجوات.
* حارس العلامات يرى أي صيغة `[حرف+رقم]`، لا `[S#]` و`[E#]` فقط.
* سكربت المقارنة، وملخص تشغيل يسجّل الوضع وتوزيع التصنيفات وعدد التصحيحات.
