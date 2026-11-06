# EvolveAgent: первый исследовательский цикл качества AutoML

Статус: архитектурное направление согласовано пользователем 7 ноября 2026 года; этот документ уточняет контракт первой реализации. Продуктовый код по этому документу ещё не реализован.

## Цель и результат

Агент самостоятельно формулирует предложенное улучшение механизма FEDOT, строит две ревизии, сравнивает их экспериментально и передаёт независимому оценщику одну замороженную ревизию. Целевой результат — воспроизводимый практически значимый прирост качества на новых датасетах при прежнем бюджете запуска AutoML.

Первый цикл исследует классификацию с основной метрикой ROC-AUC. Регрессия и прогнозирование остаются защитными классами задач, когда их затрагивает код. Расширение основного статистического критерия на другие метрики требует новой версии протокола. Пройденные тесты, рабочий патч и `ready_for_quality` — промежуточные результаты.

Два бюджета различаются явно: одинаковый бюджет каждой стороны FEDOT определяет эффект улучшения; одинаковый полный бюджет исследования определяет пользу агента относительно другого способа поиска.

## Границы первой реализации

Входит: один исследовательский вопрос; не более двух содержательных ревизий; диагностика полного AutoML; разработочная обратная связь; отдельный выбор ревизии; один закрытый пакет подтверждения; журнал научного опыта; возобновление и параллельные проверки.

Переиспользуются `fix_lead`, применение патчей, сравнительные тесты FEDOT, `run_quality_side`, `_fedot_quality_worker`, `SharedPairScheduler`, atomic journal и действующая ProcedureLibrary. Существующие `run`, `quality-drain`, legacy `metric_study` и `decision_from_quality_jobs` сохраняют свой контракт. Их `KEEP` не преобразуется в новый `confirmed`.

Не входят: MCTS, автоматическое слияние, обучение LLM, новый выбор модели LLM, генерация произвольных исполняемых процедур, автоматическое продвижение научных правил и short-selector качества. Научная память v1 — журнал всех разработочных исходов; retrieval и изменение стратегий проверяются следующими абляциями.

## Неизменяемые ограничения

- Python `>=3.10,<3.12`; без новых runtime-зависимостей.
- Модель `z-ai/glm-5.3-flash`, без fallback. Planner и анализатор используют проверенный Scout-клиент, построитель ревизии — проверенный Fixer-клиент.
- 4 CPU на сторону, до 7 пар в одном общем scheduler.
- Нативный бюджет поиска FEDOT — 4500 секунд после получения слота; срок стороны — 5400 секунд; внешний watchdog — 10800 секунд.
- `Fedot(best_quality)`, обычный набор операций и включённый tuning. Записанные `search_ran=true` и `was_tuned=true` обязательны для научного результата; включённый флаг сам по себе их не заменяет.
- Ожидание compute-слота не расходует бюджет обучения. Время очереди публикуется отдельно.
- Отсутствующая, невалидная, неподтверждённая метрика или исчерпание бюджета дают `not_evaluated`; неопределённый эффект даёт `inconclusive`.
- Агент не читает результаты, KEEP/DROP или причины FINAL; допуск памяти также не зависит от них.
- Пользовательские изменения в рабочей ветке сохраняются. Не перестраивать существующий большой контроллер ради нового режима.

Эти численные ограничения относятся к `mode=research`. Отдельный native engineering acceptance использует существующий `smoke_registry()` без изменения его параметров: 150 секунд поиска, 180 секунд стороны, watchdog 600, 4 CPU, seed 42, без tuning. Допустимы только точные smoke descriptors и `load_smoke_fold`. Это явный отдельный профиль проверки исполнения; scientific `confirmed` для него запрещён.

## Архитектура и файлы

Новый пакет `fedotllm/agents/evolve/research/`:

- `protocol.py`: frozen dataclasses, строгий manifest, канонические идентичности, роли и валидация scope.
- `data.py`: проверка подготовленных assets, разбиения и train-only метаданные, загрузка исследовательского fold.
- `budget.py`: межпроцессное резервирование запросов/денег/сторон и завершение расходов.
- `evidence.py`: хранение проверенных результатов, DEV-проекция, журнал опыта, заморозка и учёт раскрытия FINAL.
- `analysis.py`: проверка матрицы результатов, A/A, выбор ревизии и отдельная политика подтверждения.
- `runner.py`: последовательность двух сторон внутри пары, рандомизация порядка, общий scheduler и адаптер настоящего worker.
- `agents.py`: предложение исследования и вызов настоящего Fixer с разрешённым контекстом.
- `coordinator.py`: переходы состояний одного исследования, восстановление и владение контроллером.
- `cli.py`: `research plan/run/resume/status/report`.

Ограниченные изменения существующего кода: регистрация команды в `__main__.py`; необязательный `research_data_contract` в `run_quality_side`; новая ветка `load_worker_fold`, которая проверяет этот контракт. Без поля исследовательского контракта старый путь не меняется.

`run_quality_jobs` сейчас фиксирует stock-first и не позволяет отключить stock cache на уровне пары. Для v1 адаптер использует более низкий публичный `run_quality_side` и исполняет пару в слоте общего `SharedPairScheduler`. Поэтому не требуется менять async-ветви старого исполнителя.

## Протокол данных и идентичность

`StudyProtocol` хранит `schema_version`, `mode`, `study_id`, `source_hash`, `environment_hash`, `baseline_registry_hash`, фиксированный профиль, seeds `(11,23,42)`, список bindings датасетов, политику анализа, общий бюджет и число запланированных закрытых сравнений `M`. Свойство `hash` возвращает канонический digest всего проверенного протокола. `load_protocol` также сохраняет проверенный origin path вне канонического содержимого. `ResearchProposal` хранит те же study/protocol/source identities, а не получает скрытый протокол целиком.

`DatasetBinding` содержит `dataset_id`, `group_id`, роль `calibration|dev|selection|final`, назначение `primary|guard`, полный `QualityDataset` descriptor, путь и SHA256 manifest подготовленных assets, digest разбиения и подтверждение происхождения/предыдущего раскрытия. Реальные IDs и пути задаёт контроллер до запуска; модель их не выбирает. Совпадение источника, OpenML data ID или группы между ролями запрещено. Соседние версии одного источника не становятся независимыми задачами. В v1 выбирается один представитель группы.

Новый loader обязателен: текущий `load_worker_fold` получает dataset из глобального реестра и игнорирует custom registry. Исследовательская ветка загружает descriptor из проверенного контракта и сверяет фактические assets и split digest до создания `Fedot`. Контракт содержит путь утверждённого protocol manifest и binding ID. `data_contract_from_spec` заново проверяет manifest, protocol hash и соответствие binding/role ожидаемой evaluation identity; самосогласованного hash произвольного словаря недостаточно.

Для DEV/calibration/selection classification используется StratifiedShuffleSplit 80/20 только official training partition с partition seed `20261107`; regression guards используют ShuffleSplit 80/20 с тем же partition seed. Forecasting guards берут последние forecast_horizon точек official training series для внутренней оценки, остальные предшествующие точки — для fit. ML seed не меняет split. Проверить достаточность: для classification минимум 5 объектов каждого класса в fit и наличие обоих классов в оценке, для regression fit больше 5 строк, для forecasting fit длиннее 3 * forecast_horizon. FINAL использует полное official training и official test, а для рядов — исходный замороженный временной holdout. Подбор модели и tuning используют только переданный training partition и внутреннюю CV. Train-only метаданные не включают validation/test строки или целевые значения. Guard roster фиксируется контроллером до метрик для всех требуемых ролей, а не только FINAL.

Контракт разбиения сохраняет происхождение строк, train/evaluation IDs и хэши содержимого. Дубли, пересечение, выход за границы и нарушение временного порядка запрещены. Произвольные пути и symlink-подмена manifest запрещены. Изменение asset или split требует нового protocol hash.

Исторические Arctic/Beer и уже просмотренные результаты 40 задач пригодны для диагностики. Их нельзя автоматически объявить новым независимым FINAL. Проверка происхождения свежих данных — обязательный preflight перед реальным запуском; синтетические fixtures не подтверждают качество.

Полная `ExperimentIdentity`: study/proposal/revision/protocol, роль, dataset/group/split, ML seed, исходный source hash, patch hash, фактический checkout hash стороны, environment, профиль, fidelity, сторона и физическая попытка. Worker artifacts каждой попытки имеют отдельный nonce.

В v1 исследовательский stock cache отключён для всех научных измерений. Это обеспечивает свежие A/A и убирает конфликт рандомизации порядка с shared-stock singleflight. Старый кэш не удаляется и не изменяется. Будущее переиспользование кэша требует новой политики с полной идентичностью и отдельным учётом логической/физической стоимости.

## Программные интерфейсы

```python
load_protocol(path: Path) -> StudyProtocol
prepare_data_contract(protocol: StudyProtocol, binding: DatasetBinding) -> DataContract
data_contract_from_spec(spec: dict) -> DataContract
load_research_fold(contract: DataContract) -> tuple[QualityDataset, dict]
registry_for_case(protocol: StudyProtocol, binding: DatasetBinding,
                  seed: int) -> QualityRegistry
stock_control_revision(protocol: StudyProtocol, source: Path) -> Revision

BudgetLedger.reserve(identity: ExperimentIdentity, upper: BudgetAmount) -> Ticket
BudgetLedger.complete(ticket: Ticket, actual: BudgetAmount) -> None
BudgetLedger.reconcile(ticket: Ticket, receipt: Receipt) -> None

evaluate_pairs(*, protocol: StudyProtocol, revision: Revision,
               role: str, scheduler: SharedPairScheduler,
               ledger: BudgetLedger, store: EvidenceStore) -> tuple[PairedObservation, ...]
profile_development(*, protocol: StudyProtocol, source: Path,
                    scheduler: SharedPairScheduler, ledger: BudgetLedger,
                    store: EvidenceStore) -> None
export_dev_evidence(store: EvidenceStore, protocol: StudyProtocol,
                    *, revision_id: str | None = None) -> DevEvidence
propose_research(*, inference, source_context: str,
                 evidence: DevEvidence) -> ResearchProposal
build_revision(*, source: Path, workspace: Path, proposal: ResearchProposal,
               revision_id: str, inference, evidence: DevEvidence,
               diagnosis: DevDiagnosis | None = None) -> Revision
analyze_dev(*, inference, proposal: ResearchProposal,
            evidence: DevEvidence) -> DevDiagnosis

assess_batch(protocol: StudyProtocol,
             observations: tuple[PairedObservation, ...]) -> Assessment
assess_effects(policy: AnalysisPolicy, group_deltas: tuple[float, ...],
               *, guards_cleared: bool) -> Assessment
calibrate_null(protocol: StudyProtocol,
               observations: tuple[PairedObservation, ...]) -> CalibrationReceipt
select_revision(protocol: StudyProtocol,
                observations: tuple[PairedObservation, ...]) -> str | None
confirm_revision(protocol: StudyProtocol, frozen: FrozenRevision,
                 calibration: CalibrationReceipt,
                 observations: tuple[PairedObservation, ...]) -> ResearchDecision
run_study(*, protocol: StudyProtocol, source: Path, workspace: Path,
          control_root: Path, planner, fixer, resume: bool = False) -> StudyResult
```

Все dataclasses определены в `protocol.py`; IO-классы `BudgetLedger` и `EvidenceStore` принадлежат своим модулям. Методы не принимают произвольный JSON как доказательство. Конструктор проверенного результата используется хранилищем после проверки физического worker receipt и полной идентичности. Граница доверия — контроллер и его Python-код; протокольная защита не заявляется как защита от произвольного враждебного Python с доступом к тому же процессу.

`Assessment.signal` принимает `gain|harm|equivalent|inconclusive|invalid`; это диагностический расчёт, не подтверждение. `ResearchDecision.status` содержит публичные научные состояния. `confirm_revision` переводит `gain` в `confirmed` только после проверки всех доказательств. `ExperimentIdentity.kind` различает `llm|fedot|tests`; dataset/seed/side обязательны для `fedot`, а для `llm` используются logical stage и физическая попытка.

`registry_for_case` сверяет baseline registry hash и создаёт `dataclasses.replace` с конкретными dataset, seed, research identity и неизменным полным профилем. Именно `registry.seed` попадает в native worker; подпись результата не заменяет передачу seed. `stock_control_revision` создаёт r0: `kind=stock_control`, candidate=None, checkout=immutable source и отдельный стабильный control hash. Calibration допускает только r0; выбор и FINAL — только применённую r1/r2. Revision хранит также checkout_hash=source_fingerprint(checkout); Receipt сравнивает его с фактически исполненной стороной, отдельно от normalized patch hash.

До первой гипотезы `profile_development` исполняет одну свежую stock-сторону для каждого DEV dataset/seed. Эти baseline receipts входят в `DevEvidence.baseline_results` вместе с train-only profile; calibration/selection/FINAL туда не входят. Расход profiling включён в roster.

Модельные response schemas `ResearchProposalResponse` и `DevDiagnosisResponse` — private Pydantic BaseModel в `agents.py`. После проверки они преобразуются в frozen domain types. `DevDiagnosis` содержит support/refute/uncertain, наблюдения, контрсвидетельства и следующую проверку; это подсказка построителю второй ревизии, не право изменить метрики, scope или число ревизий. На каждую завершённую ревизию допускается один такой анализ до selection. DevDiagnosis связывает study/proposal/protocol/revision и digest DEV-evidence. Export с revision_id=None выдаёт baseline profiling; export конкретной ревизии выдаёт её checked DEV и active_revision_id. Диагноз r1 передаётся в build_revision r2 явным аргументом diagnosis; несовпадающее происхождение отвергается.

V1 ограничивает патч одной причинной интервенцией. Контроль без интервенции — r0, точный исходный FEDOT. Для каждой r1/r2 проверить, что обратное применение именно её edits восстанавливает исходный source hash. Соответствующие свежие stock-стороны DEV являются этим заранее заданным контролем; отдельная третья LLM-ревизия не создаётся. Это минимальная проверка удаления интервенции, не разложение сложного многокомпонентного алгоритма. Многокомпонентный патч требует отдельного исследования с явным roster дополнительных ablation-контролей.

## Проверка результата и конкретная политика v1

Основной эффект группы — среднее трёх парных изменений ROC-AUC. Группы имеют одинаковый вес; seeds не увеличивают число независимых задач. Вектор результатов сохраняется полностью.

Политика `group-sign-v1` содержит явные `gain_margin`, `equivalence_margin`, `max_pair_loss` и guards с порогами в исходных единицах своих метрик. Для primary `gain_margin=0.01` соответствует действующему порогу качества. Остальные границы обязательны в утверждённом manifest, без автоматически выбранной tolerance из A/A. Проверить `0 < equivalence_margin <= gain_margin`, `0 <= max_pair_loss`, конечность чисел и `M >= 1`; boolean вместо integer не допускается. Научная primary ROC-AUC находится в диапазоне [0,1]. Значения `0.005` в тестах ниже — fixture политики, а не утверждённый порог реального пилота.

Общий уровень `family_alpha=0.05`; четыре односторонних теста и `M` запланированных закрытых сравнений получают `test_alpha=0.05/(4*M)`. Проверяется точный binomial tail при вероятности успеха 0.5. Не предполагается нормальное распределение метрик.

```python
from math import comb

def tail_pvalue(n, successes):
    return sum(comb(n, k) for k in range(successes, n + 1)) / 2**n

def counts(group_deltas, gain_margin, equivalence_margin, tol=1e-12):
    return {
        "gain": sum(d > gain_margin + tol for d in group_deltas),
        "harm": sum(d < -equivalence_margin - tol for d in group_deltas),
        "equiv_lower": sum(d > -equivalence_margin + tol for d in group_deltas),
        "equiv_upper": sum(d < equivalence_margin - tol for d in group_deltas),
    }
```

Код считает, в скольких независимых группах наблюдается выигрыш, вред или практически нейтральное изменение, и проверяет необычность такого числа относительно вероятности 0.5. Совпадение с границей не исключается из знаменателя и не считается успехом теста. Классический sign test NIST исключает ties; v1 намеренно использует консервативный binomial success test со всеми группами в знаменателе. Четыре проверки, margins и guard policy — контракт этого проекта, а не готовая процедура NIST.

Порядок результата: неполная/неверная матрица → `not_evaluated`; значимый harm → `regressed`; значимый gain и все guards cleared → кандидат на `confirmed`; оба equivalence-теста значимы и guards cleared → `no_effect`; иначе `inconclusive`. Любая потеря отдельной пары сверх явного `max_pair_loss` блокирует `confirmed/no_effect`. Это наблюдательный guard, а не доказательство отсутствия потерь на каждой задаче.

`confirmed` дополнительно требует CalibrationReceipt того же protocol/profile/policy, замороженную ревизию, правильный закрытый exposure token и полный proof record. Для `M=1` семь групп — минимальный размер, при котором вообще достижим значимый tail; меньшая проверка может дать только диагностический/inconclusive результат. Рекомендуемый планировочный размер — 10 групп: 9 успехов дают `11/1024`, 8 — `56/1024`. Это утверждение о преобладании практического выигрыша в определённых независимых группах; оно не является гарантией среднего выигрыша на любых будущих задачах.

Prospective A/A — отдельный заранее фиксированный пакет разработочных classification-групп с тремя seeds, тем же профилем и свежими физическими сторонами. Оба направления должны дать `no_effect` и cleared guards. Иначе новый `confirmed` заблокирован. Такой допуск не сертифицирует эмпирическую частоту ошибок ≤5% по одному пакету.

На selection после заморозки двух ревизий выбирается ревизия с cleared guards и наибольшим средним group delta; при полном равенстве — лексикографически меньший revision ID. Неполная матрица исключает выбор. Selection не порождает новую ревизию и не попадает в научную память.

## Память, FINAL и восстановление

DEV-exporter читает только проверенные DEV receipts и train-only profile. Никакие raw controller logs, arbitrary findings, selection/FINAL payloads и их verdict не передаются модели. Повторная маркировка JSON полем `role=dev` не меняет происхождение результата.

Запись научного опыта и её допуск фиксируются для всех завершённых DEV-исходов до FINAL. `inconclusive` не становится правилом о бесполезности механизма. Снимок ранее накопленного опыта фиксирован на исследование; собственный DEV-журнал дополняется до seal без переписывания прошлых записей. Следующие исследования могут читать DEV-журнал только через такой же allowlisted exporter.

Перед первым FINAL под lock резервируется exposure в общем control-root: dataset/group lineage, protocol, выбранная ревизия и policy hash. Повторное использование раскрытого FINAL в новой ревизии или другом workspace отвергается. Resume разрешает завершить только тот же замороженный пакет. После selection ни Planner, ни Fixer не вызываются.

Обязательный аргумент `control_root` передаётся в coordinator явно; его нельзя неявно вывести из workspace. Один coordinator владеет control-root и одним scheduler для calibration, DEV, selection и FINAL. Scheduler process-local; несколько независимых controller/workspace не получают host-global лимит автоматически. В первой реализации второй владелец отказывается от запуска. Реальные серверные запуски выполняются только в согласованном control-root после проверки существующего запуска по его артефактам.

BudgetLedger использует стабильный lockfile, `threading.RLock`, `flock`, проверенные границы путей и atomic replace состояния. До физического worker или provider attempt резервируются сторона/запрос и верхняя граница расхода. Tickets идемпотентны по полной identity. Незавершённый ticket остаётся занятым до доказанного завершения; при потере доказательства расход не освобождается автоматически. Повторное `complete` с другим actual отвергается. Превышение зарезервированного provider cost закрывает бюджет и записывает overrun; система не обещает точную денежную гарантию при неизвестной цене провайдера. Такой запрос заранее не запускается без фиксированной верхней оценки и token cap.

Работники исполняют стороны в детерминированно сбалансированном порядке, назначенном manifest до результатов: `stock,patch` либо `patch,stock`. Каждая A/A сторона исполняется независимо. На одном dataset/seed стороны не исполняются одновременно.

## Первый полный цикл и стоимость

1. Preflight: профиль, модель, данные, scope, бюджет, независимость групп, история раскрытия и активный владелец.
2. Свежий A/A-пакет, затем отдельный stock profiling на DEV и диагностика штатного AutoML.
3. Одно ResearchProposal и до двух ревизий настоящим Fixer; сравнительные тесты до ML.
4. Полный DEV и один структурированный анализ на каждую ревизию; анализ r1 разрешён при построении r2. Журнал всех исходов. Никаких дополнительных скрытых ревизий сверх двух.
5. Заморозка портфеля; отдельный selection; заморозка выбранного патча и DEV-журнала.
6. Один закрытый многосидовый пакет и отчёт человеку; дальнейшие LLM-вызовы запрещены.

10 групп × 3 seeds × 2 стороны — 60 физических сторон на один A/A или FINAL пакет: максимум 75 worker-часов нативного поиска и 90 side-часов по 5400 секунд; последнее соответствует 360 часам выделения CPU при 4 CPU. Для аварийного watchdog резервируется до 10800 worker-секунд на физическую сторону, то есть 180 worker-часов на такой пакет. Реальный и зарезервированный расход показываются отдельно; часы выделения CPU не являются измерением фактической загрузки процессоров. Разработка, selection, guards, технические проверки и ablation добавляются отдельно. Это планировочные границы, не обещание длительности или завершения за ночь. `research plan` печатает полный roster, лимиты и резерв подтверждения до запуска.

Для первого пилота обязательны обычный FEDOT, A/A и контроль удаления единственной интервенции, описанный выше. Сравнение стоимости поиска с простым последовательным агентом и адаптированным configuration-search — следующий фиксированный эксперимент после инженерного acceptance. Преимущество над Claude Code требует отдельного одинакового задания и полного бюджета систем.

## Acceptance и артефакты

Инженерный acceptance состоит из двух проверок: parser → coordinator → настоящий Fixer с scripted transport и контролируемыми результатами внешнего runner; затем настоящий Fixer → исследовательский data/runner adapter → subprocess worker и установленный FEDOT на engineering-профиле. Во второй проверке не подменяются worker, fit и метрика. Проверить изоляцию двух параллельных попыток, multiprocess budget race, crash/resume и отсутствие FINAL в контексте. Engineering-профиль никогда не получает научный `confirmed`; полная неподменённая проводка всего цикла проверяется научным пилотом.

Научный acceptance: реальная LLM, свежие утверждённые данные и полный профиль на Teleport, без scripted transport. Отрицательный или неопределённый эффект — допустимый результат исследования, но не успешное улучшение качества. Ключ, бюджет, готовые данные и срок доступа проверяются перед запуском; текущий документ не разрешает новый серверный запуск с незафиксированными аргументами.

Каждый запуск сохраняет manifest/protocol hash, source/patch identities, модель, seed, рабочие каталоги, команды без секретов, receipts, расходы, DEV-журнал, frozen revision, calibration proof и закрытый отчёт. Старые результаты не перезаписываются.

## Источники решений

- [EvoML](https://arxiv.org/html/2611.04180): контракты фаз и проверка артефактов.
- [AIRA](https://arxiv.org/html/2507.02554v1): качество операций исследования и среды до усложнения поиска.
- [RecRSI](https://arxiv.org/html/2610.39352v1): исполняемый отбор ревизий; проверка short/full ranking отложена до отдельной абляции.
- [GEPA](https://arxiv.org/html/2507.19457v2): анализ trace и сохранение разных перспективных стратегий.
- [Evolver](https://arxiv.org/html/2611.07595), [ACE](https://arxiv.org/html/2510.04618v3): условия применения, происхождение и адресное обновление опыта.
- [NIST sign test](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm): первичный источник точного знакового теста; применимость зависит от независимости выбранных групп.

Ни один источник не доказывает преимущество этого ещё не реализованного цикла на FEDOT.
