# Autonomous Evolve Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Агент самостоятельно предлагает алгоритмические улучшения FEDOT, реализует их и проверяет качество; статьи — необязательный источник.

**Architecture:** Discovery производит предложение, research владеет экспериментом и решением. Worker только измеряет; supervisor управляет одним процессом. Переиспользуются общий LLM-клиент, patcher, scheduler и проверка происхождения результатов.

**Tech Stack:** Python, существующие dataclasses/Pydantic, pytest, текущий FEDOT worker. Новых зависимостей нет.

**Spec:** [agent-design.md](agent-design.md). База `2c6d919`, рабочая ветка `dev`.

## Global Constraints

- Статьи опциональны; отсутствие сети не блокирует гипотезу из кода/DEV.
- До шести проверенных исходных областей и шести правок; изменение вне областей запрещено.
- Один замороженный протокол; модель не получает selection/FINAL и не вызывается после закрытия DEV.
- 4 CPU на сторону, до 7 пар; 4500 секунд поиска после слота, 5400 секунд стороны, watchdog 10800 секунд.
- Сохранять артефакты предыдущих запусков, исходный FEDOT и датасеты. Не переносить и не удалять их.
- Не создавать новый framework, evaluator, provider client или конкурирующий ledger.
- Реализация локально. Сервер — отдельная проверка после завершения восстановления.

## Review Focus

1. Литература недоступна: самостоятельный proposal всё равно возможен (задача 2).
2. Кириллица, декораторы и сдвиг строк: правки ограничиваются исходными UTF-8 spans (задача 1).
3. Отказ после оплаты модели: сохранённый ответ повторно используется; неизвестный не повторяется молча (задача 3).
4. Одна сторона пары завершена: resume не запускает её снова (задача 4).
5. Изменённый FINAL не влияет на модельные сообщения; terminal resume не исполняет работу (задачи 2, 5).

## 1. Целостное многочастное предложение

**Files:** `research/protocol.py`, `research/agents.py`, `research/evidence.py`; существующие `tests/unit/agents/research/test_agents.py`, `test_protocol.py`, `test_evidence.py`.

**Interfaces:** расширить `FrozenSourceSite` полями `start_byte`, `end_byte`; заменить `ResearchProposal.opened_site` на `source_context: tuple[FrozenSourceSite, ...]`. Контекст только для чтения не является областью разрешённой правки.

```python
collect_source_context(source, selections) -> tuple[FrozenSourceSite, ...]
validate_source_context(source, source_context) -> None
# selections: последовательность dict(file_path, line, scope="function"|"class"|"json")
# границы вычисляет исходный reader, никогда не модель
```

- [ ] Заменить single-site happy path параметризованным single-site/fit-predict сценарием. Вторая функция сдвигается после изменения первой. Проверить кириллицу и декоратор.
- [ ] Запустить `pytest tests/unit/agents/research/test_agents.py tests/unit/agents/research/test_protocol.py -q`: новые требования должны падать до реализации.
- [ ] Вычислить минимальный AST-span функции с декораторами. Class scope только явно; JSON — весь существующий файл. Отклонять overlap, дубли, symlink, изменённый source, неизвестные поля.
- [ ] В `build_revision` переиспользовать companion sites и patcher. Сверять все изменённые пути и исходные интервалы; обратить все hunks в обратном порядке и проверить полный fingerprint. Не требовать правки каждого открытого места ради формального счётчика.
- [ ] Перевести serialization и ID на полный упорядоченный контекст. Старые journal не переписывать; legacy proposal импортировать в новый workspace с новым ID после сверки исходника, без переноса keep.
- [ ] Повторить три затронутых набора тестов; commit после независимого ревью.

## 2. Самостоятельный поиск без обязательных статей

**Files:** `discovery/discover.py`, `discovery/selection.py`, `research/agents.py`, `research/development_run.py`, `research/cli.py`; существующие `test_agents.py`, `test_development_run.py`, `test_research_cli_cycle.py`.

**Interfaces:** `discover_leads` и его `_llm_pick` получают optional `source_observations`; только проекцию `project_dev_evidence`.

```python
def discover_research_lead(source, *, inference, evidence, max_actions):
    # возвращает существующий MatchSite либо None
    return next(iter(discover_leads(
        source, inference=inference, limit=40, max_picks=1,
        max_actions=max_actions, max_runs_per_file=0,
        source_observations=project_dev_evidence(evidence),
    )), None)
```

- [ ] Scripted transport выбирает fit/predict и предлагает изменение без citations и сетевых запросов; контекст содержит обе области. Проверить `no_proposal`, а не случайный выбор строки.
- [ ] Повторить сценарий с двумя противоположными FINAL-артефактами: сообщения Scout должны совпасть.
- [ ] Включить навигацию внутри ProviderBudgetBridge после проверенного DEV baseline. Запретить незапланированные snippet runs в навигации. Не читать старые findings/FINAL; `prior_hypotheses` не использовать как контейнер измерений.
- [ ] `--file` и `--line` сделать optional pair; ручной и автономный входы заканчиваются одинаковым frozen контекстом. `propose_research` уточняет найденный механизм, не подменяет его новой несвязанной идеей.
- [ ] Запустить три набора тестов и CLI smoke без `--file/--line`; commit после ревью. Это первая рабочая версия самостоятельного агента, ещё не доказательство ML-пользы.

## 3. Сохранение модельных вызовов

**Files:** `research/budget.py`, `research/evidence.py`, `research/development_run.py`, существующие `storage/llm_audit.py` при необходимости подключения; `test_provider_budget.py`, `test_evidence.py`.

**Interfaces:** публичные операции EvidenceStore `plan_model_call(call_id, request_digest, identity)`, `record_model_response(call_id, payload)`, `load_model_response(call_id, request_digest)`. Содержимое payload: raw response, provider request ID при наличии, usage, сведения о стоимости. Ответы не включают секреты клиента.

- [ ] Тест вызывает fake provider один раз, прерывается после записи ответа, продолжает и проверяет `provider_calls == 1` и неизменное списание.
- [ ] Второй сценарий прерывает начатый запрос без ответа: resume возвращает blocked/unknown, резерв остаётся учтённым.
- [ ] Call ID выделять до запроса и сохранять; не использовать сбрасывающийся `count(1)`. Request digest включает сообщения, модель, параметры, схему, evidence и source context. Proposal ID остаётся хэшем готового предложения; предварительный call ID не подменяет его.
- [ ] Сохранять ответ до перехода фазы. Не восстанавливать ответы из диагностических логов по догадке. UNKNOWN не повторять автоматически без поддерживаемой провайдером идемпотентности.
- [ ] Запустить `pytest tests/unit/agents/research/test_provider_budget.py tests/unit/agents/research/test_evidence.py -q`; commit после ревью.

## 4. Возобновление проверок и DEV

**Files:** `research/evidence.py`, `runner.py`, `development_run.py`, `confirmation_run.py`, `cli.py`; `test_runner.py`, `test_development_run.py`, `test_research_cli_cycle.py`.

**Interfaces:** EvidenceStore предоставляет `recovery_snapshot()`, `checked_side(identity)`, `matrix_ready(role, revision_id)`; контроллер не читает `store._db`. `prepare_study(..., resume=False)` различает новый и продолжаемый запуск.

- [ ] Параметризовать прерывания reserve/plan/start/completion/receipt/reconcile. Завершённая сторона не повторяется; неподтверждённый result-файл не считается завершением.
- [ ] `_run_side` сначала получает подтверждённый receipt; при наличии возвращает его после сверки identity и accounting. Неоднозначно начатые стороны требуют сверки, не нового start.
- [ ] Сохранять фазу и входы до действия. Восстанавливать proposal/revision/diagnosis из durable данных задачи 3; существующий checkout сверять, а не принимать по наличию папки.
- [ ] Добавить `research resume` только по сохранённым входам. После sealing не создавать LLM-клиенты. Повтор terminal resume возвращает сохранённое решение; status ничего не записывает.
- [ ] Запустить три набора тестов плюс budget/provider tests; commit после ревью.

## 5. Ограниченный поиск гипотез и ревизий

**Files:** `research/protocol.py`, `agents.py`, `development_run.py`, `analysis.py`, `evidence.py`, `confirmation_run.py`; существующие protocol/analysis/agents/CLI tests.

**Interfaces:** новая версия протокола фиксирует `max_hypotheses`, `max_revisions_per_hypothesis`, `max_discovery_actions`, общий бюджет и план selection. В журнале каждый вариант имеет proposal/revision/parent IDs и причину продолжения. Нельзя оборачивать фиксированный r1/r2 протокол внешним неучтённым циклом.

- [ ] Сначала проверить current one-proposal/two-revision сценарий как частный случай, затем две разные гипотезы; бюджет и число selection-сравнений должны совпасть с preregistered plan.
- [ ] Сохранить условия допустимого эффекта и регрессий; пересчитать `StudyProtocol.plan()` по новым лимитам. Порог нельзя ослаблять после просмотра результатов.
- [ ] Внутри DEV разрешить смену/доработку механизма по отрицательным наблюдениям. Не накапливать патчи поверх меняющегося baseline незаметно; каждый вариант имеет полный источник и diff.
- [ ] До закрытия поиска проверить полноту механизма и предусмотреть DEV-абляцию в плане расходов. Быстрый probe не заменяет оценку качества.
- [ ] После sealing отобрать один вариант на отдельной selection-матрице и выполнить FINAL один раз. Тестом запретить новые модельные вызовы и варианты после sealing.
- [ ] Запустить research suite, затем ревью и commit.

## 6. Переключение и удаление старых движков

**Files:** `evolve/__main__.py`, `controller/__main__.py`, `supervisor.py`, `campaign.py`, `quality_executor.py`, `quality_queue.py`, `metric_study.py`, `confirmation.py`, `finalization.py`, `session.py`, `transfer.py`; затронутые CLI/controller tests и README.

- [ ] Составить таблицу гарантий старых путей: требование → новый владелец → существующий тест. Сначала проверить полный новый CLI run/resume/status.
- [ ] Supervisor запускает только новый цикл; очередь индексирует исследования и протоколы, не вычисляет собственный keep/drop. Не создавать второй scheduler или параллельный контроллер.
- [ ] Перевести публичные вызовы, удалить заменённые orchestration/acceptance ветви и только их exclusive тесты. Общие worker/probe/patch примитивы сохранить. Удалённые CLI-режимы перечислить в README.
- [ ] Старые workspace доступны read-only. Импорт proposal проверяет происхождение; старые keep и несовместимые измерения не импортируются как подтверждение.
- [ ] Общую обвязку тестов объединить, stress-повторы отделить от обычного запуска. Тесты разных повреждений/подмен не считать дублями по одинаковому ожидаемому отказу.
- [ ] Запустить `pytest tests/unit/agents tests/unit/llm tests/unit/test_library_deployment.py -q` с явным `FEDOTLLM_REPO_PATH`; ревью всей ветки и commit.

## 7. Проверка полезности на CPU

**Files:** существующие `benchmark/runner.py`, `benchmark/README` при наличии или Evolve README; результаты вне source, отдельный workspace.

- [ ] Зафиксировать old/new commits, источник FEDOT, provider/model/preset, DEV/selection/FINAL splits, seeds, число запусков и общий бюджет до эксперимента.
- [ ] Проверить smoke, остановку и resume на синтетическом worker. Не считать это ростом качества.
- [ ] Выполнить несколько пар самостоятельных запусков old/new с одинаковой возможностью выбирать место. Ручной single-site эксперимент учитывать отдельно.
- [ ] Отчёт содержит подтверждённые улучшения, регрессии, неудачные идеи, ошибки инфраструктуры, реальные обращения к модели и CPU-время. FINAL не возвращается в поиск.
- [ ] Серверный запуск выполняется только после проверки среды и текущих ограничений AGENTS.md. Не останавливать старые проверки, не переносить FEDOT checkout/датасеты и не менять ресурсный профиль молча.

## Порядок исполнения

Метод пользователя — субагенты по связанным зонам. Контракты задачи 1 фиксируются до
задачи 2; задачи 3–4 идут последовательно из-за общего persistence. После каждой задачи
отдельное ревью и узкие проверки. Старый путь удаляется в задаче 6, после работающей замены.
План — инструкция к реализации, не отчёт о выполненной работе. Все пункты пока открыты.
