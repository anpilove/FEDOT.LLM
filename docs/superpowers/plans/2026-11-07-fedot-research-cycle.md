# FEDOT Research Cycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Построить один полный исследовательский цикл: причинное предложенное улучшение FEDOT, две ревизии, полноценный DEV, отдельный выбор и независимое подтверждение качества.

**Architecture:** Новый пакет `research/` управляет протоколом и доказательствами поверх существующих Fixer, worker и scheduler. Старые контроллеры и их KEEP/DROP остаются самостоятельными. Первая версия использует полный профиль и свежие измерения без stock cache; научный журнал получает только DEV.

**Tech Stack:** Python 3.10/3.11, dataclasses, pathlib, hashlib, fcntl, threading, concurrent.futures, math, numpy, pandas, sklearn, pytest; только уже установленные зависимости.

**Spec:** [2026-11-07-fedot-research-cycle-design.md](../specs/2026-11-07-fedot-research-cycle-design.md).

## Global Constraints

- Python `>=3.10,<3.12`; без новых runtime-зависимостей.
- Модель `z-ai/glm-5.3-flash`, без fallback. Planner и анализатор используют проверенный Scout-клиент, построитель ревизии — проверенный Fixer-клиент.
- 4 CPU на сторону, до 7 пар в одном общем scheduler.
- Нативный бюджет поиска FEDOT — 4500 секунд после получения слота; срок стороны — 5400 секунд; внешний watchdog — 10800 секунд.
- `Fedot(best_quality)`, обычный набор операций и включённый tuning. Записанные `search_ran=true` и `was_tuned=true` обязательны для научного результата; включённый флаг сам по себе их не заменяет.
- Ожидание compute-слота не расходует бюджет обучения. Время очереди публикуется отдельно.
- Отсутствующая, невалидная, неподтверждённая метрика или исчерпание бюджета дают `not_evaluated`; неопределённый эффект даёт `inconclusive`.
- Агент не читает результаты, KEEP/DROP или причины FINAL; допуск памяти также не зависит от них.
- Пользовательские изменения в рабочей ветке сохраняются. Не перестраивать существующий большой контроллер ради нового режима.

Численный профиль и три seeds выше обязательны для `mode=research`. Native engineering acceptance использует неизменённый `smoke_registry()` (150/180/600 секунд, 4 CPU, seed 42, tuning=False), точные smoke descriptors и `load_smoke_fold`; это отдельный профиль без scientific confirmed и без нового сетевого датасета.

## Review Focus

1. Подмена descriptor, asset, split или роли: отказ до обучения и до создания модельного контекста; тесты задач 1, 2, 4.
2. Один источник под разными IDs, скрытые строки и заявленный моделью узкий scope: группы не становятся независимыми, защитный набор не сокращается; тесты задач 1, 2, 7.
3. Два процесса, последний свободный ticket, crash или повторное завершение: нельзя перерасходовать бюджет или освободить неизвестный расход; тесты задачи 3.
4. Поздний/чужой worker result и resume после selection: нельзя заменить ревизию, вызвать LLM или открыть второй FINAL; тесты задач 4, 7.
5. NaN, пропущенный seed, ровная граница, шумный A/A и старый KEEP: никакого нового confirmed без полного собственного доказательства; тесты задач 5, 8.

---

## Файлы и интерфейсы

Создать `fedotllm/agents/evolve/research/{__init__,protocol,data,budget,evidence,analysis,runner,agents,coordinator,cli}.py`. `__init__.py` не делает IO и не создаёт клиентов. Назначения модулей перечислены в спецификации; не переносить туда старый `campaign.py`.

Из существующих файлов менять только:

- `evaluation/fedot_quality.py::run_quality_side`: необязательный аргумент `research_data_contract=None`, его проверка и передача в spec; legacy default не меняется.
- `evaluation/_fedot_quality_worker.py::load_worker_fold`: явная проверенная ветка исследовательского loader до глобального `get_dataset`.
- `__main__.py`: регистрация parser/handler нового режима; команды старого режима не меняются.
- `README.md`: команды, различие инженерной готовности и научного результата, стоимость полного пакета.

Тесты: `tests/unit/agents/research/` и один opt-in native acceptance. Общий helper `conftest.py` содержит только test utilities. Реальный запуск не использует test factories.

Публичные сигнатуры берутся из спецификации без переименования. Дополнительные методы `EvidenceStore`: `record_side(identity, result_path) -> Receipt`, `load_pairs(role, revision_id) -> tuple[PairedObservation, ...]`, `checked_receipts(role, protocol_hash, revision_id=None) -> tuple[Receipt, ...]`, `checked_proposal_id() -> str | None`, `checked_train_profile() -> dict`, `checked_dev_baseline_results() -> tuple`, `dev_memory_digest() -> str`, `seal_dev_memory() -> str`, `freeze(revision_id, selection_digest) -> FrozenRevision`, `reserve_final(frozen) -> str`, `load_frozen() -> FrozenRevision | None`. Методы проверяют ownership и protocol hash; `record_side` не принимает готовый verdict модели.

## Порядок и зависимости

Задача 1 определяет типы. Задачи 2 и 3 независимы после неё. Задача 4 использует 1–3. Задача 5 использует 1 и 4; задача 6 — 1 и 4. Задача 7 соединяет 2–6. Задачи 8–9 проверяют конечный маршрут. Перед зависимой задачей ревьюер сверяет её интерфейсы с уже реализованными.

### Task 1: Неизменяемый протокол и идентичности

**Files:** создать `research/__init__.py`, `research/protocol.py`; создать `tests/unit/agents/research/{__init__,conftest,test_protocol}.py`.

**Interfaces:** производит все frozen dataclasses спецификации и `load_protocol(path)`. `StudyProtocol`: schema_version/mode/study_id/source_hash/environment_hash/baseline_registry_hash/model/profile/seeds/datasets/policy/limits/M и вычисляемое свойство hash. `AnalysisPolicy`: version, gain_margin, equivalence_margin, max_pair_loss, family_alpha, M, tol. `BudgetAmount`: requests, sides, usd_micros, worker_seconds — целые неотрицательные числа с default=0. `BudgetLimits` содержит общие и reserved-final значения. `ExperimentIdentity` содержит kind, study/proposal/revision/protocol, role, dataset/group/split, seed, source/patch/environment/profile/fidelity, side/stage/attempt. `DevEvidence`: study_id, proposal_id (None до первой гипотезы), protocol_hash, train_profile, baseline_results, active_revision_id, observations, memory_digest; без поля arbitrary/raw. `ResearchProposal` содержит study_id/protocol_hash/source_hash для построителя ревизии. `DevDiagnosis`: study_id/proposal_id/protocol_hash/revision_id/evidence_digest, outcome support/refute/uncertain, observations, counterevidence и next_check; без доступа к закрытым bindings.

- [x] **Step 1: Написать поведенческие тесты протокола.** В `conftest.py` определить `protocol_payload(tmp_path)`: fixture возвращает полный JSON v1 с seeds `[11,23,42]`, фиксированным профилем спецификации, `M=1`, policy `{version:group-sign-v1,gain_margin:0.01,equivalence_margin:0.005,max_pair_loss:0.005,family_alpha:0.05,tol:1e-12}`, лимитами requests=100/sides=200/usd_micros=10000000/worker_seconds=2160000, резервом FINAL sides=60/worker_seconds=648000. Создать по 10 calibration/final и по 2 dev/selection bindings с разными group/data IDs, абсолютными manifest paths и действительными SHA256 содержимого test manifest. Descriptor — полный `QualityDataset` с classification/roc_auc/fold0/repeat0. Все fake IDs отмечены `mode=engineering`; они никогда не идут в научный запуск. Fixture `protocol_file` записывает этот payload в tmp_path/protocol.json; `policy` возвращает `AnalysisPolicy(**protocol_payload["policy"], M=1)`; `identity_factory` строит полный ExperimentIdentity из проверенного протокола и конкретного binding, side и attempt, не оставляя поля identity пустыми для FEDOT.

```python
def test_same_source_cannot_hide_behind_another_role(protocol_payload, tmp_path):
    payload = protocol_payload
    payload["datasets"][-1]["group_id"] = payload["datasets"][0]["group_id"]
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="group.*roles"):
        load_protocol(path)
```

Дополнить literal cases: повтор OpenML data ID под другим именем, `True` вместо integer, NaN/Infinity, пустой/повтор seed, M=0, нестандартный профиль research, изменённый hash, отрицательный резерв и резерв больше общего лимита. Порядок ключей JSON не меняет hash; значение поля меняет. Инженерный протокол не может подтверждать качество.

- [x] **Step 2: Проверить RED.** Run: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_protocol.py --tb=short`. Ожидается отсутствие нового модуля до реализации, затем конкретные нарушения контракта.
- [x] **Step 3: Реализовать строгие frozen types и canonical hash.** Использовать `dataclasses`, явные validators, `json.dumps(...,sort_keys=True,separators=(",",":"),allow_nan=False)`. `mode=research` требует весь фиксированный профиль; неизвестные поля отвергаются. Фактический scope принадлежит протоколу, а proposal хранит только рекомендацию.

```python
def canonical_digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
```

- [x] **Step 4: Проверить GREEN** той же командой; протестировать round-trip и отказ при изменении immutable manifest после создания study.
- [x] **Step 5: Commit только файлы задачи** с сообщением `feat(evolve): define immutable research protocol`; перед commit проверить staged diff, не добавлять соседние пользовательские изменения.

### Task 2: Контракт данных и настоящий worker

**Files:** создать `research/data.py`, `research/runner.py`; изменить два ограниченных seam `run_quality_side`/`load_worker_fold`; создать `test_data.py`, `test_runner.py` в новом test package.

**Interfaces:** consumes StudyProtocol/DatasetBinding/ExperimentIdentity; produces `prepare_data_contract`, `data_contract_from_spec`, `load_research_fold`, `registry_for_case`, `stock_control_revision`, `profile_development`, `evaluate_pairs` из спецификации. `DataContract` включает полный descriptor, роль, asset/split hashes, row IDs, train/evaluation content hashes, protocol path/hash и binding ID. `data_contract_from_spec` проверяет manifest по этому пути и соответствие ожидаемой evaluation identity; hash произвольного словаря недостаточен. `Revision` содержит kind, revision_id, proposal_id, source_hash, patch_hash, checkout, candidate. Для r0 kind=stock_control/candidate=None; для r1/r2 kind=patch и кандидат обязателен. Revision.checkout_hash — полный fingerprint исполняемого checkout; он не заменяется normalized patch hash. `PairedObservation` содержит identity группы/dataset/seed, stock/patch Receipt и исходную метрику.

- [x] **Step 1: Написать тесты фактических разбиений и порядка сторон.** Мокать только границу получения подготовленного official fold; splitter, hashing и worker branch исполнять реально.

```python
def test_dev_uses_only_official_training_rows(prepared_fold, protocol_binding):
    contract = prepare_data_contract(*protocol_binding)
    dataset, fold = load_research_fold(contract)
    assert set(fold["train_row_ids"]).isdisjoint(fold["evaluation_row_ids"])
    assert set(fold["train_row_ids"] + fold["evaluation_row_ids"]) == set(range(100))
    assert not set(range(100, 120)) & set(fold["evaluation_row_ids"])
```

Определить `prepared_fold` в test utilities: DataFrame с row IDs 0–99 в official train, 100–119 в official test, двумя сбалансированными классами и двумя числовыми признаками; assets/manifest хэшируются реально в tmp_path. Fixture `protocol_binding` возвращает tuple `(load_protocol(protocol_file), dev_binding)` после привязки этих assets. Проверить, что изменение targets строк 100–119 не меняет DEV split/train-profile. Проверить подмену descriptor/hash, пересечение индексов, недостаток классов для stratified split/CV. Для runner передавать scripted **side runner** через отдельный тестовый monkeypatch внешней функции; записывать исполненные side IDs и получить обе реальные ветви порядка, уникальные artifact paths и отсутствие cache reuse. A/A r0 вызывает две физические стороны одного source hash и не создаёт кандидата. Проверить actual worker specs: seeds ровно 11/23/42, n_jobs=4, budgets=4500/5400/10800; seed только в имени результата тест не удовлетворяет. DEV profiling создаёт одну stock-сторону на dataset/seed до любого Planner и не экспортирует calibration.

- [x] **Step 2: Проверить RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_data.py tests/unit/agents/research/test_runner.py --tb=short`.
- [x] **Step 3: Реализовать loader и узкий hook.** DEV/calibration/selection splitter выбирается по problem: classification — StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=20261107), regression — ShuffleSplit с теми же параметрами, TS — chronological tail длины forecast_horizon из official training series. FINAL использует official train/test или исходный временной holdout. Проверить CV/history minima из spec; неполные данные не превращать в значимый результат. Тестировать continuous regression target и TS sentinel future IDs, чтобы random shuffle не мог пройти. Asset manifest проверяется до загрузки, content hashes — после. Train-profile строится только из переданного train. Существующий loader сохраняется без исследовательского поля.

```python
# Добавление в load_worker_fold, до get_dataset из глобального реестра:
if "research_data_contract" in spec:
    from fedotllm.agents.evolve.research.data import data_contract_from_spec, load_research_fold
    return load_research_fold(data_contract_from_spec(spec))
```

`run_quality_side` проверяет контракт до создания spec, копирует проверенный сериализованный контракт в spec и отвергает `use_stock_cache=True` для research v1. `registry_for_case` проверяет baseline_registry_hash и создаёт dataclasses.replace исходного QualityRegistry с конкретным seed, одним binding.dataset, research identity и полным профилем протокола. Registry передаётся в каждую настоящую сторону; глобальный default не используется. В runner каждый `run_one` получает слот `SharedPairScheduler` и исполняет стороны последовательно в предписанном порядке:

```python
registry = registry_for_case(protocol, binding, ml_seed)
result = run_quality_side(binding.dataset, checkout=side_checkout, side=side,
    registry=registry, n_jobs=4, use_stock_cache=False,
    research_data_contract=contract, evaluation_identity=identity_payload,
    artifact_root=attempt_root)
```

`stock_control_revision` сначала сверяет source_fingerprint с protocol.source_hash; r0 использует immutable source и стабильный SHA256("stock-control:" + source_hash). Только calibration принимает r0 как сравниваемую ревизию. `profile_development` использует r0 для одиночных stock receipts без ложной парной метрики. В engineering режиме registry_for_case использует только проверенный smoke_registry и точные smoke descriptors; load_research_fold вызывает load_smoke_fold, сверяя реальные content hashes. Research mode отвергает smoke source/profile. Порядок назначается заранее из hash(protocol,dataset,seed), а не из результата. У каждой стороны отдельный invocation nonce; время стороны начинается после слота. Не переписывать старый async pair executor.

- [x] **Step 4: Проверить GREEN и старую загрузку**: новые тесты плюс `.venv/bin/python -m pytest -q tests/unit/agents/test_evolve_quality_cache_policy.py tests/unit/agents/test_evolve_fedot_quality.py --tb=short`. Assertions должны проверять реальные параметры fit/scoring, а не наличие строк в исходниках.
- [x] **Step 5: Commit** `feat(evolve): bind research data to native quality workers` с добавлением только согласованных hunks в ранее изменённых файлах.

### Task 3: Durable budget и один владелец

**Files:** создать `research/budget.py`; создать `test_budget.py`.

**Interfaces:** `BudgetLedger(root, protocol)`; `reserve(identity, upper)->Ticket`, `complete(ticket,actual)->None`, `reconcile(ticket,receipt)->None`, `snapshot()->dict`; `controller_lock(control_root)` context manager. Ticket содержит identity hash, reserved amount, generation и состояние. Unknown cost остаётся отдельным неразрешённым расходом; его нельзя превращать в ноль.

- [x] **Step 1: Написать race/crash тесты.** Создать два spawned процесса и Barrier; общий лимит sides=1. Оба вызывают reserve с разными identities; ровно один получает ticket. Повтор идентичного reserve возвращает тот же ticket, но не право второго физического запуска. Повтор complete с тем же actual ничего не списывает; с другим actual отвергается. Crash после reserve оставляет остаток занятым. Второй controller на том же control-root получает явный отказ.

```python
def test_duplicate_completion_is_not_double_charged(ledger, identity):
    ticket = ledger.reserve(identity, BudgetAmount(sides=1, worker_seconds=10800))
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    ledger.complete(ticket, BudgetAmount(sides=1, worker_seconds=12))
    assert ledger.snapshot()["spent"]["sides"] == 1
```

Fixtures `ledger/identity` создаются через реальные BudgetLedger(tmp_path / "ledger", load_protocol(protocol_file)) и `identity_factory` из Task 1. Добавить неисправный JSON, symlink lock/state, конфликт protocol, один control-root с двумя разными workspace, отказ atomic write и reservation FINAL, недоступный DEV.

- [x] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_budget.py --tb=short`.
- [x] **Step 3: Реализовать read/check/write под одним RLock+flock.** Lockfile имеет стабильный inode; state публикуется atomic replace. Проверить regular paths, fsync и schema до изменения. Остаток = общий лимит минус известный расход и незавершённые reservations; DEV не использует final reserve. Счётчик физических запусков монотонный. Сбой не запускает автоматическое освобождение или повтор неизвестной работы.

```python
with self._thread_lock:
    with self._lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            state = self._read_checked_state()
            ticket = self._reserve_checked(state, identity, upper)
            write_json_atomic(self._state_path, state)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
```

Определить `_read_checked_state` как строгую проверку schema/hash/ticket totals; `_reserve_checked` выполняет все проверки лимита до изменения state. Физический старт требует отдельного атомарного перевода ticket reserved→started, поэтому duplicate reserve не запускает второго worker. Числа USD хранятся в integer micro-USD. `MeasurementBudget` и `EvolveRunBudget` не менять на глобальные shared objects.

- [x] **Step 4: GREEN** и повтор multiprocess race 20 раз в одном pytest-тесте с разными отдельными каталогами; не полагаться на порядок завершения.
- [x] **Step 5: Commit** `feat(evolve): reserve research budgets durably`.

### Task 4: Проверенные свидетельства, DEV-export и FINAL exposure

**Files:** создать `research/evidence.py`; создать `test_evidence.py`.

**Interfaces:** `EvidenceStore(workspace: Path, protocol: StudyProtocol, *, control_root: Path)` и методы из раздела интерфейсов; `export_dev_evidence(store,protocol,*,revision_id=None)->DevEvidence`. Receipt связывает identity, физические spec/result/log paths и hashes, status/score, metric_valid, search_ran/was_tuned и расход. Модельный вход не принимает Receipt/raw JSON напрямую.

- [x] **Step 1: Написать тесты подмены и независимости памяти.** Test utility `write_worker_result` пишет настоящий JSON result/spec в ожидаемые attempt paths с полной identity; это контроллерский fixture, а не утверждение интеллекта агента. Копия чужого результата, другой seed/роль/source, поздняя попытка или изменённые bytes после receipt отвергаются.

```python
def test_final_payload_cannot_be_relabelled_as_dev(store_with_final):
    store, protocol, dev_identity, final_result_path = store_with_final
    with pytest.raises(ValueError, match="origin"):
        store.record_side(dev_identity, final_result_path)
    assert export_dev_evidence(store, protocol).observations == ()
```

Определить fixture с отдельными dev_identity/final_identity, записать FINAL worker result и вызвать record_side с DEV identity. Не искать слово FINAL в сериализации как единственную проверку: сравнить полный экспорт и captured Planner/Fixer contexts при двух разных FINAL payload. Проверить, что журнал DEV имеет одинаковые записи и admission digest при противоположных закрытых исходах и уже sealed до первого FINAL. Второй workspace не резервирует те же exposed группы для другой ревизии; resume той же frozen identity разрешён.

- [x] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_evidence.py --tb=short`.
- [x] **Step 3: Реализовать immutable store и allowlisted projection.** Сверять физические manifests, hash и expected identity, а не доверять `role` из payload. Научный журнал хранит все DEV исходы, включая inconclusive, до FINAL. `reserve_final` атомарно проверяет sealed memory/frozen patch и общий exposure registry под control-root lock. Серверные журналы не перезаписываются. Агрегаты/вердикты FINAL доступны только human report.

```python
def export_dev_evidence(store, protocol, *, revision_id=None):
    receipts = store.checked_receipts(role="dev", protocol_hash=protocol.hash,
                                     revision_id=revision_id)
    return DevEvidence(
        study_id=protocol.study_id, proposal_id=store.checked_proposal_id(),
        protocol_hash=protocol.hash,
        train_profile=store.checked_train_profile(),
        active_revision_id=revision_id,
        baseline_results=store.checked_dev_baseline_results(),
        observations=tuple(project_dev_fields(row) for row in receipts),
        memory_digest=store.dev_memory_digest(),
    )
```

`project_dev_fields` явно выбирает dataset/group/seed, metric/delta, технические факты поиска и расходы; не возвращает paths к закрытым данным, arbitrary logs или free-form human FINAL comments. `checked_dev_baseline_results` возвращает только receipts DEV profiling; calibration не превращается в DEV. revision_id=None не выбирает последнюю ревизию по mtime: initial export содержит baseline и пустой observations; явный revision_id выбирает ровно её DEV receipts.

- [x] **Step 4: GREEN**, включая `tests/unit/agents/test_evolve_final_firewall.py` и существующие procedure tests; новый exporter не расширяет старую память.
- [x] **Step 5: Commit** `feat(evolve): separate research evidence from hidden confirmation`.

### Task 5: Анализ, A/A и собственное подтверждение

**Files:** создать `research/analysis.py`; создать `test_analysis.py`.

**Interfaces:** `assess_effects`, `assess_batch`, `calibrate_null`, `select_revision`, `confirm_revision` по spec. `Assessment.signal=gain|harm|equivalent|inconclusive|invalid`; `CalibrationReceipt` включает protocol/policy/profile/data/source hashes и оба null-направления; `ResearchDecision.status` не равен legacy Decision.keep.

- [ ] **Step 1: Написать literal tests чистого статистического ядра.** Fixture policy: gain=.01, equivalence=.005, max_pair_loss=.005, alpha=.05, M=1. Все примеры имеют 10 независимых групп и cleared guards.

```python
@pytest.mark.parametrize("deltas,signal", [
    ((.02,) * 9 + (0.,), "gain"),
    ((.02,) * 8 + (0.,) * 2, "inconclusive"),
    ((0.,) * 10, "equivalent"),
    ((.004,) * 10, "equivalent"),
    ((.005,) * 10, "inconclusive"),
    ((.009,) * 10, "inconclusive"),
    ((-.01,) * 9 + (0.,), "harm"),
])
def test_fixed_sample_assessment(policy, deltas, signal):
    assert assess_effects(policy, deltas, guards_cleared=True).signal == signal
```

Дополнить: `tail_pvalue(10,9)==11/1024`, `(10,8)==56/1024`; M меняет alpha; ties остаются в n; NaN/Inf/пустой vector invalid; guards блокируют gain/equivalence. На реальных PairedObservation проверить точную матрицу seeds 11/23/42, запрет дублей/пропусков, среднее внутри группы и неизменное число групп. Все 3 seed одной задачи не становятся 3 задачами. Старый Arctic A/A с другой метрикой/протоколом не создаёт CalibrationReceipt v1.

- [ ] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_analysis.py --tb=short`.
- [ ] **Step 3: Реализовать точный tail и порядок решений из spec.** Использовать math.comb, не приближённый normal test. Параметры policy обязательны; не выводить их из метрик. `assess_batch` сначала проверяет матрицу и происхождение; raw units ROC-AUC не смешивать с guard RMSE/MAE. `calibrate_null` требует equivalent в обоих направлениях и cleared guards. `confirm_revision` дополнительно проверяет mode=research, свежий exposure, frozen hash, policy, calibration и все обязательные результаты. Нет достаточных групп или мощности — inconclusive. Инженерный mode не получает confirmed даже на идеальных числах.

```python
def tail_pvalue(n: int, successes: int) -> float:
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("invalid sign-test counts")
    return sum(math.comb(n, k) for k in range(successes, n + 1)) / (2 ** n)
```

- [ ] **Step 4: GREEN** и независимое ручное сравнение literal probabilities; проверить 108 параллельных pure assessments без мутации входов. Это проверка вычисления, не новый ML-прогон.
- [ ] **Step 5: Commit** `feat(evolve): assess research gains with a calibrated protocol`.

### Task 6: Причинное предложение и настоящий построитель ревизии

**Files:** создать `research/agents.py`; создать `test_agents.py`.

**Interfaces:** `propose_research`/`build_revision`/`analyze_dev` из spec. ResearchProposal содержит observation/mechanism/conditions/intervention/expected_observations/alternative/falsifier/suggested_scope, два revision intents, фиксированный контроль stock_revert и привязанный открытый source site. Revision содержит настоящий применённый PatchCandidate и normalized source-state hash. Private Pydantic DTO `ResearchProposalResponse` и `DevDiagnosisResponse` преобразуются в проверенные frozen ResearchProposal/DevDiagnosis; domain dataclass не передаётся непосредственно в AIInference.create.

- [ ] **Step 1: Написать интеграцию с реальным Fixer и scripted transport.** Сделать маленький FEDOT fixture с функцией выбора кандидатов; ответ `_complete` задаёт конкретный SEARCH/REPLACE через обычный PatchProposal, а не подменяет `fix_lead`/`apply_patch`. Проверить изменившийся файл, distinct revisions, saved candidate и сравнительные технические gates. Переданные Planner/Fixer contexts должны быть одинаковы при изменении закрытых targets/метрик. Предложенный моделью узкий scope не изменяет protocol bindings.

```python
def test_revision_changes_real_source(research_source, proposal, dev_evidence,
                                     scripted_fixer, tmp_path):
    revision = build_revision(source=research_source, workspace=tmp_path,
        proposal=proposal, revision_id="r1", inference=scripted_fixer,
        evidence=dev_evidence)
    assert "return sorted(candidates)" in (revision.checkout / "fedot/search.py").read_text()
    assert revision.patch_hash != ""
    assert (research_source / "fedot/search.py").read_text() == "def rank(candidates):\n    return candidates\n"
```

Test utilities определяют буквальный source и транспорт с валидным полным PatchProposal; не считать постоянный print механизмом. Отдельные случаи: модель предлагает изменение evaluator/protocol/FINAL-пути; пустая причинная гипотеза; нет альтернативного объяснения; дубль итогового патча; несовпадение модели/fallback.

- [ ] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_agents.py --tb=short`.
- [ ] **Step 3: Реализовать planner через `capture_structured_create(..., ResearchProposalResponse)` и typed DevEvidence.** Валидировать private DTO и преобразовать в domain ResearchProposal. Создать `MatchSite(...,hypothesis_kind="quality")` и передать его в существующий `fix_lead` с DEV feedback и отдельной копией; аргумента hypothesis_kind у fix_lead нет. Fixer сам применяет патч — повторно не применять. Использовать `normalized_patch_hash(...,checkout=...)`, `measure_fedot_tests`, `confirm_candidate_tests`, existing behavior probe. В каждой ревизии одна интервенция; reverse edits на отдельной копии должны восстановить исходный source hash, а stock receipts DEV дают контроль stock_revert. Третья ablated ветвь не создаётся. Изменения разрешены только в допустимых FEDOT runtime paths. Дополнительные retries не создают незарегистрированных ревизий.

```python
candidate = fix_lead(
    checkout, proposal.lead, inference=inference, workspace=revision_workspace,
    feedback=render_dev_feedback(evidence, diagnosis), verification=render_proposal(proposal),
    hypothesis_id=proposal.proposal_id,
)
```

Уточнение при проверке коммитнутого API: `fix_lead` не принимает незакоммиченный `technical_identity`; исследовательский режим хранит эти identity в собственных Revision/Store/LLM audit и сохраняет существующий `hypothesis_id`. Legacy ProcedureLibrary и её незакоммиченные изменения не включаются в новый режим скрытой зависимостью.

`build_revision` получает study/source/protocol identity через checked proposal/evidence; IDs первой версии фиксированы как r1/r2, неизвестный ID отвергается до создания checkout. Сверить совпадение proposal/evidence identity; не передавать скрытые bindings или произвольный dict с FINAL.

`analyze_dev` выполняет один `capture_structured_create(..., DevDiagnosisResponse)` после DEV каждой ревизии, преобразует ответ в DevDiagnosis и сохраняет его происхождение. Исходные метрики оценивает analysis.py; текст модели не меняет scientific verdict. Диагноз r1 передаётся в build_revision r2 явным diagnosis keyword вместе с export_dev_evidence(...,revision_id="r1"). Renderer render_dev_feedback проверяет совпадение study/protocol/proposal/revision/evidence digest и добавляет только разрешённые поля. Для r1 diagnosis=None. Тест изменяет diagnosis и проверяет реальный captured контекст второго Fixer; чужой диагноз отвергается до вызова модели. Вызов анализа учитывается реальным provider bridge, а не считается бесплатным. Тесты проверяют передачу результата в реальный второй Fixer и отсутствие вызовов после selection.

- [ ] **Step 4: GREEN**, включая existing fixer/procedure/model-contract tests. Scripted transport доказывает проводку и контракты, не качество идей LLM.
- [ ] **Step 5: Commit** `feat(evolve): propose causal AutoML studies and build revisions`.

### Task 7: Координатор, физический расход и безопасный resume

**Files:** создать `research/coordinator.py`; дополнить `research/{budget,evidence,runner,agents}.py` по интерфейсам; создать `test_coordinator.py`.

**Interfaces:** `run_study(...)->StudyResult` из spec; `StudyResult` содержит study/protocol identity, status, frozen_revision_id, human_report_path и budget snapshot. control_root передаётся явным обязательным аргументом, а не выводится из workspace. Один владелец control-root, один scheduler. Ни одно состояние после selection не разрешает новый модельный вызов.

- [ ] **Step 1: Написать конечный маршрут и fault injection.** Использовать настоящие ledger/store/planner/Fixer; scripted transport и внешнюю side-runner границу для быстрых unit cases. Callback после каждого durable transition позволяет оборвать тест, затем resume с объектом inference, который бросает AssertionError при любом вызове. Проверить возврат к той же frozen revision, недублирование оплаченных сторон и отказ при неизвестной физической попытке. Поздний результат старой generation не заменяет новый.

```python
def test_resume_after_selection_cannot_query_model(frozen_study, forbidden_model):
    result = run_study(protocol=frozen_study.protocol, source=frozen_study.source,
        workspace=frozen_study.workspace, control_root=frozen_study.control_root,
        planner=forbidden_model,
        fixer=forbidden_model, resume=True)
    assert result.frozen_revision_id == "r1"
    assert result.status in {"confirmed", "no_effect", "regressed", "inconclusive", "not_evaluated"}
```

`forbidden_model._complete` поднимает AssertionError; сам coordinator не должен перехватывать его как обычный no_effect. Проверить второй control-root owner, scope downgrade, calibration failure до ревизий, исчерпанный DEV reserve и отсутствие LLM после FINAL.

- [ ] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_coordinator.py --tb=short`.
- [ ] **Step 3: Реализовать переходы** preflight→calibration(r0)→profile_development→propose→r1/DEV/analyze_dev→r2/DEV/analyze_dev→seal DEV→freeze portfolio→selection→freeze revision→reserve FINAL→confirm→human report. Если r1 или r2 технически отвергнута, не создавать скрытую замену сверх двух. Переходы хэшируются и сохраняются до внешнего действия. Один scheduler делится всеми группами. Guard roster берётся из протокола и source impact; proposal не сокращает его.

Provider budget bridge в `research/budget.py` оборачивает фактический `_complete` attempt, учитывает retries и restores клиент на выходе. Сохранить существующий EvolveRunBudget для process-local caps, но каждый реальный provider attempt резервирует durable ticket. Token cap и фиксированная верхняя стоимость обязательны; неизвестный actual оставляет reservation занятой. Внешний `run_quality_side` получает ticket до spawn и receipt после durable result. Никаких автоматических повторов после неопределённого crash.

```python
if store.load_frozen() is not None:
    return resume_confirmation_without_models(protocol, store, ledger, scheduler)
```

`resume_confirmation_without_models` — локальная функция coordinator, принимающая только эти четыре аргумента; она читает тот же frozen proof и план незавершённых сторон. Ни planner, ни fixer в её зависимости не входят. Завершённый закрытый результат возвращается без повторного обучения.

- [ ] **Step 4: GREEN**; выполнить по одному crash после reserve/spawn/result/seal/freeze/exposure/first-final-side, проверить реальные state files и суммы. Параллельно запустить две ревизии через один scheduler: внешний counter+Barrier на границе side runner должен наблюдать `1 < observed_peak <= cap`, а native acceptance — пересекающиеся интервалы invocation. Счётчик scheduler.peak_compute_workers может быть нулём на blocking group path и не служит этой проверкой. Проверить уникальность каталогов и отсутствие расхода training budget во время ожидания.
- [ ] **Step 5: Commit** `feat(evolve): coordinate a bounded reproducible research cycle`.

### Task 8: CLI и реальный инженерный acceptance

**Files:** создать `research/cli.py`; изменить `__main__.py` и README; создать `test_cli.py`, `tests/integration/test_evolve_research_native.py`.

**Interfaces:** `register_parser(subparsers)` и `handle(args, *, clients_factory)->int`. Команды `research plan/run/resume/status/report`; plan/status/report read-only. `run/resume` требуют явный `--apply`, существующий protocol и control-root. Research mode требует полный профиль; короткий `mode=engineering` маркируется отдельно и никогда не подтверждает качество.

- [ ] **Step 1: Написать parser→handler тесты.** `plan` печатает roster, количество физических сторон, верхнюю стоимость и FINAL reserve, не создаёт модель/worker. `run` без --apply не исполняет. Повтор run на занятом workspace не создаёт клиента. Human report не вызывает LLM и не становится DEV evidence.

```python
def test_plan_has_no_model_or_worker_effects(protocol_file, monkeypatch, capsys):
    monkeypatch.setattr("fedotllm.agents.evolve.__main__._stage_inferences",
                        lambda *a, **k: pytest.fail("model created by read-only plan"))
    assert main(["research", "plan", "--protocol", str(protocol_file)]) == 0
    assert '"planned_sides"' in capsys.readouterr().out
```

Native acceptance — отдельный opt-in `EVOLVE_RESEARCH_NATIVE_FEDOT` с путём установленного immutable FEDOT. В нём запрещено мокать `run_quality_side`, subprocess, Fedot.fit и метрику. После настоящего Fixer со scripted LLM использовать исследовательский runner/data contract с неизменённым smoke_registry и load_smoke_fold; точные smoke descriptors допустимы только в engineering mode. Два binding smoke-classification/smoke-regression в отдельных группах DEV исполняются параллельно, seed=42; неполный engineering roster не используется для научного run_study. Проверить пересекающиеся worker invocation, настоящие pipeline/metric artifacts и with_tuning=False в этом явном профиле. Отдельный unit integration проверяет полный parser→coordinator с контролируемыми внешними результатами. Полностью неподменённый полный цикл остаётся обязательным научным acceptance и не заявляется пройденным по двум компонентным тестам. Без указанного окружения native тест явно skipped с причиной.

- [ ] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/agents/research/test_cli.py --tb=short`.
- [ ] **Step 3: Реализовать тонкую регистрацию CLI и отчёт.** Parser/handler живут в новом cli.py; существующий __main__ только передаёт factory трёх проверенных клиентов. До ключа проверяются protocol/lock/budget/data. Старые CLI flags и exit codes сохраняются; новые exit codes: 0 — completed/report/plan, 2 — invalid configuration, 3 — refused ownership/budget/exposure, 4 — not_evaluated/infrastructure. `inconclusive` — завершённое исследование, не ошибка CLI и не улучшение.
- [ ] **Step 4: GREEN и полный suite**: `.venv/bin/python -m pytest -q --tb=short`; `.venv/bin/ruff check fedotllm/agents/evolve/research tests/unit/agents/research`. Затем explicit native acceptance в подходящем окружении. Записать skip reason и фактическую платформу; общий зелёный suite без native запуска не закрывает инженерный acceptance.
- [ ] **Step 5: Commit** `feat(evolve): expose the research cycle and native acceptance`.

### Task 9: Полный научный пилот на Teleport

**Files:** создать `research/evolve/scripts/run_automl_research_study.py`, `tests/unit/test_run_automl_research_study.py`; артефакты в новом timestamped каталоге `research/evolve/campaigns/`.

**Interfaces:** именованный скрипт с `--protocol`, `--fedot`, `--control-root`, `--workspace`, `--mode check|run`; default check только читает. Run использует `research run --apply` через прямой импорт/CLI, а не произвольную строку кода.

- [ ] **Step 1: Написать тест скрипта** через subprocess на локальном tmp workspace: check не создаёт клиента/worker; неизвестный аргумент, изменённый hash, занятый root, несовпадающая модель и повторный workspace дают явный отказ. Test script не читает `.env` в output и не принимает пароль/OTP.
- [ ] **Step 2: RED**: `.venv/bin/python -m pytest -q tests/unit/test_run_automl_research_study.py --tb=short`.
- [ ] **Step 3: Реализовать прозрачный wrapper.** Сохранять время, script/package hashes, non-secret args, затронутые пути и результат. Ничего не очищать и не менять в server FEDOT. Перед каждым SSH/SCP проверять `/usr/local/bin/tsh status`; при истёкшей сессии пользователь выполняет login сам. Только проверенный скрипт и явные аргументы; без удалённых interpreter heredoc/-c/pipeline, без системного сканирования.
- [ ] **Step 4: Выполнить read-only preflight** после готового кода: конкретные артефакты активного запуска, API model probe при наличии ключа, свежие подготовленные dataset descriptors и происхождение, policy margins, total caps и roster. Если свежих данных или доступа нет, записать blocked acceptance; не подменять новый FINAL просмотренными 40 задачами. Утверждённый план кода не является утверждением вымышленных dataset IDs, денежных лимитов или конкретного перезапуска.
- [ ] **Step 5: После фиксации реального manifest и авторизации конкретного запуска выполнить полный профиль**, сохранить весь протокол, все исходы и расходы. Мониторить конкретные артефакты по AGENTS.md. Подтверждённое улучшение допускается только новым proof; отрицательный исход сохраняется как результат исследования. После инженерной и научной проверки — независимое whole-branch review и commit `test(evolve): validate the first full AutoML research study` с фактическим отчётом, без обещанного заранее выигрыша.

## Самопроверка плана и условия завершения

- Все модули и функции из задач объявлены в file map/spec; tests-only helpers живут только в tests.
- Data/scope/FINAL покрыты задачами 1/2/4/7; бюджет и владение — 3/7; политика — 5; настоящие модель/worker границы — 6/8/9.
- В каждой задаче сначала RED, затем минимальный код и GREEN; не писать тесты только на исходный текст, константы или mock return.
- После успешного полного suite повторять его только при новых изменениях/ошибках; завершение требует и отдельного native acceptance, и реального научного пилота для заявления о качестве.
- Документы и инженерная реализация могут быть готовы без прироста качества. Итоговый отчёт всегда разделяет implemented/tested/native-accepted/scientifically-confirmed.
- Перед изменением ранее dirty файлов сохранять before hash и incremental diff; не stage/commit чужие hunks. Коммиты можно объединять только после проверки их самостоятельных test gates.

Рекомендованный метод исполнения — subagent-driven: протокол/данные, учёт бюджета и границы доказательств требуют независимых проверок до соединения. Задачи 2/3 можно выполнять параллельно после фиксации типов; интеграцию и закрытую проверку выполнять последовательно.
