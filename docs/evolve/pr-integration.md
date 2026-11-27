# EvolveAgent: интеграция PR и упрощение кода

Рабочая ветка `dev`, основа `016e49d` (исследовательский цикл v2).
Проверены **123 PR личного форка и 22 PR upstream**, включая закрытые.
Для личного форка проверялись реальные Git diff относительно merge-base, изменённые функции,
тесты и их соответствие текущей реализации. Слияние PR не использовалось как доказательство
наличия функциональности. Upstream проверен по истории, путям и пересекающимся изменениям.

## Единая рабочая ветка и следующий шаг

Дальнейшая разработка ведётся в `dev`. Рабочая копия:
`/Users/kirillanpilov/.codex/worktrees/evolve-agent-v2/FEDOT.LLM`.
Ветка переименована из `codex/evolve-unified` без изменения истории и кода.
Названия моделей и исполнителей не входят в имя рабочей ветки.

Объединение проверенных PR не означает, что все незакоммиченные эксперименты уже
перенесены. В `evolve-research-ideas/FEDOT.LLM` остаётся отдельная реализация
исследовательского поиска: литература, описание механизма, история DEV-ревизий и
связанные исходные места. Старые рабочие копии сохранены; они не являются второй
рекомендуемой веткой разработки. Автоматически накладывать их файлы поверх `dev`
нельзя: они основаны на более старом контроллере и дублируют часть новых возможностей.

### Что мешает большим улучшениям

В `research/cli.py` запуск требует `--file` и `--line`. В
`research/agents.py:build_revision` допускается ровно одна правка в одном заранее
зафиксированном месте. Это проверяемый ограниченный эксперимент, но он не покрывает
согласованное изменение нескольких частей алгоритма, например fit и predict.
Многофайловые предложения Hunt сами по себе это ограничение research не снимают.

### Порядок улучшений

1. **Один путь от поиска к проверке.** Перенести полезную логику исследовательского
   поиска из старой копии в существующий discovery. Передавать предложенное улучшение
   в существующий research-цикл вместе с `source_context` и идентификатором исходного
   кода. Не добавлять второй контроллер и отдельную систему очередей.
2. **Один механизм, несколько согласованных мест.** Расширить контракт исследования
   до проверенного набора исходных мест. Сохранить проверку происхождения кода,
   целостность всей ревизии и возможность полностью обратить изменение. Добавить
   проверки отказа при лишнем, отсутствующем или изменившемся исходном месте.
3. **Обратная связь по DEV.** Следующая ревизия должна отвечать на конкретный результат
   проверки: где механизм исполнялся, где дал эффект, где нарушил контракт. Ошибки
   инфраструктуры учитывать отдельно. FINAL не передавать генератору и не использовать
   для выбора следующей гипотезы.
4. **Измерить пользу агента.** Сравнить текущий и обновлённый цикл при одинаковых
   исходном коде, датасетах проверки, seed и вычислительном бюджете. Учитывать долю
   проверенных предложений, независимо подтверждённые улучшения, регрессии и затраты
   на одно подтверждённое улучшение. Число патчей и зелёные unit-тесты не заменяют это
   сравнение. Протокол и критерии принятия зафиксировать до просмотра результатов.

Это план следующего изменения, не заявление о реализованной автономности или росте
ML-качества. Сначала объединить поведение и контракты; затем удалять ставшие ненужными
дубли. Само по себе уменьшение числа файлов не делает агент полезнее.

## Что собрано

- Одна гипотеза может содержать несколько связанных исходных мест. Они проходят проверку
  путей/строк, сохраняются при восстановлении и попадают в ограниченный контекст модели.
  Неполная или превышающая лимит ревизия отклоняется целиком.
- Проверочный пример получает ограниченную корректировку при ошибке подготовки или
  недостигнутой цели. Это не считается опровержением алгоритмической гипотезы.
- Поиск параметров проходит направления в ширину и выбирает лучший DEV-вариант в заданном
  бюджете. FINAL не управляет поиском. Артефакт называется `dev_candidate.patch` и сам по
  себе не означает, что улучшение принято.
- Бюджетный стоп не включает fallback/retry. Остановка поиска ради резерва следующего этапа
  отличается от инфраструктурной ошибки.
- Сохранены защита исходного checkout, проверка происхождения измерений, независимость FINAL,
  ограничения исполнения и запрет выдавать отсутствие метрики за принятие улучшения.

## Что упрощено

**Production Python-файлов: 131 → 128 относительно v2.** Новых production-модулей и зависимостей нет.
Тесты и доказательства ревью считаются отдельно.

| Удалённое разделение | Где теперь поведение |
|---|---|
| `agents/scout.py`: только передача аргументов | `discovery.discover.discover_leads`, прямой вызов контроллера |
| `discovery/navigation.py` | `discovery/fedot_context.py`, вместе с построением контекста |
| `controller/patches.py` | `execution/patch.py`, вместе с операциями над патчами |

Исследовательские агенты используют `controller.probes` напрямую и больше не импортируют
весь `controller.campaign` ради одной функции. Большой `run_once` пока сохранён: механическое
перемещение его ветвей не уменьшило бы сложность решений и создало бы риск для восстановления.
Предыдущие 363 файла были снимком трёх версий, а не одним изменением агента.

## Как проверять результат

Начать с `git diff 016e49d --stat`, затем читать изменения по четырём темам:

1. `types.py`, `discovery/context.py`, `discovery/selection.py`, `storage/checkpoint.py` — целостность гипотезы.
2. `agents/verifier.py`, `agents/probe_builder.py`, `discovery/targets.py` — достоверность проверки.
3. `commands/configuration_search.py`, `benchmark/runner.py` — выбор по DEV и переносимый патч.
4. `llm.py`, `storage/run_budget.py`, `controller/campaign.py` — бюджет и восстановление.

Новые регрессионные тесты сгруппированы в три файла: multi_site, probe_recovery,
configuration_search. Это проверки поведения, а не новые подсистемы production-кода.

Режим `research run` v2 по-прежнему требует вручную выбрать начальный файл/строку.
Многофайловые предложения добавлены в Hunt. Полностью автономный Hunt → research run
не заявляется как выполненная часть этого объединения. Улучшения ML должны подтверждаться
отдельным реальным экспериментом; unit-тесты доказывают только инженерные свойства.

## Проверки интеграции

- Полный набор `tests/unit/agents tests/unit/llm`: 1889 passed, 9 failed, 1 skipped.
- Восемь падений вызвал отсутствующий `FEDOTLLM_REPO_PATH` в отдельной рабочей копии.
  После указания существующего локального checkout: 3 проверки CLI/microbenchmark и
  5 проверок контекста прошли. Исходный FEDOT не изменялся.
- Одна регрессия касалась сообщения о выданном резервном ходе. Исправлена; проблемный
  тест и 60 проверок восстановления прошли. Все девять первоначально упавших тестов
  повторно прошли. Итого проверены 1898 успешных случаев, один пропущен.
- Ruff для изменённых Python-файлов, `git diff --check`, CLI `research --help` и
  применение сохранённого DEV-патча через `git apply --check` прошли.
- Реальный поиск улучшений и большой ML-бенчмарк не запускались. Эти проверки не
  подтверждают рост качества FEDOT.

Для повторения полного набора используйте окружение проекта и явно выбранный checkout:

```bash
FEDOTLLM_REPO_PATH=/path/to/FEDOT python -m pytest tests/unit/agents tests/unit/llm -q
```

## Решение по каждому PR личного форка

«Адаптировано» означает перенос общей полезной части с тестами, а не всех строк PR.
«Актуальный эквивалент» означает сохранение смысла в текущей реализации.
«Не переносится» означает сознательное исключение предложенного механизма.
Документы и исследовательские примеры доступны по исходным ссылкам.

| PR и исходное название | Решение | Причина |
|---|---|---|
| [2 — metric-agent: better leads, reject no-op patches](https://github.com/anpilove/FEDOT.LLM/pull/2) (`713217f7`) | Актуальный эквивалент | Существуют актуальные проверки no-op и исходного контекста; исторический metric-agent не дублируется. |
| [4 — chore: add Cloud Agent dev environment config](https://github.com/anpilove/FEDOT.LLM/pull/4) (`819d6b9c`) | История/документы | Конфигурация/документация; не возвращается старое форматирование и отдельная копия агента. |
| [5 — Configure Ruff, pre-commit, and the EvolveAgent README](https://github.com/anpilove/FEDOT.LLM/pull/5) (`0465e475`) | Актуальный эквивалент | Конфигурация/документация; не возвращается старое форматирование и отдельная копия агента. |
| [6 — HW1: Ruff, pre-commit и дизайн-документ EvolveAgent](https://github.com/anpilove/FEDOT.LLM/pull/6) (`6fccf986`) | Актуальный эквивалент | Конфигурация/документация; не возвращается старое форматирование и отдельная копия агента. |
| [7 — EvolveAgent: Ruff, pre-commit и дизайн-документ](https://github.com/anpilove/FEDOT.LLM/pull/7) (`467957bd`) | История/документы | Конфигурация/документация; не возвращается старое форматирование и отдельная копия агента. |
| [8 — EvolveAgent: Ruff, pre-commit и дизайн-документ](https://github.com/anpilove/FEDOT.LLM/pull/8) (`6f09d7ca`) | Актуальный эквивалент | Конфигурация/документация; не возвращается старое форматирование и отдельная копия агента. |
| [9 — research: независимая проверка EvolveAgent × FEDOT (pilot ideal preflight)](https://github.com/anpilove/FEDOT.LLM/pull/9) (`a42d177e`) | Актуальный эквивалент | Актуальный doctor --quality проверяет выбранный runtime; старый прототип return_best не добавляется. |
| [10 — fix(evolve): controller reliability through return_best and watchdog outcomes](https://github.com/anpilove/FEDOT.LLM/pull/10) (`8f3bea40`) | Актуальный эквивалент | Сохранены актуальные runtime-проверки v2; эвристический прогноз длительности повторной попытки не переносится. |
| [11 — feat(evolve): offline early screen of archived quality pairs](https://github.com/anpilove/FEDOT.LLM/pull/11) (`c0bb1912`) | История/документы | Для архива используется research archive; правило «улучшены все 40» не становится критерием принятия. |
| [12 — fix(evolve): refuse KEEP when a requested dataset was not measured](https://github.com/anpilove/FEDOT.LLM/pull/12) (`6719ab64`) | Актуальный эквивалент | Полезный смысл учтён в существующем пути; отдельная историческая реализация не добавляется. |
| [13 — fix(evolve): name the checkout import error in doctor](https://github.com/anpilove/FEDOT.LLM/pull/13) (`a652cbc8`) | Актуальный эквивалент | В doctor --quality уже есть фактический импорт и структурированная причина ошибки; второй preflight не добавлен. |
| [15 — fix(evolve): do not drop a configuration search that never measured](https://github.com/anpilove/FEDOT.LLM/pull/15) (`15ad4976`) | Адаптировано | Полезный смысл учтён в существующем пути; отдельная историческая реализация не добавляется. |
| [16 — fix(evolve): stop when both behavior probes fail before import](https://github.com/anpilove/FEDOT.LLM/pull/16) (`f8e7e689`) | Не переносится | Проверка без валидного результата блокируется; stdout-маркер модельного кода не принят как доверенное доказательство инфраструктурного сбоя. |
| [17 — Install the dask runtime pinned FEDOT imports](https://github.com/anpilove/FEDOT.LLM/pull/17) (`81e2ccc1`) | Актуальный эквивалент | Окружение проверяется по выбранному FEDOT; исторический pin dask-ml не навязывается всему проекту. |
| [18 — Leave the kept configuration patch after the experiment is discarded](https://github.com/anpilove/FEDOT.LLM/pull/18) (`f154d72f`) | Адаптировано | DEV-патч сохраняется вне временного checkout. |
| [19 — Keep the stronger configuration default within the trial budget](https://github.com/anpilove/FEDOT.LLM/pull/19) (`6ad86bbb`) | Адаптировано | Лучший проходящий DEV-вариант выбирается в фиксированном бюджете; проигравшие checkout закрываются. |
| [20 — Make the kept configuration patch apply with git apply](https://github.com/anpilove/FEDOT.LLM/pull/20) (`d00ecbf2`) | Адаптировано | Сохраняется diff полных файлов; проверен git apply --check. |
| [21 — Score the next default and record why a trial dropped](https://github.com/anpilove/FEDOT.LLM/pull/21) (`91d4e36a`) | Актуальный эквивалент | Сохраняются все trials и отдельно выбранная строка; последний trial больше не обозначает победителя. |
| [22 — Step farther when a larger default beats an earlier keep](https://github.com/anpilove/FEDOT.LLM/pull/22) (`4c28447e`) | Актуальный эквивалент | Не переносится немедленное углубление одного параметра; сначала проверяются другие параметры. |
| [23 — Keep the configuration default with the stronger FINAL delta](https://github.com/anpilove/FEDOT.LLM/pull/23) (`1bbf3144`) | Не переносится | Выбор по максимальному FINAL нарушает независимость финальной проверки. |
| [24 — Apply a measured default when run has no model key](https://github.com/anpilove/FEDOT.LLM/pull/24) (`dfccc35b`) | Не переносится | Отдельный keyless FINAL-поиск не добавляется; существующие команды сохраняются. |
| [25 — Skip measured defaults and keep the stronger FINAL](https://github.com/anpilove/FEDOT.LLM/pull/25) (`801ec42b`) | Актуальный эквивалент | Сохранён dedup по хэшу патча; ранжирование прошлых FINAL не переносится. |
| [26 — Measure the next default on top of the kept patch](https://github.com/anpilove/FEDOT.LLM/pull/26) (`cada4f9a`) | Не переносится | Автоматическое накопление патчей меняет baseline; нужен новый явно зафиксированный источник. |
| [27 — FINAL-score a DEV keep that lost the DEV race](https://github.com/anpilove/FEDOT.LLM/pull/27) (`1607b016`) | Не переносится | Нельзя отправлять проигравшие DEV-варианты на FINAL для повторного выбора. |
| [28 — Hunt the next FEDOT operation after a kept default](https://github.com/anpilove/FEDOT.LLM/pull/28) (`6ccd2de4`) | Не переносится | Заданные вручную последовательности моделей/датасетов не становятся стратегией агента. |
| [29 — Try each FEDOT parameter once before a second scale](https://github.com/anpilove/FEDOT.LLM/pull/29) (`c5eb850d`) | Адаптировано | Сначала по одному значению каждого параметра. |
| [30 — Keep a weak near-miss behind the next parameter](https://github.com/anpilove/FEDOT.LLM/pull/30) (`26159e01`) | Адаптировано | Слабое уточнение ждёт проверки новых параметров. |
| [31 — Measure the discarded LightGBM early-stopping callback](https://github.com/anpilove/FEDOT.LLM/pull/31) (`80d6237d`) | Не переносится | Конкретный callback — исследовательский пример, не встроенная подсказка решения. |
| [32 — Try an unmeasured parameter before a historical refinement](https://github.com/anpilove/FEDOT.LLM/pull/32) (`9a02e3aa`) | Адаптировано | Исторические уточнения не вытесняют новые направления. |
| [33 — Defer a bundle of values that were already measured](https://github.com/anpilove/FEDOT.LLM/pull/33) (`f7ef4f12`) | Адаптировано | Измеренные комбинации отложены; взаимодействия параметров не исключаются. |
| [34 — Skip inert bundles and keep later parameters in the hunt](https://github.com/anpilove/FEDOT.LLM/pull/34) (`8053340e`) | Адаптировано | Очередь полнее и ограничена исследуемыми операциями; нулевые отдельные эффекты не запрещают комбинацию. |
| [35 — Try the second scale before a historical refinement](https://github.com/anpilove/FEDOT.LLM/pull/35) (`d501cadd`) | Адаптировано | Вторая шкала общего поиска идёт до исторических уточнений. |
| [36 — Hunt catboost after an exhausted lgbm surface](https://github.com/anpilove/FEDOT.LLM/pull/36) (`f3e12f07`) | Не переносится | Исторический порядок моделей не переносится. |
| [37 — Score FINAL before the comparative pytest suite](https://github.com/anpilove/FEDOT.LLM/pull/37) (`001698b8`) | Не переносится | FINAL не открывается раньше обязательных проверок. |
| [38 — Hunt xgboost after an exhausted catboost surface](https://github.com/anpilove/FEDOT.LLM/pull/38) (`3986b3ef`) | Не переносится | Заданный список xgboost-датасетов не является общим поиском. |
| [39 — Stop a one-task lift before full DEV](https://github.com/anpilove/FEDOT.LLM/pull/39) (`c7ec273b`) | Не переносится | Покрытие определяется протоколом; отдельная историческая эвристика не добавляется. |
| [40 — Cap an unset tree depth below the XGBoost default](https://github.com/anpilove/FEDOT.LLM/pull/40) (`ea15a705`) | Адаптировано | Учтён реальный unset max_depth XGBoost. |
| [41 — Strengthen unset XGBoost L2 instead of removing it](https://github.com/anpilove/FEDOT.LLM/pull/41) (`31595d26`) | Адаптировано | Учтён реальный unset reg_lambda XGBoost. |
| [42 — Start unset XGBoost learning rate from eta 0.3](https://github.com/anpilove/FEDOT.LLM/pull/42) (`543a0165`) | Адаптировано | Учтён unset learning_rate и область текущих операций. |
| [43 — Bisect a FINAL split around the XGBoost L2 default](https://github.com/anpilove/FEDOT.LLM/pull/43) (`92dbe569`) | Не переносится | Запрещено строить следующие параметры по разбиению FINAL. |
| [44 — Remeasure a below-threshold neighbor of a FINAL lift](https://github.com/anpilove/FEDOT.LLM/pull/44) (`19ec0bb6`) | Не переносится | Запрещено продвигать варианты по FINAL соседнего варианта. |
| [45 — Hunt logit and keep the later stacked patch](https://github.com/anpilove/FEDOT.LLM/pull/45) (`2e7c7df1`) | Не переносится | Не переносится выбор накопленного патча по FINAL. |
| [46 — Report the hunted operation when a run keeps nothing](https://github.com/anpilove/FEDOT.LLM/pull/46) (`8d9408cb`) | Актуальный эквивалент | DEV-выбор, измеренные trials и FINAL-решение представлены отдельно. |
| [47 — Leave scout enough queries to finish one file](https://github.com/anpilove/FEDOT.LLM/pull/47) (`2b1403bb`) | Адаптировано | Бюджетный стоп запрещает retry/fallback провайдера; общие лимиты не повышены. |
| [48 — Accept a module path for the enclosing verification symbol](https://github.com/anpilove/FEDOT.LLM/pull/48) (`34f66a35`) | Адаптировано | Принимается точное имя модуля/символа при сохранении привязки к файлу и строке. |
| [49 — Resume a correctness lead the verifier did not finish](https://github.com/anpilove/FEDOT.LLM/pull/49) (`7566ca86`) | Актуальный эквивалент | Сохранены checkpoint/resume; специализированная история незавершённых correctness-случаев не возвращается. |
| [50 — Treat integer zero as inside an annotated seed domain](https://github.com/anpilove/FEDOT.LLM/pull/50) (`da1398b2`) | Не переносится | Домены параметров проверяются исходниками; отдельное правило про seed=0 не добавлено. |
| [51 — Ignore a protect crash that stock already has](https://github.com/anpilove/FEDOT.LLM/pull/51) (`951715a0`) | Не переносится | Одинаковый сбой обеих сторон не превращается в валидную метрику. |
| [52 — Resume a verified patch ahead of a rejected probe](https://github.com/anpilove/FEDOT.LLM/pull/52) (`b181a5ea`) | Актуальный эквивалент | Сохранено восстановление текущей ревизии; частные переопределения истории не перенесены. |
| [53 — Print a kept diff and skip finished sites](https://github.com/anpilove/FEDOT.LLM/pull/53) (`18fa336c`) | Актуальный эквивалент | Патч доступен через артефакт и trial; постоянный запрет целого места по неудачной ревизии не добавлен. |
| [54 — Find callers of a qualified method name](https://github.com/anpilove/FEDOT.LLM/pull/54) (`0ab385a3`) | Адаптировано | Поиск вызовов учитывает Class.method и self.method. |
| [55 — Correct a behavior probe after its final crash](https://github.com/anpilove/FEDOT.LLM/pull/55) (`d41564f3`) | Адаптировано | Последняя неудачная проверка получает одно исправление с реальной диагностикой. |
| [56 — Repair a source patch after its probe crashes](https://github.com/anpilove/FEDOT.LLM/pull/56) (`e15279cd`) | Адаптировано | Ошибка только изменённой версии допускает одно исправление в существующем safety-бюджете. |
| [57 — Do not disprove a bug the probe never reached](https://github.com/anpilove/FEDOT.LLM/pull/57) (`9fd48b4d`) | Адаптировано | Неисполненная цель не считается опровержением гипотезы. |
| [58 — Retry a correctness probe that crashes before its assertion](https://github.com/anpilove/FEDOT.LLM/pull/58) (`d84c2f7f`) | Адаптировано | Ошибка подготовки примера допускает ограниченное исправление. |
| [59 — Keep an implementation probe that misses its method](https://github.com/anpilove/FEDOT.LLM/pull/59) (`55111208`) | Адаптировано | Синтаксис/недостигнутая цель обрабатываются общим механизмом исправления. |
| [60 — Name an import error before rejecting a private probe](https://github.com/anpilove/FEDOT.LLM/pull/60) (`ac9f6a69`) | Адаптировано | Ошибка импорта распознаётся до решения о публичном контракте. |
| [61 — Retry a probe when contract support is inconclusive](https://github.com/anpilove/FEDOT.LLM/pull/61) (`c3bf3fc9`) | Адаптировано | Неопределённая проверка контракта допускает одно уточнение, не автоматический успех. |
| [62 — Read the transformed matrix from OutputData.predict](https://github.com/anpilove/FEDOT.LLM/pull/62) (`5b7612f9`) | Адаптировано | Добавлена общая подсказка о результате OutputData.predict. |
| [63 — Revise a one-column datetime gain before queueing](https://github.com/anpilove/FEDOT.LLM/pull/63) (`042e0216`) | Не переносится | Не переносится запрет под конкретный datetime-эффект. |
| [64 — Reject a whole-array datetime scale before pytest](https://github.com/anpilove/FEDOT.LLM/pull/64) (`47a21f3e`) | Адаптировано | Пустые edits получают ограниченную корректировку формата; datetime-эвристики исключены. |
| [65 — Score a day-count edit before queueing it](https://github.com/anpilove/FEDOT.LLM/pull/65) (`78e8234d`) | Не переносится | Не добавляется правило под конкретное преобразование дней. |
| [66 — Stop a tied model score from taking another revision](https://github.com/anpilove/FEDOT.LLM/pull/66) (`29944b53`) | Не переносится | Правило под конкретный равный score не заменяет общий DEV-протокол. |
| [67 — Do not run a probe on a closed catalog line](https://github.com/anpilove/FEDOT.LLM/pull/67) (`0ba5938b`) | Адаптировано | Ограничение на конкретное место проверяется до запуска примера. |
| [68 — Reject a claim that an integer column holds inf](https://github.com/anpilove/FEDOT.LLM/pull/68) (`0a85024e`) | Не переносится | Не добавляется blacklist утверждений про integer/inf. |
| [69 — Reject a claim that advanced indexing is a view](https://github.com/anpilove/FEDOT.LLM/pull/69) (`a987fd8d`) | Не переносится | Не добавляется blacklist формулировок про advanced indexing. |
| [70 — Rewrite a probe that never imported FEDOT](https://github.com/anpilove/FEDOT.LLM/pull/70) (`b65f25f2`) | Адаптировано | Отсутствующий импорт обрабатывается общим ограниченным исправлением. |
| [71 — Keep the binary-id snap open until a probe runs](https://github.com/anpilove/FEDOT.LLM/pull/71) (`dd41ad1b`) | Не переносится | Исторические binary-id переопределения replay не переносятся. |
| [72 — Probe the binary-id snap through ImputationImplementation](https://github.com/anpilove/FEDOT.LLM/pull/72) (`54bec757`) | Не переносится | Предписанный конкретный класс не подменяет исследование API. |
| [73 — Give the catalog a second file decision](https://github.com/anpilove/FEDOT.LLM/pull/73) (`d88a9285`) | Не переносится | Сохранены явные лимиты запросов/действий; пороги из одного исторического запуска не копируются. |
| [74 — Reject a claim that from_numpy drops categorical features](https://github.com/anpilove/FEDOT.LLM/pull/74) (`59c6198c`) | Не переносится | Не добавляется правило под конкретный конструктор. |
| [75 — Keep the all-NaN union crash open until a mixed probe runs](https://github.com/anpilove/FEDOT.LLM/pull/75) (`2e4f5807`) | Не переносится | Историческое переоткрытие all-NaN union не переносится. |
| [76 — Rewrite a probe whose symbol and line disagree](https://github.com/anpilove/FEDOT.LLM/pull/76) (`bca8553f`) | Адаптировано | Несоответствие символа и строки получает общую диагностику. |
| [77 — Give the union lead a second import rewrite](https://github.com/anpilove/FEDOT.LLM/pull/77) (`c41c738e`) | Не переносится | Не увеличивается число попыток под отдельную гипотезу union. |
| [78 — Call ImputationImplementation instead of PipelineBuilder](https://github.com/anpilove/FEDOT.LLM/pull/78) (`ba59afd1`) | Не переносится | Не навязывается один конкретный API-класс. |
| [79 — Accept the short union method name](https://github.com/anpilove/FEDOT.LLM/pull/79) (`1675577b`) | Адаптировано | Короткое имя метода допустимо, другой владелец того же имени отклоняется. |
| [80 — Require numpy index arrays for the union probe](https://github.com/anpilove/FEDOT.LLM/pull/80) (`477e5cc1`) | Актуальный эквивалент | Требования к индексам получает проверочный пример из исходного API. |
| [81 — Treat a dropped early-stopping callback as a contract](https://github.com/anpilove/FEDOT.LLM/pull/81) (`2477adb8`) | Не переносится | Аварийный пример не признаётся успешным по строковым/AST-эвристикам. |
| [82 — Reject add_indicator as a drop-in column change](https://github.com/anpilove/FEDOT.LLM/pull/82) (`cf8ab5b0`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [83 — Reject a NaN claim on the integer datetime conversion](https://github.com/anpilove/FEDOT.LLM/pull/83) (`53a8dd2e`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [84 — Keep low-cardinality floats in the categorical heuristic](https://github.com/anpilove/FEDOT.LLM/pull/84) (`c727bc35`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [85 — Reject a raw-NaN unseen-label claim on the binary encoder](https://github.com/anpilove/FEDOT.LLM/pull/85) (`02a6b257`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [86 — Reopen the int-versus-float categorical string domain](https://github.com/anpilove/FEDOT.LLM/pull/86) (`ee730f77`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [87 — Do not treat a float upcast as the categorical string domain](https://github.com/anpilove/FEDOT.LLM/pull/87) (`4e93bb3d`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [88 — Record the categorical string-domain correctness keep](https://github.com/anpilove/FEDOT.LLM/pull/88) (`6c5a720c`) | История/документы | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [89 — Reuse the empty categorical index probe](https://github.com/anpilove/FEDOT.LLM/pull/89) (`4213555e`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [90 — Reject the empty float64 categorical index as a crash](https://github.com/anpilove/FEDOT.LLM/pull/90) (`4178a100`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [91 — Reject the unexecuted one-hot DataFrame branch](https://github.com/anpilove/FEDOT.LLM/pull/91) (`e300caa1`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [92 — Reject the NaN-target feature scan as a width change](https://github.com/anpilove/FEDOT.LLM/pull/92) (`abc1e701`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [93 — Reject the docs-only numerical_min_uniques name](https://github.com/anpilove/FEDOT.LLM/pull/93) (`a4ccc86a`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [94 — Reject restoring n_jobs after the documented rewrite](https://github.com/anpilove/FEDOT.LLM/pull/94) (`aa6890dc`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [95 — Keep categorical imputation on most_frequent](https://github.com/anpilove/FEDOT.LLM/pull/95) (`9c709537`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [96 — Rewrite a missing probe import to the unique nearby module](https://github.com/anpilove/FEDOT.LLM/pull/96) (`96876d7c`) | Адаптировано | При ошибке импорта показывается уникальный существующий модуль; код автоматически не переписывается. |
| [97 — Reject a one-hot float32 claim that follows the memory downcast](https://github.com/anpilove/FEDOT.LLM/pull/97) (`d8001861`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [98 — Reject a sentinel write that stays on the index copy](https://github.com/anpilove/FEDOT.LLM/pull/98) (`5346db78`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [99 — Support the binary correction when the mean fill stays 0.5](https://github.com/anpilove/FEDOT.LLM/pull/99) (`da9538de`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [100 — Resolve a verification target from the function it calls](https://github.com/anpilove/FEDOT.LLM/pull/100) (`700f98d5`) | Не переносится | Цель не переназначается с вызова на метод по недоказанному receiver. |
| [101 — Replay a stored reaching assertion before another verifier budget](https://github.com/anpilove/FEDOT.LLM/pull/101) (`5a284a8f`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [102 — Keep the equal-count binary imputation mean at 0.5](https://github.com/anpilove/FEDOT.LLM/pull/102) (`222362c3`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [103 — Score shared-base lift siblings before the quality queue](https://github.com/anpilove/FEDOT.LLM/pull/103) (`1662e4b2`) | Не переносится | Сохраняются независимые защитные измерения; специальный sibling-фильтр не добавляется. |
| [104 — Stop a second revision after an add_indicator width crash](https://github.com/anpilove/FEDOT.LLM/pull/104) (`31b35623`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [105 — Accept the first valid object in a structured list](https://github.com/anpilove/FEDOT.LLM/pull/105) (`b2ed40a4`) | Адаптировано | Первый валидный объект из восстановленного JSON-потока; list-схемы сохранены. |
| [106 — fix(evolve): keep a stringified choice probe from closing np.unique](https://github.com/anpilove/FEDOT.LLM/pull/106) (`92ef1df2`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [107 — fix(evolve): reject a mixed int/str unique crash as outside the string contract](https://github.com/anpilove/FEDOT.LLM/pull/107) (`b51579ba`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [108 — fix(evolve): keep a subset index print out of the quality queue](https://github.com/anpilove/FEDOT.LLM/pull/108) (`bcb853ba`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [109 — fix(evolve): retry a subset-index reject that never called convert_to_dataframe](https://github.com/anpilove/FEDOT.LLM/pull/109) (`c0559e99`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [110 — fix(evolve): close a subset reindex once the docstring only promises features](https://github.com/anpilove/FEDOT.LLM/pull/110) (`343fa1e9`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [111 — fix(evolve): reject a unique-count cap on originally-string columns](https://github.com/anpilove/FEDOT.LLM/pull/111) (`647f647c`) | Не переносится | Частная эвристика под имя, тип, значение или прошлый вывод. Сохранены общие проверки исходника и выполнения. |
| [112 — feat(evolve): test a large hypothesis instead of a one-line bug](https://github.com/anpilove/FEDOT.LLM/pull/112) (`76145bdf`) | Адаптировано | Одна гипотеза содержит до пяти дополнительных мест; paths, контекст, checkpoint и лимит edits проверяются. |
| [113 — feat(evolve): hunt FEDOT default parameters with a FINAL gate](https://github.com/anpilove/FEDOT.LLM/pull/113) (`61f95368`) | Частично, по дочерним изменениям | FINAL-зависимые выбор и дальнейший поиск исключены; DEV-поиск адаптирован отдельно. |
| [114 — feat(evolve): resume a verified probe instead of re-hunting it](https://github.com/anpilove/FEDOT.LLM/pull/114) (`72c916bb`) | Частично, по дочерним изменениям | Включены общие исправления целей/проверок из дочерних PR; частные replay-правила исключены. |
| [116 — feat(evolve): drop false contract claims before the quality queue](https://github.com/anpilove/FEDOT.LLM/pull/116) (`27358c89`) | Частично, по дочерним изменениям | Включены общие parsing/import-исправления; текстовые запреты исторических гипотез исключены. |
| [117 — feat(evolve): measure a mechanism hypothesis instead of a one-line bug](https://github.com/anpilove/FEDOT.LLM/pull/117) (`1c7794ab`) | Адаптировано | Повтор112: включена одна общая реализация многофайловой гипотезы. |
| [118 — fix(evolve): keep a shared probe exception out of the quality queue](https://github.com/anpilove/FEDOT.LLM/pull/118) (`c9abe627`) | Частично, по дочерним изменениям | Агрегат не сливается целиком: безопасные общие части перенесены отдельно, FINAL-подбор исключён. |
| [119 — fix(evolve): reject a MultiModalData copy guard that _preprocess already covers](https://github.com/anpilove/FEDOT.LLM/pull/119) (`84cca5fb`) | Не переносится | Полезный смысл учтён в существующем пути; отдельная историческая реализация не добавляется. |
| [121 — fix(evolve): leave a catalog file after a gate rejection](https://github.com/anpilove/FEDOT.LLM/pull/121) (`0d682de0`) | Не переносится | Не запрещается весь файл после одной отклонённой идеи; сохранены ограничения конкретных мест. |
| [122 — fix(evolve): fill column types when a one-hot probe cannot read them](https://github.com/anpilove/FEDOT.LLM/pull/122) (`ab46dd62`) | Не переносится | Не вставляются выдуманные типы колонок через regex; модель получает исходники и диагностику. |
| [123 — fix(evolve): keep an unexercised unique-count edit out of the quality queue](https://github.com/anpilove/FEDOT.LLM/pull/123) (`8631b81f`) | Не переносится | Имена переменных и одна строка stdout не доказывают выполнение изменённой ветки. |
| [124 — fix(evolve): reject a predict-batch recompute of fit column types](https://github.com/anpilove/FEDOT.LLM/pull/124) (`ee6b7181`) | Не переносится | Сочетание слов predict/unique не является основанием отвергать гипотезу. |
| [125 — fix(evolve): let a skipped catalog finish the file it abandoned](https://github.com/anpilove/FEDOT.LLM/pull/125) (`9948aa8a`) | Не переносится | Числовые пороги из отдельного запуска не заменяют явный общий бюджет. |
| [126 — Treat a discovery-floor stop as an empty catalog](https://github.com/anpilove/FEDOT.LLM/pull/126) (`5667a15c`) | Адаптировано | Плановый резерв этапа отличается от жёсткого лимита и инфраструктурного сбоя. |
| [127 — Reject a default eval split described as unstratified](https://github.com/anpilove/FEDOT.LLM/pull/127) (`5430360d`) | Не переносится | Фактический default проверяется по источнику; blacklist формулировки не добавлен. |
| [128 — Домашнее задание №2: EDA и этапы решения задачи EvolveAgent](https://github.com/anpilove/FEDOT.LLM/pull/128) (`bf4b87a3`) | История/документы | EDA сохранён как отдельный источник по ссылке на PR; notebook/картинки не включаются в runtime агента. |

## Проверка upstream

Ни один из этих PR не меняет Evolve. Старые интерфейсы AutoML и наборы примеров
не добавлены в интеграционный diff. Репозиторий shallow: отрицательный результат
проверки ancestry не использовался как доказательство отсутствия изменений.

| PR | Решение | Основание |
|---|---|---|
| [1 — Big Updates](https://github.com/aimclub/FEDOT.LLM/pull/1) (`96b1dfd5`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [2 — Migrated project to langchain, added devcontainer, updated the some prompts](https://github.com/aimclub/FEDOT.LLM/pull/2) (`fd76c5ef`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [3 — Refactoring, Jupyter usability updates, new stage — llm analysis, llm logging, updated structure and added entry point](https://github.com/aimclub/FEDOT.LLM/pull/3) (`3a975bcd`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [4 — Web interface on streamlit, Updated chains architecture, drawing execution pipeline ](https://github.com/aimclub/FEDOT.LLM/pull/4) (`b8bd87c2`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [5 — Added benchmarks for testing task type and categorical definition](https://github.com/aimclub/FEDOT.LLM/pull/5) (`2eb15799`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [6 — Added timeseries classification example via Fedot.Industrial](https://github.com/aimclub/FEDOT.LLM/pull/6) (`7b69eed5`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [7 — Pres added](https://github.com/aimclub/FEDOT.LLM/pull/7) (`cb0c51c1`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [8 — Readme update](https://github.com/aimclub/FEDOT.LLM/pull/8) (`b65e2264`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [9 — Added Researcher agent](https://github.com/aimclub/FEDOT.LLM/pull/9) (`4f30eb19`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [10 — hotfix: add dataset loading to examples ](https://github.com/aimclub/FEDOT.LLM/pull/10) (`b267c943`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [11 — A quick fix of import](https://github.com/aimclub/FEDOT.LLM/pull/11) (`1219aa87`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [12 — November Update](https://github.com/aimclub/FEDOT.LLM/pull/12) (`b9b5aeda`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [13 — Adds gitlab mirroring](https://github.com/aimclub/FEDOT.LLM/pull/13) (`77199b42`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [14 — README upd](https://github.com/aimclub/FEDOT.LLM/pull/14) (`236f0dd2`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [15 — December update](https://github.com/aimclub/FEDOT.LLM/pull/15) (`7ed08782`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [17 — update STREAMLIT_README.md](https://github.com/aimclub/FEDOT.LLM/pull/17) (`a2059cb7`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [18 — Predict](https://github.com/aimclub/FEDOT.LLM/pull/18) (`b825e9d8`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [19 — README clarification](https://github.com/aimclub/FEDOT.LLM/pull/19) (`e6ed275b`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [20 — Refactoring and new UI](https://github.com/aimclub/FEDOT.LLM/pull/20) (`40f26723`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [22 — Fix installation problems, update Readme and docker](https://github.com/aimclub/FEDOT.LLM/pull/22) (`cc635109`) | Сохранена текущая реализация | Старые AutoML/UI, примеры или документация; вне изменений Evolve. |
| [23 — Benchmarks](https://github.com/aimclub/FEDOT.LLM/pull/23) (`b5e2d5f6`) | Сохранена текущая реализация | Изменения benchmark не относятся к Evolve; HTTP-метка уже выражается через extra_headers. |
| [24 — Refactoring](https://github.com/aimclub/FEDOT.LLM/pull/24) (`252ffa28`) | Сохранена текущая реализация | Merge-коммит уже предок основы интеграции; общая LLM-интеграция присутствует. |
