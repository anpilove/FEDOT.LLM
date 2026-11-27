# FEDOT.LLM

Личный форк [aimclub/FEDOT.LLM](https://github.com/aimclub/FEDOT.LLM).

[Единая интеграция EvolveAgent: все PR, изменения и проверки](docs/evolve/pr-integration.md).

## EvolveAgent — исследовательский цикл

Команда `research` в этой рабочей копии предназначена для проверки двух ревизий предложенного улучшения FEDOT. Исследователь задаёт участок кода и протокол. Контроллер сравнивает исходную версию с самой собой (A/A), собирает профиль DEV и передаёт разработочные измерения агенту. После двух ревизий контроллер сам выбирает кандидата. Данные FINAL открываются для замороженной ревизии.

Из корня этой копии, в Python-окружении проекта:

```bash
python -m fedotllm.agents.evolve research --help
python -m fedotllm.agents.evolve research runtime
python -m fedotllm.agents.evolve research archive /path/to/composite-audit.json
python -m fedotllm.agents.evolve research plan --protocol /path/to/protocol.json
python -m pytest -q tests/unit/agents/research/test_research_entry.py
```

Архивная команда читает итоговый JSON кампании v19. Команда `runtime` показывает отпечаток текущего Python и версий ML-пакетов. Для научного запуска нужен собственный зафиксированный протокол с подготовленными данными, манифестами, лимитами и отпечатком Python, которым будет выполняться FEDOT. Тесты содержат автономный пример с синтетическим провайдером и внешним worker.

`research run` начинает исследование в пустом рабочем каталоге с отдельным каталогом учёта. Обязательны `--protocol`, `--fedot`, `--file`, `--line`, `--workspace`, `--control-root` и явный `--apply`. `research confirm` продолжает проверку после завершённого DEV. Повтор завершённой проверки использует записанные измерения. Незавершённая матрица с уже оплаченными сторонами требует разбора журнала. `research status` читает сохранённое состояние. Код возврата 4 означает отсутствие допустимого результата проверки или ошибку исполнения. Успешно полученный результат всё равно надо интерпретировать по полю `status`.

[Полное исследование, пилот и условия для статьи](docs/evolve/research-preview.md) · [Код протокола](fedotllm/agents/evolve/research/protocol.py) · [Сквозные тесты](tests/unit/agents/research/)

## EvolveAgent — поиск и очередь проверок

Поиск патчей FEDOT + hour quality evaluation. **Документация и architecture map:**

**[fedotllm/agents/evolve/README.md](fedotllm/agents/evolve/README.md)**

```bash
python -m fedotllm.agents.evolve doctor --fedot /path/to/FEDOT
python -m fedotllm.agents.evolve run --fedot /path/to/FEDOT --workspace /tmp/evolve-run
```

Research campaign artifacts: **[research/evolve/README.md](research/evolve/README.md)**

## Upstream (не thesis entry)

- `fedotllm/main.py` — FedotAI (Supervisor / Researcher / AutoML)
- `fedotllm/agents/automl/` — LangGraph AutoML codegen
- Streamlit / Docker — как в upstream

## Установка

```bash
uv venv --python 3.11 && source .venv/bin/activate && uv sync
# FEDOTLLM_LLM_API_KEY в .env (не коммитить)
```
