# FEDOT.LLM

Личный форк [aimclub/FEDOT.LLM](https://github.com/aimclub/FEDOT.LLM).

[Единая интеграция EvolveAgent: все PR, изменения и проверки](docs/evolve/pr-integration.md).

## EvolveAgent — исследовательский цикл

Evolve находит предложенные улучшения FEDOT, готовит ревизии и проверяет их
на датасетах утверждённого протокола. Scout получает исходный код и измерения DEV.
После закрытия DEV контроллер выбирает ревизию и открывает FINAL только для неё.

```bash
python -m fedotllm.agents.evolve runtime
python -m fedotllm.agents.evolve plan --protocol /absolute/protocol.json
python -m fedotllm.agents.evolve run --protocol /absolute/protocol.json \
  --fedot /absolute/FEDOT --workspace /absolute/study --control-root /absolute/control --apply
python -m fedotllm.agents.evolve resume --protocol /absolute/protocol.json \
  --workspace /absolute/study --control-root /absolute/control --apply
python -m fedotllm.agents.evolve status --protocol /absolute/protocol.json \
  --workspace /absolute/study --control-root /absolute/control
```

`run` работает в автономном режиме. Пара `--file` и `--line` включает целевое
воспроизведение. `--max-parallel-pairs` задаёт предел в рамках протокола. `resume`
берёт сохранённый профиль и входы. Подтверждённые обращения модели и завершённые
стороны проверки используются повторно из журнала. Неоднозначная попытка требует
сверки перед продолжением. Для проверки метрик и расхода служит `report`.

`archive` читает сохранённый итоговый JSON v19 или каталог старого запуска.
Передайте каталог очереди и `--fedot`, чтобы получить предложения, патчи и хэши
их происхождения. Для фонового запуска используйте версию библиотеки с проверенным SHA.

[Документация Evolve](fedotllm/agents/evolve/README.md) ·
[Запуск контроллера](fedotllm/agents/evolve/controller/README.md) ·
[Архивы](research/evolve/README.md)

## Upstream (не thesis entry)

- `fedotllm/main.py` — FedotAI (Supervisor / Researcher / AutoML)
- `fedotllm/agents/automl/` — LangGraph AutoML codegen
- Streamlit / Docker — как в upstream

## Установка

```bash
uv venv --python 3.11 && source .venv/bin/activate && uv sync
# FEDOTLLM_LLM_API_KEY в .env (не коммитить)
```
