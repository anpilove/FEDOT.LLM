# Инференс-сервис `EvolveAgent × FEDOT v1.1` (ДЗ №4)

Лёгкий многопоточный HTTP-сервис (`fedotllm/agents/evolve/inference_api.py`) на стандартной библиотеке Python (`ThreadingHTTPServer`, **без дополнительных зависимостей**), реализующий control-plane ручки EvolveAgent: проверку готовности, реестр версий моделей, AST/path-анализ области влияния патча, канонический расчёт вердикта `PROMOTE / REJECT / NOT_EVALUATED` и firewall утечек слепых бенчмарков.

## Быстрый запуск

```bash
python -m fedotllm.agents.evolve.inference_api --host 127.0.0.1 --port 8080
```

## Примеры запросов (`curl`)

```bash
# 1. Проверка живости сервиса
curl -s http://127.0.0.1:8080/health | python3 -m json.tool

# 2. Реестр версий: бейзлайн FEDOT stock vs FEDOT v1.1
curl -s http://127.0.0.1:8080/models | python3 -m json.tool

# 3. Определение скоупа проверок по изменённому файлу и коду
curl -s -X POST http://127.0.0.1:8080/scope \
  -H "Content-Type: application/json" \
  -d '{"changed_files": ["fedot/core/composer/api_composer.py"], "source_snippet": "def f(x): return x"}' \
  | python3 -m json.tool

# 4. Парный вердикт (same-hardware, error-reduction ROC-AUC, IQM, L1O)
curl -s -X POST http://127.0.0.1:8080/verdict \
  -H "Content-Type: application/json" \
  -d '{
    "pairs": [
      {"dataset": "adult", "metric": "roc_auc", "baseline": 0.920, "candidate": 0.926, "baseline_host": "fedot-a", "candidate_host": "fedot-a"},
      {"dataset": "fabert", "metric": "log_loss", "baseline": 0.810, "candidate": 0.790, "baseline_host": "fedot-a", "candidate_host": "fedot-a"}
    ]
  }' | python3 -m json.tool

# 5. Firewall утечек (заблокирует TabArena / BeyondArena)
curl -s -X POST http://127.0.0.1:8080/leakage-check \
  -H "Content-Type: application/json" \
  -d '{"text": "Try optimizing TabArena miami_housing"}' | python3 -m json.tool
```

## Воспроизводимое нагрузочное тестирование

```bash
python -m fedotllm.agents.evolve.load_test \
  --concurrency 1,5,10,25,50 \
  --requests 200 \
  --out fedotllm/agents/evolve/docs/hw4_assets/load_test_results.json
```
