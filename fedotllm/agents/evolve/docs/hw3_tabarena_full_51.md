# Результаты EvolveAgent: классический FEDOT vs обновлённый FEDOT (v1.1) на TabArena-Lite

**Кратко — что и с кем сравнивали:**

1. **Классический (стоковый)** `FEDOT` (`aimclub/FEDOT`, зафиксированный commit [`8990f28`](https://github.com/aimclub/FEDOT/commit/8990f28)) **против обновлённого** `FEDOT v1.1` (общий PR со всеми 7 слоями: [anpilove/FEDOT#71](https://github.com/anpilove/FEDOT/pull/71), по отдельности [#64–#70](https://github.com/anpilove/FEDOT/pulls)).
2. **Оба варианта FEDOT против 42 официальных семейств моделей (84 конфигов)** современного табличного бенчмарка **[TabArena-Lite](https://tabarena.ai/)** ([репозиторий](https://github.com/autogluon/tabarena)): AutoGluon, TabPFN, CatBoost, LightGBM, XGBoost, RealMLP, EBM, ExtraTrees, FastAI, RandomForest, NN_TORCH, TA-NORI и др.

## 1. Сводка на TabArena-Lite (51 датасет, 1 час, 8 CPU, Fold 0)

| Версия FEDOT                                     | Место среди семейств (из 43) | Место среди конфигов (из 85) | Elo (95% CI)                | Winrate | Improvability | Valid-47 Elo               | Сбои     | Среднее время |
| ------------------------------------------------ | ---------------------------: | ---------------------------: | --------------------------: | ------: | ------------: | -------------------------: | -------: | ------------: |
| **Классический** `FEDOT` **(**`8990f28`**)**     | `#37 / 43`                   | `#64 / 85`                   | `1119.1` (`+52.4/-64.2`)    | `34.6%` | `24.2%`       | `1128.5`                   | `4 / 51` | `58.6 мин`    |
| Промежуточный `MVP v1` (`#64–#66`, фикс сбоев)   | `#37 / 43`                   | `#63 / 85`                   | `1124.8` (`+56.5/-55.4`)    | `35.2%` | `22.2%`       | `1117.4`                   | `0 / 51` | `60.5 мин`    |
| **Обновлённый** `FEDOT v1.1` **(**`#64–#70`**)** | `#32 / 43` **(**`+5`**)**    | `#50 / 85` **(**`+14`**)**   | `1226.8` **(**`+107.7`**)** | `46.2%` | `19.5%`       | `1225.4` **(**`+96.9`**)** | `0 / 51` | `57.2 мин`    |

- **Парно на одном железе (**`31/31` **vs классический FEDOT):** `20W / 1T / 10L`, среднее уменьшение ошибки `+7.78%` (`95% CI [+1.55%, +15.71%]`), IQM `+1.87%` (в плюсе по бинарной классификации, мультиклассу и регрессии).
- **Независимый OOD-бенчмарк** `BeyondArena` **(**`16/17` **валидных, 0 новых ошибок):** среднее `+3.14%`, быстрее стока на `4.3 мин`.
- **Не-регрессия:** `316 / 316` unit-тестов `FEDOT` зелёные; `4 / 4` задач Time Series без деградации.

## 2. Где FEDOT на официальном лидерборде TabArena-Lite (вырезка)

*(Топ-5 лидеров для ориентира + полоса* `#46–#68` *вокруг обоих FEDOT. В совместной таблице 86 строк = 84 официальных конфига + 2 версии FEDOT, поэтому классический* `FEDOT` *здесь* `#65`*, а в индивидуальном зачёте 1-против-84 —* `#64 / 85`*.)*

| Позиция (из 86) | Модель / конфиг                                | Elo      | Winrate | Improvability |
| --------------: | ---------------------------------------------- | -------: | ------: | ------------: |
| `#1`            | `TabFM+`                                       | `1837.4` | `93.3%` | `5.2%`        |
| `#2`            | `AutoGluon 1.6 (noncommercial, 4h)`            | `1830.8` | `93.1%` | `6.3%`        |
| `#3`            | `TABFM (default)`                              | `1796.8` | `91.9%` | `5.6%`        |
| `#4`            | `AutoGluon 1.6 (extreme, 4h)`                  | `1758.5` | `90.4%` | `7.1%`        |
| `#5`            | `TA-EXAONE-TABULAR (default)`                  | `1747.1` | `89.9%` | `7.8%`        |
| `...`           | *(пропущены позиции* `#6`*–*`#45`*)*           | `...`    | `...`   | `...`         |
| `#46`           | `NN_TORCH (tuned + ensemble)`                  | `1249.4` | `48.7%` | `18.1%`       |
| `#47`           | `REALMLP_GPU (default)`                        | `1247.1` | `48.4%` | `18.7%`       |
| `#48`           | `SAP-RPT-OSS (default)`                        | `1241.6` | `47.8%` | `19.8%`       |
| `#49`           | `BETA_GPU (default)`                           | `1239.5` | `47.6%` | `19.8%`       |
| `#50`           | **🔥** `FEDOT v1.1` **(наш, 7 PR)**            | `1226.8` | `46.2%` | `19.5%`       |
| `#51`           | `TABPFNV2_GPU (default)`                       | `1223.4` | `45.8%` | `19.5%`       |
| `#52`           | `MNCA_GPU (default)`                           | `1218.3` | `45.2%` | `20.8%`       |
| `#53`           | `EBM (tuned)`                                  | `1207.8` | `44.1%` | `20.0%`       |
| `#54`           | `XT (tuned + ensemble)`                        | `1199.3` | `43.1%` | `20.5%`       |
| `#55`           | `NN_TORCH (tuned)`                             | `1188.6` | `42.0%` | `19.8%`       |
| `#56`           | `EBM (default)`                                | `1187.9` | `41.9%` | `20.7%`       |
| `#57`           | `XGB (default)`                                | `1186.9` | `41.8%` | `19.8%`       |
| `#58`           | `FASTAI (tuned + ensemble)`                    | `1170.6` | `40.0%` | `21.4%`       |
| `#59`           | `XT (tuned)`                                   | `1169.9` | `40.0%` | `21.6%`       |
| `#60`           | `TA-NORI-30M (default)`                        | `1166.8` | `39.6%` | `23.6%`       |
| `#61`           | `RF (tuned + ensemble)`                        | `1163.2` | `39.2%` | `21.6%`       |
| `#62`           | `TA-NORI (default)`                            | `1157.2` | `38.6%` | `23.9%`       |
| `#63`           | `GBM (default)`                                | `1157.1` | `38.6%` | `20.5%`       |
| `#64`           | `RF (tuned)`                                   | `1124.3` | `35.2%` | `22.3%`       |
| `#65`           | `FEDOT stock` **(классический** `8990f28`**)** | `1119.1` | `34.6%` | `24.2%`       |
| `#66`           | `FASTAI (tuned)`                               | `1105.7` | `33.3%` | `22.9%`       |
| `#67`           | `PB (tuned + ensemble)`                        | `1082.6` | `31.0%` | `27.5%`       |
| `#68`           | `TA-ILTM (default)`                            | `1081.0` | `30.8%` | `23.9%`       |

**Ключевые модели, которые** `FEDOT v1.1` **(CPU, 1ч) обогнал в рейтинге:** `TABPFNV2_GPU (default)`, `MNCA_GPU (default)`, `EBM (tuned)`, `ExtraTrees (tuned + ensemble)`, `NN_TORCH (tuned)`, `XGBoost (default)`, `FastAI (tuned + ensemble)`, `RandomForest (tuned + ensemble)`, `LightGBM / GBM (default)`, `TA-NORI`.

## 3. Результаты по каждому из 51 датасета `TabArena-Lite`

*(Значения показаны в родных единицах метрики: для* `roc_auc ↑` *— сам ROC-AUC, **чем выше, тем лучше**; для* `log_loss ↓` *и* `rmse ↓` *— **чем ниже, тем лучше**. Колонка* `Δ ошибки (%)` *— относительное снижение ошибки* `error` *по протоколу TabArena (*`1 - ROC-AUC` *для* `roc_auc`*,* `log_loss` */* `RMSE` *для остальных): положительный* `%` *=* `FEDOT v1.1` *лучше классического* `FEDOT`*.)*

**Итого по 51 датасету (**`v1.1` **vs классический** `FEDOT`**):** починено `4` **падений** (`47/51 → 51/51`); на 47 общих датасетах `33 побед / 1 ничья / 13 поражений`, среднее снижение ошибки `+7.02%`, медиана `+2.44%`.

| #   | Датасет                                      | Тип задачи | Метрика      | Классический FEDOT | Новый FEDOT v1.1 | Δ ошибки (%) | Исход          |
| --: | -------------------------------------------- | ---------- | ------------ | -----------------: | ---------------: | -----------: | -------------- |
| 1   | `HR_Analytics_Job_Change_of_Data_Scientists` | binary     | `roc_auc ↑`  | **CRASH**          | `0.80654`        | —            | ✅ Починен сбой |
| 2   | `QSAR-TID-11`                                | regression | `rmse ↓`     | **CRASH**          | `0.85745`        | —            | ✅ Починен сбой |
| 3   | `anneal`                                     | multiclass | `log_loss ↓` | **CRASH**          | `0.05665`        | —            | ✅ Починен сбой |
| 4   | `hiva_agnostic`                              | multiclass | `log_loss ↓` | **CRASH**          | `0.17378`        | —            | ✅ Починен сбой |
| 5   | `splice`                                     | multiclass | `log_loss ↓` | `0.28619`          | `0.09284`        | `+67.56%`    | ✅ Лучше        |
| 6   | `polish_companies_bankruptcy`                | binary     | `roc_auc ↑`  | `0.96506`          | `0.98357`        | `+52.98%`    | ✅ Лучше        |
| 7   | `maternal_health_risk`                       | multiclass | `log_loss ↓` | `0.78616`          | `0.42107`        | `+46.44%`    | ✅ Лучше        |
| 8   | `Marketing_Campaign`                         | binary     | `roc_auc ↑`  | `0.89524`          | `0.92010`        | `+23.73%`    | ✅ Лучше        |
| 9   | `airfoil_self_noise`                         | regression | `rmse ↓`     | `1.79869`          | `1.37965`        | `+23.30%`    | ✅ Лучше        |
| 10  | `NATICUSdroid`                               | binary     | `roc_auc ↑`  | `0.98339`          | `0.98619`        | `+16.89%`    | ✅ Лучше        |
| 11  | `hazelnut-spread-contaminant-detection`      | binary     | `roc_auc ↑`  | `0.96545`          | `0.97052`        | `+14.69%`    | ✅ Лучше        |
| 12  | `concrete_compressive_strength`              | regression | `rmse ↓`     | `5.32786`          | `4.66973`        | `+12.35%`    | ✅ Лучше        |
| 13  | `qsar-biodeg`                                | binary     | `roc_auc ↑`  | `0.91341`          | `0.92347`        | `+11.62%`    | ✅ Лучше        |
| 14  | `miami_housing`                              | regression | `rmse ↓`     | `100113.06914`     | `88941.83924`    | `+11.16%`    | ✅ Лучше        |
| 15  | `blood-transfusion-service-center`           | binary     | `roc_auc ↑`  | `0.71430`          | `0.74088`        | `+9.30%`     | ✅ Лучше        |
| 16  | `Bank_Customer_Churn`                        | binary     | `roc_auc ↑`  | `0.86114`          | `0.87328`        | `+8.75%`     | ✅ Лучше        |
| 17  | `APSFailure`                                 | binary     | `roc_auc ↑`  | `0.99423`          | `0.99468`        | `+7.86%`     | ✅ Лучше        |
| 18  | `Bioresponse`                                | binary     | `roc_auc ↑`  | `0.87160`          | `0.88098`        | `+7.31%`     | ✅ Лучше        |
| 19  | `customer_satisfaction_in_airline`           | binary     | `roc_auc ↑`  | `0.99311`          | `0.99357`        | `+6.71%`     | ✅ Лучше        |
| 20  | `MIC`                                        | multiclass | `log_loss ↓` | `0.58167`          | `0.54743`        | `+5.89%`     | ✅ Лучше        |
| 21  | `Fitness_Club`                               | binary     | `roc_auc ↑`  | `0.79509`          | `0.80566`        | `+5.16%`     | ✅ Лучше        |
| 22  | `churn`                                      | binary     | `roc_auc ↑`  | `0.92814`          | `0.93094`        | `+3.90%`     | ✅ Лучше        |
| 23  | `Amazon_employee_access`                     | binary     | `roc_auc ↑`  | `0.84513`          | `0.85054`        | `+3.50%`     | ✅ Лучше        |
| 24  | `E-CommereShippingData`                      | binary     | `roc_auc ↑`  | `0.73792`          | `0.74695`        | `+3.45%`     | ✅ Лучше        |
| 25  | `SDSS17`                                     | multiclass | `log_loss ↓` | `0.07501`          | `0.07264`        | `+3.16%`     | ✅ Лучше        |
| 26  | `in_vehicle_coupon_recommendation`           | binary     | `roc_auc ↑`  | `0.83657`          | `0.84157`        | `+3.06%`     | ✅ Лучше        |
| 27  | `credit_card_clients_default`                | binary     | `roc_auc ↑`  | `0.78414`          | `0.78974`        | `+2.59%`     | ✅ Лучше        |
| 28  | `houses`                                     | regression | `rmse ↓`     | `0.22864`          | `0.22305`        | `+2.44%`     | ✅ Лучше        |
| 29  | `GiveMeSomeCredit`                           | binary     | `roc_auc ↑`  | `0.86372`          | `0.86667`        | `+2.16%`     | ✅ Лучше        |
| 30  | `jm1`                                        | binary     | `roc_auc ↑`  | `0.76969`          | `0.77456`        | `+2.12%`     | ✅ Лучше        |
| 31  | `diamonds`                                   | regression | `rmse ↓`     | `558.68505`        | `550.25617`      | `+1.51%`     | ✅ Лучше        |
| 32  | `students_dropout_and_academic_success`      | multiclass | `log_loss ↓` | `0.69356`          | `0.68645`        | `+1.03%`     | ✅ Лучше        |
| 33  | `heloc`                                      | binary     | `roc_auc ↑`  | `0.79554`          | `0.79764`        | `+1.03%`     | ✅ Лучше        |
| 34  | `physiochemical_protein`                     | regression | `rmse ↓`     | `3.57393`          | `3.55123`        | `+0.64%`     | ✅ Лучше        |
| 35  | `QSAR_fish_toxicity`                         | regression | `rmse ↓`     | `0.96727`          | `0.96543`        | `+0.19%`     | ✅ Лучше        |
| 36  | `healthcare_insurance_expenses`              | regression | `rmse ↓`     | `4119.07218`       | `4113.22459`     | `+0.14%`     | ✅ Лучше        |
| 37  | `superconductivity`                          | regression | `rmse ↓`     | `9.51351`          | `9.50218`        | `+0.12%`     | ✅ Лучше        |
| 38  | `kddcup09_appetency`                         | binary     | `roc_auc ↑`  | `0.79063`          | `0.79063`        | `+0.00%`     | ➖ Ничья        |
| 39  | `online_shoppers_intention`                  | binary     | `roc_auc ↑`  | `0.92832`          | `0.92816`        | `-0.22%`     | 🔻 Хуже        |
| 40  | `website_phishing`                           | multiclass | `log_loss ↓` | `0.23540`          | `0.23746`        | `-0.87%`     | 🔻 Хуже        |
| 41  | `Another-Dataset-on-used-Fiat-500`           | regression | `rmse ↓`     | `695.86652`        | `705.01781`      | `-1.32%`     | 🔻 Хуже        |
| 42  | `bank-marketing`                             | binary     | `roc_auc ↑`  | `0.77632`          | `0.77271`        | `-1.61%`     | 🔻 Хуже        |
| 43  | `seismic-bumps`                              | binary     | `roc_auc ↑`  | `0.79466`          | `0.79115`        | `-1.71%`     | 🔻 Хуже        |
| 44  | `diabetes`                                   | binary     | `roc_auc ↑`  | `0.83260`          | `0.82952`        | `-1.84%`     | 🔻 Хуже        |
| 45  | `Is-this-a-good-customer`                    | binary     | `roc_auc ↑`  | `0.72778`          | `0.72028`        | `-2.76%`     | 🔻 Хуже        |
| 46  | `taiwanese_bankruptcy_prediction`            | binary     | `roc_auc ↑`  | `0.94290`          | `0.94131`        | `-2.78%`     | 🔻 Хуже        |
| 47  | `wine_quality`                               | regression | `rmse ↓`     | `0.59179`          | `0.60846`        | `-2.82%`     | 🔻 Хуже        |
| 48  | `coil2000_insurance_policies`                | binary     | `roc_auc ↑`  | `0.73894`          | `0.73082`        | `-3.11%`     | 🔻 Хуже        |
| 49  | `Diabetes130US`                              | binary     | `roc_auc ↑`  | `0.66198`          | `0.64908`        | `-3.81%`     | 🔻 Хуже        |
| 50  | `credit-g`                                   | binary     | `roc_auc ↑`  | `0.77171`          | `0.76098`        | `-4.70%`     | 🔻 Хуже        |
| 51  | `Food_Delivery_Time`                         | regression | `rmse ↓`     | `7.57277`          | `7.95792`        | `-5.09%`     | 🔻 Хуже        |

---

## 4. Ссылки на код, PR и протокол

- **Обновлённый** `FEDOT v1.1` **(общий PR со всеми 7 слоями):** https://github.com/anpilove/FEDOT/pull/71 (отдельные атомарные PR: [#64–#70](https://github.com/anpilove/FEDOT/pulls))
- **Классический (базовый)** `FEDOT`**:** https://github.com/aimclub/FEDOT/commit/8990f28 (актуальный `master`: https://github.com/aimclub/FEDOT/tree/master)
- **Код агента** `EvolveAgent` **и схема архитектуры:** https://github.com/anpilove/FEDOT.LLM/pull/131 ([README ветки](https://github.com/anpilove/FEDOT.LLM/blob/dev/README.md) `dev`)
- **Скрипт запуска** `FEDOT` **на** `TabArena-Lite`**:** https://github.com/anpilove/FEDOT.LLM/blob/dev/tools/run_tabarena_fedot.py
- **Реестр изоляции датасетов (8 DEV vs слепые бенчмарки):** https://github.com/anpilove/FEDOT.LLM/blob/dev/dataset_registry.json и [манифест 51 задачи](https://github.com/anpilove/FEDOT.LLM/blob/dev/fedotllm/evolve_bench/lite_manifest.json) `TabArena-Lite`
- **Официальный лидерборд и документация** `TabArena`**:** https://tabarena.ai/ и https://github.com/autogluon/tabarena
