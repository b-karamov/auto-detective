# РК2. Обучение Qwen3 на предпочтениях

Дело под капотом · Булат Карамов · МФТИ-31

Для выбора хода использованы 416 пар, для текста — 241 пара. Каждый адаптер начинает обучение с соответствующих весов РК1. В архив входят исходные SFT-адаптеры и опорные ответы.

[Ноутбук с результатами](https://github.com/b-karamov/auto-detective/blob/main/02_rk2_dpo/02_DPO.ipynb) · [PDF-отчёт](https://github.com/b-karamov/auto-detective/blob/main/02_rk2_dpo/02_DPO.pdf) · [Архив](https://github.com/b-karamov/auto-detective/releases/download/v1.0.0/02_RK2_DPO.zip)

## Проверка результатов

Откройте `02_rk2_dpo/02_DPO.html` для просмотра без Jupyter. Для пересчёта по сохранённым ответам выполните команды из корня распакованного архива в среде Python 3.12. GPU не требуется.

```sh
python3 -m pip install -r requirements-notebooks.txt
python3 -m jupyter nbconvert --execute --to notebook --output checked 02_rk2_dpo/02_DPO.ipynb
```

В `decisions/judge.jsonl` лежат оценки пар действий, в `training/judge` — слепое сравнение троек SFT. Парное сравнение текста на 240 запросах использует ответы SFT и DPO на одном устройстве. В `training/clarity` сохранён и отдельный запуск T4.

## Повторное обучение

1. Откройте [Colab_T4.ipynb](https://colab.research.google.com/github/b-karamov/auto-detective/blob/main/Colab_T4.ipynb) и выберите среду GPU T4.
2. Загрузите `02_RK2_DPO.zip` в `/content`. Для проверки данных без обучения выберите `MODE = "check"`.
3. Для обучения текста задайте `MODE = "dpo"`, для выбора хода — `MODE = "choice_dpo"`. Выполните все ячейки. Каждый запуск начинайте с исходного архива в новой среде.
4. В режиме выбора `LIMIT = 8` проверяет несколько примеров, `LIMIT = 0` использует все данные. Веса, журнал и тест будут в `torch_runs`. Результаты обучения текста находятся в `02_rk2_dpo/training/clarity` рабочей копии.

Метрики выбора из отчёта получены на Apple Silicon с MLX 4-bit. Для повторения этой конфигурации установите зависимости из `03_final/requirements.txt` и включите `TRAIN_CHOICES` в ноутбуке этапа. PyTorch использует FP16. Короткий запуск PyTorch проверен на Mac. Полное обучение выбора на T4 в Colab не проверялось.

## Данные и адаптеры

- [Пары ходов](https://github.com/b-karamov/auto-detective/blob/main/02_rk2_dpo/decisions/pairs.jsonl)
- [Веса выбора](https://github.com/b-karamov/auto-detective/blob/main/02_rk2_dpo/decisions/adapter.safetensors)
- [Пары текста](https://github.com/b-karamov/auto-detective/blob/main/02_rk2_dpo/training/clarity/preferences.jsonl)
- [Веса текста](https://github.com/b-karamov/auto-detective/blob/main/02_rk2_dpo/training/mps/clear/adapter/adapter_model.safetensors)

Файлы JSONL загружаются через `datasets.load_dataset("json", data_files=path, split="train")`. Рядом с весами в папках экспериментов лежат `run.json` и `history.jsonl`. Базовая [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) загружается отдельно.

[Репозиторий проекта](https://github.com/b-karamov/auto-detective)
