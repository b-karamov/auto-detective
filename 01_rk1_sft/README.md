# РК1. Дообучение Qwen3 на примерах

Дело под капотом · Булат Карамов · МФТИ-31

Игрок загадывает автомобильную неисправность. На 4 400 игровых состояниях один адаптер учится выбирать ход. На 9 087 примерах другой учится формулировать вопрос или гипотезу.

[Ноутбук с результатами](https://github.com/b-karamov/auto-detective/blob/main/01_rk1_sft/01_SFT.ipynb) · [PDF-отчёт](https://github.com/b-karamov/auto-detective/blob/main/01_rk1_sft/01_SFT.pdf) · [Архив](https://github.com/b-karamov/auto-detective/releases/download/v1.0.0/01_RK1_SFT.zip)

## Проверка результатов

Откройте `01_rk1_sft/01_SFT.html` для просмотра без Jupyter. Для пересчёта по сохранённым ответам выполните команды из корня распакованного архива в среде Python 3.12. GPU не требуется.

```sh
python3 -m pip install -r requirements-notebooks.txt
python3 -m jupyter nbconvert --execute --to notebook --output checked 01_rk1_sft/01_SFT.ipynb
```

Проверка действий сравнивает выбранную букву с ответом учителя на 320 запросах. Для текста есть 240 проверок формата и эталона и отдельная слепая разметка 160 вопросов в `training/question_review.jsonl`.

## Повторное обучение

1. Откройте [Colab_T4.ipynb](https://colab.research.google.com/github/b-karamov/auto-detective/blob/main/Colab_T4.ipynb) и выберите среду GPU T4.
2. Загрузите `01_RK1_SFT.zip` в `/content`. Для проверки данных без обучения выберите `MODE = "check"`.
3. Для обучения текста задайте `MODE = "sft"`, для выбора хода — `MODE = "choice_sft"`. Выполните все ячейки. Каждый запуск начинайте с исходного архива в новой среде.
4. В режиме выбора `LIMIT = 8` проверяет несколько примеров, `LIMIT = 0` использует все данные. Веса, журнал и тест будут в `torch_runs`. Результаты обучения текста находятся в `01_rk1_sft/training` рабочей копии.

Метрики выбора из отчёта получены на Apple Silicon с MLX 4-bit. Для повторения этой конфигурации установите зависимости из `03_final/requirements.txt` и включите `TRAIN_CHOICES` в ноутбуке этапа. PyTorch использует FP16. Короткий запуск PyTorch проверен на Mac. Полное обучение выбора на T4 в Colab не проверялось.

## Данные и адаптеры

- [Обучающие ходы](https://github.com/b-karamov/auto-detective/blob/main/01_rk1_sft/decisions/train.jsonl)
- [Веса выбора](https://github.com/b-karamov/auto-detective/blob/main/01_rk1_sft/decisions/adapter.safetensors)
- [Примеры текста](https://github.com/b-karamov/auto-detective/blob/main/01_rk1_sft/training/dataset.jsonl)
- [Веса текста](https://github.com/b-karamov/auto-detective/blob/main/01_rk1_sft/training/adapter/adapter_model.safetensors)

Файлы JSONL загружаются через `datasets.load_dataset("json", data_files=path, split="train")`. Рядом с весами в папках экспериментов лежат `run.json` и `history.jsonl`. Базовая [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) загружается отдельно.

[Репозиторий проекта](https://github.com/b-karamov/auto-detective)
