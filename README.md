# Компактная сеть для смартфона: дистилляция, прунинг, квантизация

Курсовая работа по курсу **«Глубокое обучение для компьютерного зрения»** (Тема № 3).  
Цель проекта — исследовать и сравнить методы сжатия свёрточных нейросетей (Knowledge Distillation, неструктурный и структурный прунинг, INT8-квантизация) для ускорения инференса на CPU при минимальной потере точности.

---

## Быстрый старт

```bash
git clone <url-вашего-репозитория>
cd DL_course_work
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Датасет `Imagenette` (`320px`, 10 классов) скачивается автоматически в папку `./data` при первом запуске `experiments/01_distillation.ipynb`.

---

## Структура проекта

```text
├── experiments/
│   ├── 01_distillation.ipynb       # Участник 1: Учитель, базовые Ученики и дистилляция знаний
│   ├── 02_pruning.ipynb            # (Добавляет Участник 2) Неструктурный и структурный прунинг
│   └── 03_quantization_eval.ipynb  # (Добавляет Участник 3) INT8-квантизация и единый CPU-бенчмарк
├── results/
│   ├── metrics.csv                 # Сводная таблица всех экспериментов
│   └── plots/
│       └── distillation_curves.png # Графики кривых обучения (дистилляция)
├── checkpoints/                    # Веса моделей (.pt, .onnx) — в .gitignore (передаём через Google Drive)
└── data/                           # Датасет Imagenette — в .gitignore
```

---

## Распределение ролей

1. **Участник 1 (Эмилия) — База, Учитель и Дистилляция (`experiments/01_distillation.ipynb`) — ГОТОВО**
   - Подготовка `Imagenette`, фиксация `SEED = 42`.
   - Обучение Учителя (`ResNet-50`) и базовых Учеников (`ResNet-18` с нуля и pretrained).
   - Собственная реализация `kd_loss` (Cross-Entropy + KL-дивергенция с температурой `T` и весом `alpha`) + Grid Search по `(T, alpha)`.
2. **Участник 2 (Ваня) — Прунинг (`experiments/02_pruning.ipynb`)**
   - Неструктурный прунинг (`torch.nn.utils.prune`) + fine-tuning.
   - Структурный прунинг (`Torch-Pruning`) с разной долей удалённых каналов + fine-tuning.
   - Применение к `teacher_resnet50.pt` и `student_resnet18_pretrained_kd.pt`.
3. **Участник 3 (Миша) — Квантизация и CPU-бенчмарк (`experiments/03_quantization_eval.ipynb`)**
   - Единый замер **всех** моделей проекта строго на одном CPU (Accuracy, размер файла, Latency).
   - Экспорт в ONNX и INT8 PTQ (динамическая и статическая) в `ONNX Runtime`, опционально QAT.
   - Сборка комбо-модели (`KD + Pruning + INT8`) и итогового графика границы Парето.

---

## Чекпоинты для передачи команде (Google Drive)

| Файл | Модель | Best Val Accuracy | Параметры | Размер |
| :--- | :--- | :---: | :---: | :---: |
| `teacher_resnet50.pt` | ResNet-50 (Учитель) | **98.93%** | 23.53M | 90.06 МБ |
| `student_resnet18_clean.pt` | ResNet-18 (с нуля, без KD) | 85.17% | 11.18M | 42.73 МБ |
| `student_resnet18_kd_T4.0_a0.2.pt` | ResNet-18 (с нуля + KD) | **86.90%** | 11.18M | 42.73 МБ |
| `student_resnet18_pretrained.pt` | ResNet-18 (Pretrained, без KD) | 97.43% | 11.18M | 42.73 МБ |
| `student_resnet18_pretrained_kd.pt` | ResNet-18 (Pretrained + KD) | **98.06%** | 11.18M | 42.73 МБ |

---

## Итоговые результаты (таблица команды)

| Модель | Метод | Accuracy (%) | Параметры (M) | Размер (МиБ) | CPU Latency (мс) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ResNet-50 (Teacher) | Pretrained + Fine-tune | 98.93 | 23.53 | 90.06 | 82.1 |
| ResNet-18 (Student) | С нуля | 85.17 | 11.18 | 42.73 | 46.7 |
| ResNet-18 (Student) | С нуля + KD (`T=4.0, alpha=0.2`) | 86.90 | 11.18 | 42.73 | 36.6 |
| ResNet-18 (Student) | Pretrained | 97.43 | 11.18 | 42.73 | 36.7 |
| ResNet-18 (Student) | Pretrained + KD (`T=4.0, alpha=0.2`) | 98.06 | 11.18 | 42.73 | 36.4 |
| ResNet-18 (Student) | KD + Unstructured Pruning (40%) | 97.35 | 11.18 | 42.73 | — |
| ResNet-18 (Student) | KD + Structural Pruning (20%) | 96.03 | 7.13 | 27.27 | — |
| ResNet-18 (Student) | KD + Structural Pruning (40%) | 93.55 | 4.01 | 15.38 | — |
| ResNet-50 (Teacher) | Unstructured Pruning (40%) | 98.47 | 23.53 | 90.06 | — |
| ResNet-50 (Teacher) | Structural Pruning (20%) | 97.17 | 15.02 | 57.56 | — |
| ResNet-50 (Teacher) | Structural Pruning (40%) | 92.66 | 8.46 | 32.50 | — |
| ResNet-18 (Student) | INT8 PTQ static (ONNX) | 98.01 | 11.18 | 10.78 | 28.0 |
| ResNet-18 (Student) | INT8 PTQ dynamic (ONNX) | 98.09 | 11.18 | 10.71 | 137.9 |
| ResNet-18 (Combo) | KD + INT8 static | 98.01 | 11.18 | 10.78 | 28.0 |
| ResNet-18 (Combo) | KD + Pruning + INT8 | — | — | — | — |

### Квантизация (этап 3)

Подробный протокол и все форматы — в `experiments/03_quantization_eval.ipynb`, машинные результаты — в `results/quantization_metrics.csv`, график Парето — `results/plots/pareto_frontier.png`.

- **Static INT8 (QDQ)** — лучший выбор для учеников: точность ResNet-18 меняется в пределах ±0.1 п.п., размер 42.7 → 10.8 МиБ, latency ≈37 → ≈28 мс.
- **Учитель (ResNet-50) чувствителен к static INT8:** 98.93% → 90.3% (per-channel MinMax, калибровка 500 изображений). Для крупных моделей нужен QAT.
- **Dynamic INT8 на CPU невыгоден:** при точности, близкой к FP32, он в 3–4 раза медленнее static и FP32 (ResNet-18: ≈133 vs ≈28 мс).
- **Combo `KD + INT8 static`:** 98.01% при 10.78 МиБ и ≈28 мс — финальная модель для мобильного CPU.

---

## Авторство кода

- **Написано командой:** подготовка данных и цикл обучения/валидации (`train_model`), собственная реализация функции потерь дистилляции (`kd_loss`) и цикла дистилляции (`train_kd`), подбор гиперпараметров, скрипты прунинга, квантизации, CPU-бенчмарка и анализа ошибок.
- **Использованные библиотеки и готовые инструменты:** `torchvision` (предобученные архитектуры `ResNet-50`/`ResNet-18` и датасет `Imagenette`), `Torch-Pruning` (структурный прунинг каналов), `ONNX Runtime` (экспорт и INT8-квантизация).
