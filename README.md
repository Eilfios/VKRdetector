# VKRdetector

# Распознавание анимационных персонажей Pokemon

Python-проект на PyTorch для ВКР: многоклассовая классификация изображений персонажей из датасета Hugging Face `tungdop2/pokemon`. Входное изображение: `128x128`, 3 канала. Целевая метка класса: поле `name`.

## Структура

```text
.
├── config.py
├── dataset.py
├── model.py
├── train.py
├── evaluate.py
├── infer.py
├── utils.py
├── requirements.txt
└── README.md
```

После запуска обучения появится папка `artifacts/`:

```text
artifacts/
├── checkpoints/best_model.pt
├── class_mapping.json
├── history.json
└── plots/
    ├── training_history.png
    └── confusion_matrix.png
```

## Архитектура модели

Модель `ResidualCNN` реализована без pretrained backbone. Она состоит из:

- `stem`: `Conv2d(3, 32, kernel_size=3, padding=1) + BatchNorm2d + ReLU`;
- 4 residual-стадий:
  - `stage1`: 32 канала, 2 блока;
  - `stage2`: 64 канала, 2 блока, downsampling;
  - `stage3`: 128 каналов, 2 блока, downsampling;
  - `stage4`: 256 каналов, 2 блока, downsampling;
- классификатора:
  - `AdaptiveAvgPool2d((1, 1))`;
  - `Flatten`;
  - `Linear(256 -> 128)`;
  - `ReLU`;
  - `Dropout(0.4)`;
  - `Linear(128 -> num_classes)`.

Residual-блок содержит две свертки `3x3`, BatchNorm, ReLU и shortcut connection. Если меняется число каналов или пространственный размер, используется projection shortcut через `1x1 Conv`.

## Установка

Рекомендуется использовать виртуальное окружение.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Для GPU-версии PyTorch при необходимости установите сборку под вашу версию CUDA по инструкции с сайта PyTorch.

## Обучение

```bash
python train.py
```

Скрипт:

- загружает датасет `tungdop2/pokemon` через `datasets`;
- использует поле `image` как вход и `name` как класс;
- делит данные на `train/val/test`;
- сохраняет `class_to_idx` и `idx_to_class` в `artifacts/class_mapping.json`;
- обучает модель с `CrossEntropyLoss`, `AdamW`, `ReduceLROnPlateau` и `EarlyStopping`;
- сохраняет лучшую модель по `val accuracy` в `artifacts/checkpoints/best_model.pt`;
- сохраняет историю обучения и график loss/accuracy.

Основные параметры находятся в `config.py`:

```python
image_size = 128
batch_size = 32
learning_rate = 1e-3
weight_decay = 1e-4
num_epochs = 40
random_seed = 42
num_workers = 4
```

## Оценка

```bash
python evaluate.py
```

Скрипт загружает лучшую модель, оценивает ее на test set и выводит:

- `test loss`;
- `test accuracy`;
- confusion matrix, сохраненную в `artifacts/plots/confusion_matrix.png`.

Если классов много, confusion matrix сохраняется без подписей классов, чтобы изображение оставалось читаемым.

## Инференс одной картинки

```bash
python infer.py path\to\image.jpg
```

Пример с другим количеством top-k:

```bash
python infer.py path\to\image.jpg --top-k 3
```

Скрипт выводит top-3 наиболее вероятных класса с вероятностями.

## Подготовка к GUI на PySide6

Файл `infer.py` содержит функции, которые удобно вызывать из GUI:

- `load_model_for_inference(...)` загружает модель, mapping классов и устройство;
- `predict_image(...)` принимает путь к изображению и возвращает список top-k предсказаний.

Это позволит позже встроить модель в PySide6-приложение без переписывания логики инференса.
## Final PySide6 desktop app

The final demo app combines:

- YOLOv8s detector: `artifacts/detection/yolov8s/checkpoints/best.pt`
- EfficientNet-B1 classifier: `artifacts/efficientnet_b1/checkpoints/best_model.pt`
- class mapping: `artifacts/efficientnet_b1/metrics/class_mapping.json`
- voice actor metadata: `app/metadata/voice_actors.json`

Run from the project root:

```powershell
.\env\Scripts\python.exe -m app.main
```

Workflow:

1. Click `Open Video`.
2. Play or pause the video inside the app.
3. Click `Detect / Recognize` on the current frame.
4. The app draws a bbox, shows top-3 predictions, confidence values, and voice actor metadata for the selected audio track.

Inference is intentionally not run on every frame. It runs only on the current frame when `Detect / Recognize` is pressed, which keeps the demo stable for VKR presentation.
