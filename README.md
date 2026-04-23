# Sign Language Recognition Project Structure

## Cấu trúc dự án

```
.
│   .env
│   README.md
│   requirements.txt
│
├───.vscode
│       settings.json
│
├───configs
│   │   config.yaml
│   │   data.yaml
│   │
│   └───model
│           baseline.yaml
│           complete.yaml
│
├───data
│   ├───processed
│   └───raw
├───experiments
├───notebooks
│       ablation_results.ipynb
│       eda.ipynb
│
├───scripts
│       evaluate.py
│       predict.py
│       train.py
│
├───src
│   ├───data
│   │       dataloader.py
│   │       dataset.py
│   │       transforms.py
│   │
│   ├───engine
│   │       evaluator.py
│   │       loss.py
│   │       trainer.py
│   │
│   ├───features
│   │       mediapipe_landmarks.py
│   │
│   ├───inference
│   │       predict.py
│   │       webcam_demo.py
│   │
│   ├───models
│   │       baseline_cnn.py
│   │       complete_model.py
│   │       simple_cnn.py
│   │
│   └───utils
│           logger.py
│           metrics.py
│           seed.py
│           visualize.py
│
└───tests
        test_dataset.py
        test_landmarks.py
        test_model.py
```

### Mô tả chi tiết

- **.env**: File cấu hình biến môi trường (ví dụ: API keys, paths).
- **.vscode/settings.json**: Cấu hình cho VS Code (extensions, settings).
- **configs/**: Chứa các file YAML cấu hình cho mô hình, dữ liệu và hyperparameters.
  - `config.yaml`: Cấu hình tổng quát.
  - `data.yaml`: Cấu hình dữ liệu.
  - `model/`: Cấu hình cho các mô hình cụ thể (baseline, complete).
- **data/**: Thư mục chứa dữ liệu.
  - `raw/`: Dữ liệu thô, chưa xử lý.
  - `processed/`: Dữ liệu đã được tiền xử lý.
- **experiments/**: Thư mục lưu trữ kết quả các thí nghiệm (logs, checkpoints tạm thời).
- **notebooks/**: Jupyter notebooks cho phân tích dữ liệu và thử nghiệm.
  - `eda.ipynb`: Exploratory Data Analysis.
  - `ablation_results.ipynb`: Kết quả ablation studies.
- **scripts/**: Scripts Python để chạy các tác vụ chính.
  - `train.py`: Script huấn luyện mô hình.
  - `evaluate.py`: Script đánh giá mô hình.
  - `predict.py`: Script dự đoán trên dữ liệu mới.
- **src/**: Source code chính của dự án.
  - `data/`: Xử lý dữ liệu (dataset, dataloader, transforms).
  - `engine/`: Logic huấn luyện và đánh giá (trainer, evaluator, loss functions).
  - `features/`: Trích xuất đặc trưng (MediaPipe landmarks).
  - `inference/`: Dự đoán và demo (webcam demo).
  - `models/`: Định nghĩa các kiến trúc mô hình CNN.
  - `utils/`: Các tiện ích (logging, metrics, visualization, seeding).
- **tests/**: Unit tests cho các module.
  - `test_dataset.py`: Test dataset loading.
  - `test_landmarks.py`: Test landmark extraction.
  - `test_model.py`: Test model architectures.

```

```bash
# Huấn luyện
python train.py

# Đánh giá
python evaluate.py
```

## Kết quả

| Model                          | Dataset | Validation Accuracy |
|-------------------------------|---------|-------------------|
| Simple CNN                     | Small   | 98.14%            |
| Baseline CNN                   | Small   | 99.34%            |
| Baseline + Augmentation        | Small   | 96.40%            |
| Complete Model (+ Landmarks)   | Small   | 96.50%            |
| Simple CNN                     | Large   | 57.45%            |
| Baseline CNN                   | Large   | 98.25%            |
| Baseline + Augmentation        | Large   | 98.93%            |
| Complete Model (+ Landmarks)   | Large   | 96.60%            |

**Test accuracy (final model): 96.42%**