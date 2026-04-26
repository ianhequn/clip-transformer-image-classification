# CLIP MLP vs Transformer Image Classification

图像分类对比实验：使用 CLIP 特征 + MLP 与自定义 Transformer 分类器进行对比，记录训练代码、实验报告和结果曲线。

## Highlights

- CLIP feature based classifier
- Transformer image classifier
- Dataset loading utilities
- Accuracy/loss curves and confusion matrices
- Experiment report included in `report.md`

## Results

- CLIP + MLP best test accuracy: 98.47%
- Transformer best test accuracy: 82.10% in the recorded run

## Project Structure

- `src/clip_train.py`: CLIP + MLP training script
- `src/transformer_train.py`: Transformer training script
- `src/dataset.py`: dataset utilities
- `outputs/figures/`: result figures
- `report.md`: experiment report

## Run

```bash
pip install -r requirements.txt
python src/clip_train.py
python src/transformer_train.py
```

Large datasets and checkpoint files are not included in this repository.
