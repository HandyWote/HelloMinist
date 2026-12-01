# 智能系统作业 1 —— 任务 C2：基于 LSTM 的 Jena Climate 气温预测

姓名：黄应辉　学号：2024611031　专业：计算机科学与技术

用过去 72 小时（可动态缩短到 12h）的 15 个气象量，预测未来 1 小时气温（并扩展到 6/12/24h）。
PyTorch 手写训练循环，随机种子固定 1031（学号后四位）。

## 环境

- Python 3.12；依赖见 `requirements.txt`：`pip install -r requirements.txt`
- 测试环境：AMD RX 6750 GRE（ROCm 7.1）+ PyTorch 2.13.0+rocm7.1；CPU 也能跑，只是慢
- 数据首次运行时自动下载到 `./data/`（约 13MB），无需手动准备

## 复现步骤（在 `assignment1/` 目录下）

```bash
# 1. 主实验：训练最终模型（95/5 混合缺失训练），输出干净/碎片缺双场景 test MAE
#    GPU 约 3 分钟，对应报告「评估与达标」节
HSA_OVERRIDE_GFX_VERSION=10.3.0 uv run --no-project python src/main.py
#    （无 uv 则直接：python src/main.py；NVIDIA 卡去掉 HSA_OVERRIDE 前缀）

# 2. 朴素基线：持续预测 MAE，对应报告「任务与数据集」节（几秒）
python src/baseline.py

# 3. 多步长扩展：未来 6/12/24h 各训一个模型，对应报告「版本 6」（GPU 约 8 分钟）
HSA_OVERRIDE_GFX_VERSION=10.3.0 uv run --no-project python src/multistep.py
```

其余对比实验（每个脚本对应报告一章，全部种子 1031）：
`src/ablation_lr.py` 学习率调度、`src/depth.py` 深度消融、`src/dynwin.py` 动态窗口、
`src/missing.py` 连续段缺失、`src/fragile.py` 碎片缺失、`src/mixed.py` 混合比例权衡、
`src/robust_eval.py` 配对评测矩阵、`src/tsne_vis.py` t-SNE 可视化、`python src/data.py` 数据自检。

## 结果概要

| 场景 | test MAE (℃) |
|---|---|
| 干净数据（1h） | **0.478**（基线 0.749，降 36%） |
| 未来 6h / 12h / 24h | 1.427 / 1.960 / 2.198（全部赢基线） |
| 碎片缺失 20% | 1.04（普通模型 1.17+） |

最终权重训练后保存在 `data/checkpoint-mix95.pt`。
