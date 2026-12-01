# 实验动机：把预测目标从未来 1 小时换成未来 h 小时（h = 6/12/24），输入窗口仍是 72 小时，
# 训练配方原样沿用 95/5 混合缺失（keep_min=12、frag-del、clean_ratio=0.95），一行不改；
# 这样不同 horizon 之间的差异只来自预测难度本身，而不是训练策略变了。
# JenaClimate(horizon=h) 只挪动答案位置，因此每个 h 都要单独训一个模型、单独存检查点。
from datetime import datetime  # 打印时间戳，标记本次实验批次
from torch import cuda, manual_seed  # 固定 CPU/GPU 随机性
from data import JenaClimate  # 通过 horizon 参数把标签前移 h 小时
from models import LSTMModel  # 结构不变，只是把输入通道数显式写出
from trainer import Trainer  # 沿用同一训练循环与早停

if __name__ == "__main__":  # 直接运行才训练
    manual_seed(1031)  # CPU 侧种子
    cuda.manual_seed_all(1031)  # GPU 侧种子单独设
    print(f"学号 2024611031  多步长预测扩展（未来 6/12/24h，95/5 混合配方）  {datetime.now():%Y-%m-%d %H:%M}")  # 打印实验标识与开始时间
    for horizon in [6, 12, 24]:  # 三个预测跨度各训一个模型，互不共享权重
        data: JenaClimate = JenaClimate(horizon=horizon)  # 换目标：答案下标变为 starts+window+horizon-1
        trainer: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint=f"data/checkpoint-h{horizon}.pt")  # 15 = 14 个气象量 + 1 个时间偏移；检查点按 h 分开
        trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del", clean_ratio=0.95)  # 95/5 配方照搬：95% 干净样本 + 5% 碎片缺失样本
        trainer.load()  # 取 dev 最优权重
        maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]  # keep_min 默认 0 即不挖缺口，评的是干净场景；5 次取均值抗噪声
        print(f"未来 {horizon}h 模型 干净 test MAE:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))  # 与 1h 主模型和朴素基线横向对比
