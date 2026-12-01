from datetime import datetime  # 只为了打印运行时间，形成作业要求的截图凭证

from numpy import ndarray  # 类型标注用
from torch import cuda, manual_seed  # 固定 CPU 与 GPU 两侧随机种子，保证 5 次评估的采样可复现

from data import JenaClimate  # 数据封装：负责分片、标准化和缺失片段增强
from models import LSTMModel  # 待训练的 LSTM 回归模型
from trainer import Trainer  # 训练循环、评估、存档逻辑都在这里

if __name__ == "__main__":  # 只在直接运行时执行，import 时不触发训练
    manual_seed(1031)  # 固定 CPU 侧种子，权重初始化和 numpy 采样都会受其影响
    cuda.manual_seed_all(1031)  # 固定所有 GPU 的种子，避免 cuda 初始化时的随机差异
    print(f"姓名：黄应辉  学号：2024611031  专业：计算机科学与技术  {datetime.now():%Y-%m-%d %H:%M}")  # 作业要求首行打印姓名学号专业和日期，作为本人运行的截图凭证
    data: JenaClimate = JenaClimate()  # 读数据、按 7:1:2 切 train/dev/test、用 train 统计量做标准化
    model: LSTMModel = LSTMModel()  # 每次运行都新建模型，保证从零开始而不是接着旧权重跑
    trainer: Trainer = Trainer(model, device="cuda", scheduler="plateau", checkpoint="data/checkpoint-mix95.pt")  # 用 GPU 训练，plateau 调度更贴合"看 dev 是否还降"的早停逻辑
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del", clean_ratio=0.95)  # 95/5 混合配方：95% 样本保持完整、5% 随机删片段，既学会干净序列又学会缺失序列，避免只在一种分布上过拟合
    trainer.load()  # fit 内部只在 dev 变好时存盘，这里取回的是最优权重而不是最后一轮
    std_t: ndarray = data.std  # 标准化用的标准差数组，评估结果要靠它还原成摄氏度
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64) * float(std_t[data.target]) for _ in range(5)]  # 重复 5 次是因为 evaluate 每个 batch 都重新随机采样，单次结果有波动，多次取均值才可信
    print("最终模型（95/5 混合训练）干净 test MAE:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4), "C")  # 干净测试集：衡量模型在完整序列上的正常精度
    maes2: list[float] = [trainer.evaluate(data, "test", 100, 64, keep_min=12, mode="frag-del") * float(std_t[data.target]) for _ in range(5)]  # 同样重复 5 次并还原成摄氏度，衡量抗缺失能力
    print("最终模型（95/5 混合训练）碎片缺 test MAE:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4), "C")  # 碎片缺失:至少保留 12 步、随机删掉一些时刻，与训练时的 5% 脏数据分布一致
