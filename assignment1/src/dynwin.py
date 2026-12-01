# 只要启动横幅上的时间戳，不引入其他与训练相关的依赖
from datetime import datetime

# manual_seed 固定 CPU 侧随机源；cuda.manual_seed_all 固定 GPU 侧随机源
from torch import cuda, manual_seed

# 数据封装：负责 7:2:1 划分、按小时重采样与窗口抽样
from data import JenaClimate
# 模型输入维度跟着特征通道走：14 个气象特征 + 1 个位置通道
from models import LSTMModel
# 训练器统一管理训练循环、dev 早停、学习率调度与断点存取
from trainer import Trainer

# 仅直接运行时才训练，被 import 时不应产生训练副作用
if __name__ == "__main__":
    # 固定种子，使课程窗口的随机抽样在下次运行时可以复现
    manual_seed(1031)
    # GPU 随机源单独固定，否则每轮初始权重会有抖动
    cuda.manual_seed_all(1031)
    # 横幅带学号与实验名，终端输出归档时能直接对应到哪组结果
    print(f"学号 2024611031  动态窗口课程训练  {datetime.now():%Y-%m-%d %H:%M}")
    # 数据集只构造一次：标准化统计量必须固定，否则训练与评估的尺度不一致
    data: JenaClimate = JenaClimate()
    # checkpoint 后缀区分实验，避免不同实验互相覆盖各自的最优权重
    trainer: Trainer = Trainer(LSTMModel(), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-dynwin.pt")
    # 课程式动态窗口：每轮训练从 [下限, 72] 里均匀抽一个长度，只用这段训练；
    # 下限由 window_start=72 起在 anneal_epochs=50 轮内线性退火到 window_end=12，
    # 于是早期只练 72h，后期逐渐混入短至 12h 的窗口，让模型不依赖固定的上下文长度。
    # dev 评估始终用默认的 72h 窗口（evaluate 不传 window），各轮与各实验的指标才可比。
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, window_start=72, window_end=12)
    # 重新载入 dev 最优权重：最后一轮未必最好，早停也可能停在次优状态
    trainer.load()
    # 测试统一用 72h 干净窗口（不传 window/mode），把窗口长度这一变量从评估里剥离；
    # 乘 target 标准差把标准化 MAE 还原成摄氏度，重复 5 次以压低抽样噪声
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64) * float(data.std[data.target]) for _ in range(5)]
    # 同时打印 5 次单值与均值，单值波动大时说明这个均值不可信
    print("DYNWIN test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
