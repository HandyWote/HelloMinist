# 时间戳仅供启动横幅使用
from datetime import datetime

# CPU/GPU 随机源各固定一次，"本轮是否算干净批次"要可复现
from torch import cuda, manual_seed

# sample() 里 clean_ratio 决定整批样本是否跳过缺失构造
from data import JenaClimate
# 用 frag-del 表示：缺口被删掉、序列变短，因此输入 15 维（14 特征 + 1 位置）
from models import LSTMModel
# 训练器透传 mode/clean_ratio，后面的评估再分别切到干净/碎片/连续三种条件
from trainer import Trainer

# 仅直接运行时才训练
if __name__ == "__main__":
    # 固定种子，使干净批次与缺口批次的抽样比例可以稳定复现
    manual_seed(1031)
    # GPU 侧固定，减少与设计无关的波动
    cuda.manual_seed_all(1031)
    # 横幅点明混合比例，归档输出时不必再翻脚本参数
    print(f"学号 2024611031  混合缺失训练（95% 干净 + 5% 碎片缺口）  {datetime.now():%Y-%m-%d %H:%M}")
    # 与其他缺失实验共用同一数据划分，三条评估结果才能横向比较
    data: JenaClimate = JenaClimate()
    # 只训练一个模型：混合训练的目的就是一份权重同时应付干净与缺口输入
    trainer: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-mix95.pt")
    # clean_ratio=0.95：真实数据里绝大多数窗口本来就是干净的，
    # 如果全部用缺口样本训练，干净数据上的精度会被无谓牺牲；
    # 只让约 5% 的批次带碎片缺口，模型见过丢包但不为它改变整体拟合；
    # 缺口按 frag-del 方式删点，训练分布里才会出现变长序列这一形态
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del", clean_ratio=0.95)
    # 载入 dev 最优权重；fit 里的 dev 评估只传 keep_min=12 与 mode=frag-del，
    # 没有 clean_ratio 可传，所以早停依据的是全缺口口径而不是 95% 混合口径
    trainer.load()
    # 评估点一：keep_min 取默认 0，采样器不挖缺口，得到干净样本，检验混合训练有没有拖累干净精度
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
    # 打印干净条件下的单次值与均值，作为权衡曲线的干净端
    print("MIX95 干净:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
    # 评估点二：碎片缺口（frag-del + keep_min=12），检验丢包场景下的鲁棒性
    maes2: list[float] = [trainer.evaluate(data, "test", 100, 64, keep_min=12, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
    # 打印碎片缺口条件下的结果，作为曲线中点
    print("MIX95 碎片缺:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4))
    # 评估点三：连续缺失（delete + keep_min=12），检验混合训练能否迁移到另一种缺口形态
    maes3: list[float] = [trainer.evaluate(data, "test", 100, 64, keep_min=12, mode="delete") * float(data.std[data.target]) for _ in range(5)]
    # 三点连起来就是"干净精度 vs 缺口鲁棒性"的权衡曲线，这一行给曲线的另一端
    print("MIX95 连续缺:", [round(m, 4) for m in maes3], "均值", round(sum(maes3) / 5, 4))
