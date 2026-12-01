# 时间戳仅供启动横幅使用
from datetime import datetime

# CPU/GPU 随机源各固定一次，碎片位置的抽样才能复现
from torch import cuda, manual_seed

# sample() 按 mode 在窗口内随机挑点制造碎片缺口
from data import JenaClimate
# 置零方案 16 维（多一路掩码），删除方案 15 维
from models import LSTMModel
# 训练器把 mode/keep_min 传给采样器，并负责 dev 早停
from trainer import Trainer

# 仅直接运行时才训练
if __name__ == "__main__":
    # 固定种子：哪些时刻被丢掉的随机过程需要可复现
    manual_seed(1031)
    # GPU 侧固定，保证两条腿的初始权重与丢点位置序列同源
    cuda.manual_seed_all(1031)
    # 横幅写清采用的是方案 A（碎片缺口总量对齐连续段），便于结果归档
    print(f"学号 2024611031  碎片缺失训练（方案A，总量对齐连续段）  {datetime.now():%Y-%m-%d %H:%M}")
    # 与 missing.py 共用同一份数据划分，两组实验的基线落在同一尺度上
    data: JenaClimate = JenaClimate()
    # 置零 + 掩码的表示，输入 16 维；checkpoint 独立命名，不与连续缺失实验混存
    trainer: Trainer = Trainer(LSTMModel(input_size=16), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-fragzero.pt")
    # 碎片缺失对应真实丢包：缺口不是一整段，而是散布在窗口里的若干随机时刻；
    # 方案 A 让碎片缺口的总点数与连续段实验的缺口长度取同一分布（0~72-keep_min），
    # 这样"碎片 vs 连续"的差异只来自缺口形状，而不是缺了多少数据
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-zero")
    # 取 dev 最优权重再测试，避免用最后一轮参数
    trainer.load()
    # 评估未传 keep_min（默认 0），碎片缺口不会被造出来，这一行给的是干净测试集精度；
    # mode 沿用 frag-zero 只为走同一条采样实现；乘 target 标准差还原摄氏度，重复 5 次降噪
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="frag-zero") * float(data.std[data.target]) for _ in range(5)]
    # 单值与均值并排打印，方便和下一行以及连续缺失的结果对照
    print("FRAG-ZERO test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))

    # 删除式表示：直接把碎片时刻剔除，序列变短，无需掩码通道，所以输入维度为 15；
    # 位置通道仍按真实小时偏移给出，"哪些点被丢"这一信息没有丢
    trainer2: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-fragdel.pt")
    # 除缺失表示外超参与上一段一致，且缺口总量同样由 keep_min 对齐，两组结果才可比
    trainer2.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del")
    # 同样载入该实验自己的最优权重
    trainer2.load()
    # 评估同样不挖缺口，两行之差来自训练时的缺失表示，而不是测试集难度
    maes2: list[float] = [trainer2.evaluate(data, "test", 100, 64, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
    # 与 FRAG-ZERO 行同格式，两种表示可直接比较
    print("FRAG-DEL test:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4))
