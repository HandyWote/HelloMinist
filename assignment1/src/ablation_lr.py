# 实验动机：单变量对照——模型结构、数据、早停、种子全部不动，只切换学习率策略，
# 组成「固定 lr / Cosine / Plateau」三组。固定 lr 那组的数字已由早停版本的实验得到，
# 所以这里只补训两个调度器，三组的差值就只反映调度器本身的影响。
# 原理：lr 大时下山快，逼近谷底时步长太大会在坑壁来回跳；把 lr 降下来才能滚进更低的凹槽。
from datetime import datetime  # 仅在启动时打印时间戳，便于记录实验批次
from torch import cuda, manual_seed  # 固定 CPU/GPU 两侧随机性，保证三组对照可复现
from data import JenaClimate  # 三组共用同一份数据与切分
from models import LSTMModel  # 三组用同一个模型结构，层数与宽度都不改
from trainer import Trainer  # 调度器与早停逻辑都在 Trainer 内，通过 scheduler 参数切换

if __name__ == "__main__":  # 直接运行才训练，避免被 import 时误触发长时间任务
    manual_seed(1031)  # CPU 侧种子取学号后四位
    cuda.manual_seed_all(1031)  # GPU 侧要单独设，否则 cuDNN 初始化不可复现
    print(f"学号 2024611031  lr调度消融  {datetime.now():%Y-%m-%d %H:%M}")  # 打印实验标识与开始时间
    data: JenaClimate = JenaClimate()  # 只构造一次，两组共享同一份 train/dev/test
    for kind in ["plateau", "cosine"]:  # 固定 lr 组已有结果，这里只补两种调度器
        trainer: Trainer = Trainer(LSTMModel(), device="cuda", scheduler=kind, checkpoint=f"data/checkpoint-{kind}.pt")  # 检查点按调度器命名，避免三组互相覆盖
        trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30)  # 训练预算与主实验完全一致，何时停由 dev 早停决定
        trainer.load()  # 回读 dev 最优权重，而不是用最后（可能已过拟合）的权重评测
        mae: float = trainer.evaluate(data, "test", 100, 64) * float(data.std[data.target])  # 标准化误差乘回标准差，换成摄氏度
        print(kind, "test MAE", round(mae, 4), "C")  # 与固定 lr 组的数字并列比较，看调度到底有没有用
