# 只有启动横幅用得上时间戳，不参与训练逻辑
from datetime import datetime

# 两种随机源各固定一次：CPU 用 manual_seed，GPU 用 cuda.manual_seed_all
from torch import cuda, manual_seed

# sample() 的 mode/keep_min 决定缺失段怎么造，数据集同时提供划分与标准化
from data import JenaClimate
# 输入维度随缺失表示变化：置零表示 16 维（14 气象 + 1 位置 + 1 掩码），删除表示 15 维
from models import LSTMModel
# 训练器把 mode/keep_min 透传给采样，训练与 dev 走同一种缺失表示
from trainer import Trainer

# 守卫：仅直接运行时训练，import 本文件不产生副作用
if __name__ == "__main__":
    # 固定种子，让两种缺失表示抽到相同的窗口起点，对照只差缺失构造方式
    manual_seed(1031)
    # GPU 侧同样固定，否则两个模型的初始权重不同会污染对照结论
    cuda.manual_seed_all(1031)
    # 横幅标明对照实验名（zero vs delete），输出留档时可直接对应表格行
    print(f"学号 2024611031  缺失数据训练（zero vs delete）  {datetime.now():%Y-%m-%d %H:%M}")
    # 两条腿共用同一份数据：划分与标准化统计量一致，比较才成立
    data: JenaClimate = JenaClimate()
    # 表示一（置零 + 掩码）：序列长度保持不变，缺失位置补一路掩码通道告诉模型哪些点不可信，
    # 代价是输入维度多一路，因此这里是 input_size=16
    trainer: Trainer = Trainer(LSTMModel(input_size=16), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-zero.pt")
    # keep_min=12 把连续缺失段压在 60 小时以内（72-12），窗口里至少留 12 个有效观测，任务仍有解；
    # mode="zero" 让整条训练流水线按置零方式造缺失
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="zero")
    # 载入 dev 最优权重再评估，避免用最后一代可能过拟合的参数
    trainer.load()
    # 评估未传 keep_min（默认 0），采样器不会挖缺口，这一行量的是干净测试集上的精度；
    # mode 仍与训练对齐，让两条腿走同一条采样实现；乘 target 标准差还原摄氏度，重复 5 次降噪
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="zero") * float(data.std[data.target]) for _ in range(5)]
    # 单值与均值一起打印，便于判断两组之差是否大于抽样波动
    print("ZERO test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))

    # 表示二（删除变长序列）：缺失段整段拿掉，序列变短，不需要掩码通道，输入维度少一路为 15；
    # 位置通道按"距窗口起点的小时数"重新计算，被删掉的那段时间仍然算在内，
    # 模型因此不会把剩下的点误当成逐小时相邻——这就是删除后仍要保留真实位置号的原因
    trainer2: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-del.pt")
    # 除缺失表示外所有超参与上面完全相同，两行结果之差才能归因到"置零 vs 删除"
    trainer2.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="delete")
    # 同样取该实验自己的 dev 最优权重
    trainer2.load()
    # 评估这里既没传 mode 也没传 keep_min，走默认干净样本（完整 72h、无缺口），
    # 因此两行结果的差别只来自训练时所用的缺失表示
    maes2: list[float] = [trainer2.evaluate(data, "test", 100, 64) * float(data.std[data.target]) for _ in range(5)]
    # 输出格式与 ZERO 行对齐，两组均值可以直接并排比较
    print("DELETE test:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4))
