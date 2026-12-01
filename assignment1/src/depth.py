# 实验动机：只换层数（3 层、4 层），隐藏宽度、调度器、早停、种子全部保持默认不变，
# 用来验证「2 层是否已经饱和」。2 层的数字沿用主实验（plateau 调度那次）的结果，故这里只训 3/4 层。
# 若加深不再降误差，说明 72 步序列用 2 层容量就够——是真实饱和，而非没调够参数。
from datetime import datetime  # 打印时间戳，标记本次实验批次
from torch import cuda, manual_seed  # 固定 CPU/GPU 随机性
from data import JenaClimate  # 与主实验同一份数据与切分
from models import LSTMModel  # 只改 num_layers，其余结构参数走默认值
from trainer import Trainer  # 复用同一套训练/早停/评测流程，保证可比

if __name__ == "__main__":  # 直接运行才训练
    manual_seed(1031)  # CPU 侧种子
    cuda.manual_seed_all(1031)  # GPU 侧种子单独设
    print(f"学号 2024611031  模型深度消融（层数 2/3/4，其余全不变）  {datetime.now():%Y-%m-%d %H:%M}")  # 打印实验标识与开始时间
    data: JenaClimate = JenaClimate()  # 数据只建一次，两组共享，排除数据差异
    for layers in [3, 4]:  # 2 层结果已在主实验中取得，无需重跑
        model: LSTMModel = LSTMModel(num_layers=layers)  # 唯一变量：堆叠层数
        params: int = sum(p.numel() for p in model.parameters())  # 统计参数量，用来判断误差变化源于容量还是过拟合
        trainer: Trainer = Trainer(model, device="cuda", scheduler="plateau", checkpoint=f"data/checkpoint-{layers}L.pt")  # 调度器固定 plateau，检查点按层数区分
        trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30)  # 训练预算与主实验一致，层数是唯一改动
        trainer.load()  # 取 dev 最优权重
        maes: list[float] = [trainer.evaluate(data, "test", 100, 64) * float(data.std[data.target]) for _ in range(5)]  # 重复评 5 次取均值，抵消采样噪声，便于与 2 层同协议比较
        print(f"{layers}L 参数 {params}  test MAE:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))  # 同时报告参数量与 5 次结果，供报告表格引用
