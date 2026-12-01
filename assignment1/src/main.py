from datetime import datetime

from numpy import ndarray
from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"姓名：黄应辉  学号：2024611031  专业：计算机科学与技术  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    model: LSTMModel = LSTMModel()
    trainer: Trainer = Trainer(model, device="cuda", scheduler="plateau", checkpoint="data/checkpoint-mix95.pt")
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del", clean_ratio=0.95)
    trainer.load()
    std_t: ndarray = data.std
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64) * float(std_t[data.target]) for _ in range(5)]
    print("最终模型（95/5 混合训练）干净 test MAE:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4), "C")
    maes2: list[float] = [trainer.evaluate(data, "test", 100, 64, keep_min=12, mode="frag-del") * float(std_t[data.target]) for _ in range(5)]
    print("最终模型（95/5 混合训练）碎片缺 test MAE:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4), "C")
