from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  多步长预测扩展（未来 6/12/24h，95/5 混合配方）  {datetime.now():%Y-%m-%d %H:%M}")
    for horizon in [6, 12, 24]:
        data: JenaClimate = JenaClimate(horizon=horizon)
        trainer: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint=f"data/checkpoint-h{horizon}.pt")
        trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del", clean_ratio=0.95)
        trainer.load()
        maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
        print(f"未来 {horizon}h 模型 干净 test MAE:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
