from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  缺失数据训练（zero vs delete）  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    trainer: Trainer = Trainer(LSTMModel(input_size=16), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-zero.pt")
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="zero")
    trainer.load()
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="zero") * float(data.std[data.target]) for _ in range(5)]
    print("ZERO test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))

    trainer2: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-del.pt")
    trainer2.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="delete")
    trainer2.load()
    maes2: list[float] = [trainer2.evaluate(data, "test", 100, 64) * float(data.std[data.target]) for _ in range(5)]
    print("DELETE test:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4))
