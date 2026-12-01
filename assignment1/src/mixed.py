from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  混合缺失训练（95% 干净 + 5% 碎片缺口）  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    trainer: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-mix95.pt")
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del", clean_ratio=0.95)
    trainer.load()
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
    print("MIX95 干净:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
    maes2: list[float] = [trainer.evaluate(data, "test", 100, 64, keep_min=12, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
    print("MIX95 碎片缺:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4))
    maes3: list[float] = [trainer.evaluate(data, "test", 100, 64, keep_min=12, mode="delete") * float(data.std[data.target]) for _ in range(5)]
    print("MIX95 连续缺:", [round(m, 4) for m in maes3], "均值", round(sum(maes3) / 5, 4))
