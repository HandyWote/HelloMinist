from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  碎片缺失训练（方案A，总量对齐连续段）  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    trainer: Trainer = Trainer(LSTMModel(input_size=16), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-fragzero.pt")
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-zero")
    trainer.load()
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mode="frag-zero") * float(data.std[data.target]) for _ in range(5)]
    print("FRAG-ZERO test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))

    trainer2: Trainer = Trainer(LSTMModel(input_size=15), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-fragdel.pt")
    trainer2.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, keep_min=12, mode="frag-del")
    trainer2.load()
    maes2: list[float] = [trainer2.evaluate(data, "test", 100, 64, mode="frag-del") * float(data.std[data.target]) for _ in range(5)]
    print("FRAG-DEL test:", [round(m, 4) for m in maes2], "均值", round(sum(maes2) / 5, 4))
