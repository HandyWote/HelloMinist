from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  动态窗口课程训练  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    trainer: Trainer = Trainer(LSTMModel(), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-dynwin.pt")
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, window_start=72, window_end=12)
    trainer.load()
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64) * float(data.std[data.target]) for _ in range(5)]
    print("DYNWIN test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
