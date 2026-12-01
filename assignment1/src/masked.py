from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  随机缺口掩码训练  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    trainer: Trainer = Trainer(LSTMModel(input_size=16), device="cuda", scheduler="plateau", checkpoint="data/checkpoint-mask.pt")
    trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30, mask_ratio=0.5, mask_channel=True)
    trainer.load()
    maes: list[float] = [trainer.evaluate(data, "test", 100, 64, mask_channel=True) * float(data.std[data.target]) for _ in range(5)]
    print("MASK test:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
