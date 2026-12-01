from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  lr调度消融  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    for kind in ["plateau", "cosine"]:
        trainer: Trainer = Trainer(LSTMModel(), device="cuda", scheduler=kind, checkpoint=f"data/checkpoint-{kind}.pt")
        trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30)
        trainer.load()
        mae: float = trainer.evaluate(data, "test", 100, 64) * float(data.std[data.target])
        print(kind, "test MAE", round(mae, 4), "C")
