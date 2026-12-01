from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  模型深度消融（层数 2/3/4，其余全不变）  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    for layers in [3, 4]:
        model: LSTMModel = LSTMModel(num_layers=layers)
        params: int = sum(p.numel() for p in model.parameters())
        trainer: Trainer = Trainer(model, device="cuda", scheduler="plateau", checkpoint=f"data/checkpoint-{layers}L.pt")
        trainer.fit(data, epochs=200, steps=100, batch_size=64, eval_batches=20, patience=30)
        trainer.load()
        maes: list[float] = [trainer.evaluate(data, "test", 100, 64) * float(data.std[data.target]) for _ in range(5)]
        print(f"{layers}L 参数 {params}  test MAE:", [round(m, 4) for m in maes], "均值", round(sum(maes) / 5, 4))
