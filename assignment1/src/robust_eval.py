from datetime import datetime

from torch import cuda, manual_seed

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

ROWS: list[tuple[str, str, int]] = [
    ("普通", "data/checkpoint.pt", 15),
    ("连续zero", "data/checkpoint-zero.pt", 16),
    ("连续del", "data/checkpoint-del.pt", 15),
    ("碎片zero", "data/checkpoint-fragzero.pt", 16),
    ("碎片del", "data/checkpoint-fragdel.pt", 15),
]
SCENARIOS: list[tuple[str, int, str]] = [
    ("干净", 0, "clean"),
    ("碎片缺", 12, "frag"),
    ("连续缺", 12, "seg"),
]
REPS: int = 5


def mode_for(channel: int, kind: str) -> str:
    if kind == "clean":
        return "zero" if channel == 16 else "clean"
    if kind == "frag":
        return "frag-zero" if channel == 16 else "frag-del"
    return "zero" if channel == 16 else "delete"


if __name__ == "__main__":
    print(f"学号 2024611031  缺失鲁棒总评测（每格 5 次重复，每次重复重置种子 1031 配对比较）  {datetime.now():%Y-%m-%d %H:%M}")
    print(f"{'模型':<9} " + " ".join(f"{s[0]:>8}" for s in SCENARIOS))
    for name, ck, ch in ROWS:
        line: list[str] = []
        for _, keep_min, kind in SCENARIOS:
            maes: list[float] = []
            for _ in range(REPS):
                manual_seed(1031)
                cuda.manual_seed_all(1031)
                data: JenaClimate = JenaClimate()
                trainer: Trainer = Trainer(LSTMModel(input_size=ch), device="cuda", checkpoint=ck)
                trainer.load()
                maes.append(trainer.evaluate(data, "test", 100, 64, keep_min=keep_min, mode=mode_for(ch, kind)) * float(data.std[data.target]))
            line.append(f"{sum(maes) / REPS:.3f}")
        print(f"{name:<9} " + " ".join(f"{v:>8}" for v in line))
