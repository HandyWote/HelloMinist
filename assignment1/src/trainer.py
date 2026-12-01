from math import inf
from pathlib import Path

from numpy import ndarray
from torch import Tensor, from_numpy, load, no_grad, save, tensor
from torch.nn import Module, MSELoss
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from data import JenaClimate


class Trainer:
    def __init__(
        self,
        model: Module,
        device: str = "cpu",
        lr: float = 1e-3,
        scheduler: str = "none",
        checkpoint: str = "checkpoint.pt",
    ) -> None:
        self.device: str = device
        self.model: Module = model.to(device)
        self.loss_fn: MSELoss = MSELoss()
        self.optimizer: Optimizer = Adam(model.parameters(), lr=lr)
        self.scheduler: ReduceLROnPlateau | CosineAnnealingLR | None = None
        if scheduler == "plateau":
            self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min", factor=0.5, patience=5)
        elif scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100, eta_min=1e-5)
        self.checkpoint: Path = Path(checkpoint)
        self.best: float = inf

    def train_step(self, x: ndarray, y: ndarray) -> float:
        self.model.train()
        inputs: Tensor = from_numpy(x).to(self.device)
        labels: Tensor = from_numpy(y).to(self.device)
        loss: Tensor = self.loss_fn(self.model(inputs).squeeze(-1), labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def evaluate(
        self,
        data: JenaClimate,
        split: str,
        batches: int,
        batch_size: int,
        window: int | None = None,
        keep_min: int = 0,
        mode: str = "clean",
    ) -> float:
        self.model.eval()
        total: float = 0.0
        with no_grad():
            for _ in range(batches):
                x, y = data.sample(split, batch_size, window, keep_min, mode)
                inputs: Tensor = from_numpy(x).to(self.device)
                labels: Tensor = from_numpy(y).to(self.device)
                total += (self.model(inputs).squeeze(-1) - labels).abs().mean().item()
        return total / batches

    def save(self) -> None:
        save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "best": self.best,
            },
            self.checkpoint,
        )

    def load(self) -> None:
        state: dict = load(self.checkpoint, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler and state["scheduler"]:
            self.scheduler.load_state_dict(state["scheduler"])
        self.best = state["best"]

    def fit(
        self,
        data: JenaClimate,
        epochs: int = 20,
        steps: int = 100,
        batch_size: int = 64,
        eval_batches: int = 20,
        patience: int = 10,
        window_start: int | None = None,
        window_end: int | None = None,
        anneal_epochs: int = 50,
        keep_min: int = 0,
        mode: str = "clean",
        clean_ratio: float = 0.0,
    ) -> None:
        scale: float = float(data.std[data.target])
        stale: int = 0
        for epoch in range(epochs):
            if window_start and window_end and window_start > window_end:
                lo: int = window_start - (window_start - window_end) * min(epoch, anneal_epochs) // anneal_epochs
                windows = data.rngs["train"].integers(lo, window_start + 1, size=steps)
            else:
                windows = [data.window] * steps
            losses: list[float] = [
                self.train_step(*data.sample("train", batch_size, int(w), keep_min, mode, clean_ratio)) for w in windows
            ]
            dev: float = self.evaluate(data, "dev", eval_batches, batch_size, keep_min=keep_min, mode=mode)
            lr_now: float = self.optimizer.param_groups[0]["lr"]
            if self.scheduler:
                if isinstance(self.scheduler, CosineAnnealingLR):
                    self.scheduler.step()
                else:
                    self.scheduler.step(dev)
            if dev < self.best:
                self.best = dev
                self.save()
                stale = 0
            else:
                stale += 1
            print(
                f"epoch {epoch + 1} train {sum(losses) / steps:.4f} dev {dev * scale:.3f} C "
                f"best {self.best * scale:.3f} C lr {lr_now:.2e}"
            )
            if stale >= patience:
                print(f"早停：连续 {patience} 轮 dev 无改善")
                break
