from torch import Tensor, nn


class LSTMModel(nn.Module):
    @classmethod
    def hyperparams(cls) -> dict[str, int]:
        return {"input_size": 14, "hidden_size": 64, "num_layers": 2, "output_size": 1}

    def __init__(self, **kwargs: int) -> None:
        super().__init__()
        config: dict[str, int] = self.hyperparams() | kwargs
        self.lstm: nn.LSTM = nn.LSTM(
            input_size=config["input_size"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            batch_first=True,
        )
        self.head: nn.Linear = nn.Linear(config["hidden_size"], config["output_size"])

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])
