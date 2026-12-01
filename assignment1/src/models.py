from typing import override

from torch import Tensor
from torch.nn import LSTM, Linear, Module


class LSTMModel(Module):
    def __init__(
        self,
        input_size: int = 15,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.lstm: LSTM = LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head: Linear = Linear(hidden_size, output_size)

    @override
    def forward(self, x: Tensor, return_hidden: bool = False) -> Tensor:
        out: Tensor
        _: Tensor
        out, _ = self.lstm(x)
        hidden_all = out[:, -1, :]
        if return_hidden:
            return hidden_all
        return self.head(hidden_all)
