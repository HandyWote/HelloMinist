from pathlib import Path
from http.client import HTTPMessage
from urllib.request import urlretrieve
from zipfile import ZipFile

from numpy import arange, concatenate, float32, ndarray, ones, setdiff1d, stack
from typing import cast
from numpy.random import Generator, default_rng
from pandas import DataFrame, Series, read_csv, to_datetime

DATA_URL: str = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
SEED: int = 1031


class JenaClimate:
    def __init__(self, data_dir: str = "data", window: int = 72, horizon: int = 1) -> None:
        self.data_dir: Path = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.zip_path: Path = self.data_dir / "jena_climate_2009_2016.csv.zip"
        self.csv_path: Path = self.data_dir / "jena_climate_2009_2016.csv"
        if not self.csv_path.exists():
            try:
                _: tuple[str, HTTPMessage] = urlretrieve(DATA_URL, self.zip_path)
                with ZipFile(self.zip_path) as archive:
                    archive.extractall(self.data_dir)
            finally:
                self.zip_path.unlink(missing_ok=True)
        self.df: DataFrame = read_csv(self.csv_path)
        self.df = self.df.iloc[::6].reset_index(drop=True)
        self.df = self.df[self.df["wv (m/s)"] != -9999.0].reset_index(drop=True)
        stamps: Series = to_datetime(self.df["Date Time"], format="%d.%m.%Y %H:%M:%S")
        td: Series = stamps - stamps.iloc[0]
        seconds: Series = td.dt.total_seconds()
        hours: ndarray = cast(ndarray, seconds.to_numpy(dtype=float32)) / 3600.0
        self.feature_names: list[str] = [name for name in self.df.columns if name != "Date Time"]
        self.target: int = self.feature_names.index("T (degC)")
        raw: ndarray = self.df[self.feature_names].to_numpy(dtype=float32)
        self.window: int = window
        self.horizon: int = horizon
        count: int = len(raw)
        self.bounds: dict[str, tuple[int, int]] = {
            "train": (0, int(count * 0.7)),
            "dev": (int(count * 0.7), int(count * 0.9)),
            "test": (int(count * 0.9), count),
        }
        low: int = self.bounds["train"][0]
        high: int = self.bounds["train"][1]
        self.mean: ndarray = raw[low:high].mean(axis=0)
        self.std: ndarray = raw[low:high].std(axis=0)
        self.parts: dict[str, dict[str, ndarray]] = {}
        for name, (low, high) in self.bounds.items():
            frame: DataFrame = self.df.iloc[low:high].reset_index(drop=True)
            frame.to_csv(self.data_dir / f"{name}.csv", index=False)
            self.parts[name] = {
                "hours": hours[low:high],
                "values": (raw[low:high] - self.mean) / self.std,
            }
        self.rngs: dict[str, Generator] = {name: default_rng(SEED + index) for index, name in enumerate(self.bounds)}

    def sample(
        self,
        split: str,
        batch_size: int,
        window: int | None = None,
        keep_min: int = 0,
        mode: str = "clean",
        clean_ratio: float = 0.0,
    ) -> tuple[ndarray, ndarray]:
        length: int = window if window else self.window
        values: ndarray = self.parts[split]["values"]
        hours: ndarray = self.parts[split]["hours"]
        starts: ndarray = self.rngs[split].integers(0, len(values) - length - self.horizon + 1, size=batch_size)
        index: ndarray = starts[:, None] + arange(length)[None, :]
        position: ndarray = (hours[index] - hours[starts][:, None])[:, :, None]
        x: ndarray = concatenate([values[index], position], axis=2)
        target: ndarray = cast(ndarray, values[starts + length + self.horizon - 1, self.target])
        gap: int = int(self.rngs[split].integers(0, length - keep_min + 1)) if length > keep_min > 0 else 0
        first: int = int(self.rngs[split].integers(0, length - gap + 1)) if gap > 0 else 0
        if mode == "delete":
            kept: ndarray = concatenate([index[:, :first], index[:, first + gap :]], axis=1) if gap > 0 else index
            position = (hours[kept] - hours[starts][:, None])[:, :, None]
            return concatenate([values[kept], position], axis=2), target
        if mode in ("frag-zero", "frag-del"):
            count: int = int(self.rngs[split].integers(0, length - keep_min + 1)) if length > keep_min > 0 else 0
            if clean_ratio > 0.0 and self.rngs[split].random() < clean_ratio:
                count = 0
            if mode == "frag-del":
                rows: list[ndarray] = []
                for row in range(batch_size):
                    kept_frag: ndarray = arange(length)
                    if count > 0:
                        kept_frag = setdiff1d(arange(length), self.rngs[split].choice(length, size=count, replace=False))
                    position_frag: ndarray = cast(ndarray, (hours[index[row][kept_frag]] - hours[starts][row])[:, None])
                    rows.append(concatenate([values[index[row][kept_frag]], position_frag], axis=1))
                return stack(rows), target
            mask: ndarray = ones(x.shape[:2], dtype=float32)
            if count > 0:
                for row in range(batch_size):
                    drop: ndarray = self.rngs[split].choice(length, size=count, replace=False)
                    x[row, drop, : len(self.feature_names)] = 0.0
                    mask[row, drop] = 0.0
            x = concatenate([x, mask[:, :, None]], axis=2)
            return x, target
        if mode == "zero":
            mask = ones(x.shape[:2], dtype=float32)
            if gap > 0:
                x[:, first : first + gap, : len(self.feature_names)] = 0.0
                mask[:, first : first + gap] = 0.0
            x = concatenate([x, mask[:, :, None]], axis=2)
        return x, target


if __name__ == "__main__":
    data: JenaClimate = JenaClimate()
    hours: ndarray = data.parts["train"]["hours"]
    step: ndarray = hours[1:100] - hours[0:99]
    assert float(step.min()) == 1.0 and float(step.max()) == 1.0, "hours 必须是连续小时（步长 1.0；若为秒会=3600）"
    for split in ["train", "dev", "test"]:
        x, y = data.sample(split, 64)
        assert x.max() < 100.0, f"{split} 输入数值范围异常: {x.max()}"
    x, y = data.sample("train", 1)
    frame: DataFrame = DataFrame(x[0], columns=data.feature_names + ["position"])
    print(frame.head(1).to_string())
    print("target (degC)", float(y[0] * data.std[data.target] + data.mean[data.target]))
    print("自检通过：hours 单位/连续性、输入数值范围均正常")
