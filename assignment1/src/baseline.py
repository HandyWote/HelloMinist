from numpy import abs as np_abs, float64, ndarray
from data import JenaClimate

if __name__ == "__main__":
    data: JenaClimate = JenaClimate()
    values: ndarray = data.parts["test"]["values"]
    starts: ndarray = data.rngs["test"].integers(0, len(values) - data.window - data.horizon + 1, size=10000)
    index: ndarray = starts + data.window + data.horizon - 1
    last: ndarray = values[starts + data.window - 1, data.target]
    truth: ndarray = values[index, data.target]
    mae: float64 = np_abs(truth - last).mean()
    print("test MAE", float(mae) * float(data.std[data.target]), "C")
