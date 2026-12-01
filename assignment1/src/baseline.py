from data import JenaClimate

if __name__ == "__main__":
    data: JenaClimate = JenaClimate()
    values = data.parts["test"]["values"]
    starts = data.rngs["test"].integers(0, len(values) - data.window - data.horizon + 1, size=10000)
    index = starts + data.window + data.horizon - 1
    last = values[starts + data.window - 1, data.target]
    truth = values[index, data.target]
    print("test MAE", abs(truth - last).mean() * float(data.std[data.target]), "C")
