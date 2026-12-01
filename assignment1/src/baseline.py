# 实验动机：朴素基线就是「持续预测」——把窗口最后一个观测的气温直接当作未来 1 小时的预测值。
# 大气温度受惯性支配、相邻小时高度相关，所以这个零成本策略本身就很难被大幅超越；
# 正因为它强，才构成一条可信的下界：LSTM 必须明显低于它的 test MAE 才算真学到东西。
from numpy import abs as np_abs, float64, ndarray  # 只导入用到的符号，顺带作类型标注
from data import JenaClimate  # 与主实验共用同一个数据类，保证 test 切分和标准化口径完全一致

if __name__ == "__main__":  # 仅作为脚本直接运行时才评测，被 import 时不产生副作用
    data: JenaClimate = JenaClimate()  # 默认 window=72、horizon=1，与主模型的输入配置对齐
    values: ndarray = data.parts["test"]["values"]  # 只用 test 段，且已按训练集均值/标准差标准化
    starts: ndarray = data.rngs["test"].integers(0, len(values) - data.window - data.horizon + 1, size=10000)  # 随机抽 1 万个窗口起点：样本量够大，MAE 才稳定、能与其他脚本直接比较
    index: ndarray = starts + data.window + data.horizon - 1  # 换算成待预测时刻在数组中的下标
    last: ndarray = values[starts + data.window - 1, data.target]  # 取每个窗口末时刻的气温，即「持续预测」的预测值
    truth: ndarray = values[index, data.target]  # 同一窗口向后推 horizon 小时的实测气温，作为评分答案
    mae: float64 = np_abs(truth - last).mean()  # 平均绝对误差先在标准化尺度上计算
    print("test MAE", float(mae) * float(data.std[data.target]), "C")  # 乘回标准差还原成摄氏度，读数约 0.749 ℃
