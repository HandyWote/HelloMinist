from typing import override  # 用@override显式声明重写父类方法，函数名写错时类型检查器会直接报错

from torch import Tensor  # 只引入类型用于标注，不产生运行期依赖
from torch.nn import LSTM, Linear, Module  # 只需要循环层、输出层和模块基类，不引入无关组件


class LSTMModel(Module):  # 把"LSTM+线性头"封成最小模型，所有实验脚本共用它，保证对比时只有数据或超参在变
    def __init__(  # 构造时只确定维度配置，不在这里做任何数据相关操作
        self,  # 需要把子模块挂到实例上以便注册参数
        input_size: int = 15,  # 输入通道数默认15：13个标准化气象特征+位置通道+缺失掩码通道，与data.py的拼装顺序一致
        hidden_size: int = 64,  # 隐状态维度，直接决定模型容量与显存占用
        num_layers: int = 2,  # 堆两层LSTM，比单层更容易捕捉较长时间跨度上的依赖
        output_size: int = 1,  # 回归单个标量，即下一步气温
    ) -> None:  # 构造函数不返回东西
        super().__init__()  # 必须先初始化父类，否则参数注册、to(device)、state_dict 都会失效
        self.lstm: LSTM = LSTM(  # batch_first=True让输入布局为(batch, 时间步, 特征)，与data.py输出的数组形状完全对应
            input_size=input_size,  # 每个时间步喂进去的特征维数
            hidden_size=hidden_size,  # 每个时间步输出的隐状态维数
            num_layers=num_layers,  # 循环层堆叠层数
            batch_first=True,  # 批维放在最前，省去训练循环里到处transpose
        )  # LSTM构造结束
        self.head: Linear = Linear(hidden_size, output_size)  # 用一个线性层把最后时刻的隐状态映射成标量预测；回归任务不加激活函数

    @override  # 声明这是重写Module.forward，让框架以hook方式正常调用
    def forward(self, x: Tensor, return_hidden: bool = False) -> Tensor:  # return_hidden为真时只吐隐状态，供t-SNE等可视化脚本取特征
        out: Tensor  # 提前声明类型，避免严格模式下把LSTM返回的元组元素推断成Any
        _: Tensor  # 第二个返回值是(final_h, final_c)，这里用不到，用_占位
        out, _ = self.lstm(x)  # 整段序列一次前向，得到每个时间步的隐状态(batch, 时间步, hidden)
        hidden_all = out[:, -1, :]  # 只取最后一个时间步的隐状态作为整段窗口的浓缩表示，因为它已经看过全部历史
        if return_hidden:  # 可视化/探测脚本需要的是特征本身而不是预测值
            return hidden_all  # 直接返回隐状态，绕过线性头
        return self.head(hidden_all)  # 平时走这里：把汇总表示映射成最终预测
