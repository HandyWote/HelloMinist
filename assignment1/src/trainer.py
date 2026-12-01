from math import inf  # 用 inf 当"历史最优 dev 误差"的初值，保证第一轮评估一定会刷新记录
from pathlib import Path  # 检查点路径用 Path 对象，方便传参和判存在
from typing import Any, cast  # cast 只在静态检查层面收窄类型，运行期不产生任何代价

from numpy import ndarray  # 采样结果来自 numpy，函数签名需要 ndarray 做标注
from torch import Tensor, from_numpy, load, no_grad, save  # 张量类型、数组转张量、读档、关梯度、存档
from torch.nn import Module, MSELoss  # 模型基类 + 回归任务最常用的均方误差
from torch.optim import Adam, Optimizer  # Adam 收敛快、对 lr 初值不敏感，适合这种 LSTM 回归
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau  # 两种 lr 调度策略各自实现为分支

from data import JenaClimate  # 数据集封装：负责分片、标准化、按 mode 造缺失片段


class Trainer:  # 把一整条训练流水线收进一个类，main.py 只需构造 + fit 两行
    def __init__(  # 构造函数：拿到模型与超参，建好损失、优化器、调度器和 checkpoint 路径
        self,  # 实例自身：下面几行都在绑定成员
        model: Module,  # 待训练的模型，由外部建好后传进来
        device: str = "cpu",  # 训练设备，"cuda" 则走 GPU，默认 cpu 便于本地跑
        lr: float = 1e-3,  # Adam 初始学习率，系 LSTM 回归经验值
        scheduler: str = "none",  # 调度器名字：none / plateau / cosine
        checkpoint: str = "checkpoint.pt",  # 权重落盘路径
    ) -> None:  # 构造函数没有返回值
        self.device: str = device  # 记下设备名，后面每次前向都要把数据搬到同一设备
        self.model: Module = model.to(device)  # 一次性把模型权重放到目标设备，避免逐轮搬参数
        self.loss_fn: MSELoss = MSELoss()  # 温度回归用 MSE，和 lr 调度按 dev loss 判断的语义一致
        self.optimizer: Optimizer = Adam(model.parameters(), lr=lr)  # 只优化模型自身参数
        self.scheduler: ReduceLROnPlateau | CosineAnnealingLR | None = None  # 先占位，按名字再决定建哪一个
        if scheduler == "plateau":  # 按验证指标回调型调度：dev 不降就减半 lr
            self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min", factor=0.5, patience=5)  # 需要最小化的指标，连续 5 轮不降则 lr×0.5
        elif scheduler == "cosine":  # 按步数余弦衰减型调度：不依赖指标，纯按 epoch 推进
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100, eta_min=1e-5)  # 100 轮走完半个余弦，最低降到 1e-5
        self.checkpoint: Path = Path(checkpoint)  # 权重落地位置，训练中随时可覆盖保存
        self.best: float = inf  # 记录历史最优 dev 误差（标准化单位），用于早停和选最佳权重

    def train_step(self, x: ndarray, y: ndarray) -> float:  # 单步训练：一次前向 + 反传 + 参数更新，返回这一批的 loss
        self.model.train()  # 切到训练模式（启用 dropout/BN 的训练行为）
        inputs: Tensor = from_numpy(x).to(self.device)  # numpy→张量并搬到模型所在设备
        labels: Tensor = from_numpy(y).to(self.device)  # 标签同样搬到目标设备，否则前向会报设备不一致
        loss: Tensor = self.loss_fn(self.model(inputs).squeeze(-1), labels)  # squeeze(-1) 把 (B,1) 压成 (B,) 与标签对齐
        self.optimizer.zero_grad()  # 清掉上一轮累积的梯度，否则梯度会不断叠加
        loss.backward()  # 反向传播，自动计算所有参数的梯度
        self.optimizer.step()  # 按 Adam 规则用刚算出的梯度更新一次参数
        return loss.item()  # 取标量数值返回，便于上层打印本轮平均 loss

    def evaluate(self, data: JenaClimate, split: str, batches: int, batch_size: int, window: int | None = None, keep_min: int = 0, mode: str = "clean") -> float:  # 在指定分片上随机抽 batches 批，估计平均 MAE（标准化单位）
        self.model.eval()  # 切推理模式，关闭 dropout 等随机行为，保证评估可复现
        total: float = 0.0  # 累加各批的 MAE
        with no_grad():  # 评估不需要建计算图，省显存也更快
            for _ in range(batches):  # 随机抽 batches 批近似整段数据的平均表现
                x, y = data.sample(split, batch_size, window, keep_min, mode)  # 按指定缺失模式现场构造一批样本，测试时才能模拟脏数据
                inputs: Tensor = from_numpy(x).to(self.device)  # 输入上设备
                labels: Tensor = from_numpy(y).to(self.device)  # 标签上设备
                total += (self.model(inputs).squeeze(-1) - labels).abs().mean().item()  # 绝对误差均值即 MAE，单位是"标准化后的摄氏度"
        return total / batches  # 返回标准化单位的平均 MAE，调用方再乘 std 还原成摄氏度

    def save(self) -> None:  # 把训练现场写进 checkpoint：权重、优化器状态、调度器状态、最优 dev 误差
        save(  # 一个文件同时存四样东西，load 后可无缝续训
            {  # 待序列化的状态字典，键名要与 load 里一一对应
                "model": self.model.state_dict(),  # 模型权重（只存参数，不存结构，load 时要先建同结构模型）
                "optimizer": self.optimizer.state_dict(),  # Adam 的动量/二阶矩状态，不存会导致续训时优化轨迹断裂
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,  # 调度器内部计数（plateau 的 best/lr、cosine 的步数）也要存
                "best": self.best,  # 最优 dev 误差，续训或事后取最优判断都靠它
            },  # 状态字典结束
            self.checkpoint,  # 目标路径
        )  # save 调用结束

    def load(self) -> None:  # 从 checkpoint 恢复训练现场：训练完取最优权重、或中断后续训都靠它
        state: dict[str, Any] = cast("dict[str, Any]", load(self.checkpoint, weights_only=False))  # weights_only=False 才能取回非纯张量的 dict 内容
        self.model.load_state_dict(state["model"])  # 恢复模型权重
        self.optimizer.load_state_dict(state["optimizer"])  # 恢复优化器状态
        if self.scheduler and state["scheduler"]:  # 当前用了调度器且存档里也有它的状态才恢复
            self.scheduler.load_state_dict(state["scheduler"])  # 恢复调度器进度
        self.best = cast(float, state["best"])  # 恢复历史最优记录，避免后续误判"有改善"

    def fit(  # 手写训练循环：每轮做 steps 次采样更新 + 一次 dev 评估 + 存档/早停判断
        self,  # 实例自身
        data: JenaClimate,  # 提供采样与标准化的数据集对象
        epochs: int = 20,  # 最多跑多少轮，真正的停止往往由早停决定
        steps: int = 100,  # 每轮抽多少个 batch（一轮 = 100 次参数更新）
        batch_size: int = 64,  # 每个 batch 的序列条数
        eval_batches: int = 20,  # 每轮用多少批估计 dev MAE，越大越稳但越慢
        patience: int = 10,  # 连续多少轮 dev 无改善就早停
        window_start: int | None = None,  # 课程学习的最终窗口长度（长窗）
        window_end: int | None = None,  # 课程学习的起始窗口长度（短窗），需小于 window_start
        anneal_epochs: int = 50,  # 用多少轮把窗口从短拉到长，之后固定为长窗
        keep_min: int = 0,  # 造缺失时至少保留多少个时刻，防止序列被删空
        mode: str = "clean",  # 缺失模式：clean/zero/delete/frag-zero/frag-del
        clean_ratio: float = 0.0,  # 训练时保持完整序列的比例，1 - clean_ratio 才加缺失
    ) -> None:  # 训练完成后无返回值，最优权重已写入 checkpoint
        # 之所以自己写循环而不用 model.fit：需要按轮自定采样（frag-del 缺失增强 + clean_ratio 混采）、
        # 按 dev MAE 手动存最优权重、手动早停，这些都不是 Keras 的 fit 回调能简单表达的
        scale: float = float(data.std[data.target])  # 目标列的标准差，用于把标准化误差还原成摄氏度
        stale: int = 0  # 连续多少轮 dev 没改善，达到 patience 就早停
        for epoch in range(epochs):  # 逐轮训练
            if window_start and window_end and window_start > window_end:  # 配置了"短窗→长窗"课程时才走这一步
                lo: int = window_start - (window_start - window_end) * min(epoch, anneal_epochs) // anneal_epochs  # 窗口下界随 epoch 线性下移，前期只喂短序列
                windows = data.rngs["train"].integers(lo, window_start + 1, size=steps)  # 本轮每步随机取一个窗口长度
            else:  # 没有配置课程，就不做窗口长度的渐进
                windows = [data.window] * steps  # 未配置课程则全程用数据集默认窗口
            losses: list[float] = [  # 每步训一个 batch，收集各步 loss
                self.train_step(*data.sample("train", batch_size, int(w), keep_min, mode, clean_ratio)) for w in windows  # 采样后拆包成 (x, y) 直接喂给 train_step
            ]  # 各步 loss 收集完毕
            dev: float = self.evaluate(data, "dev", eval_batches, batch_size, keep_min=keep_min, mode=mode)  # 用 dev 集做干净评估，作为选模型和调 lr 的唯一依据
            lr_now: float = float(self.optimizer.param_groups[0]["lr"])  # 先记下本轮实际使用的 lr，再 step，打印的才是真正训练用的值
            if self.scheduler:  # 只有配置了调度器才推进
                if isinstance(self.scheduler, CosineAnnealingLR):  # 余弦调度不需要指标，按 epoch 走一步即可
                    self.scheduler.step()  # 按预设的余弦曲线衰减 lr
                else:  # 剩下的就是 plateau 分支
                    self.scheduler.step(dev)  # 按验证指标更新学习率（plateau：loss 不降则降 lr）
            if dev < self.best:  # dev 变好才算有效进步
                self.best = dev  # 刷新历史最优（标准化单位）
                self.save()  # 只在变好时落盘，checkpoint 里天然是最优权重
                stale = 0  # 计数器清零，重新开始计"多久没进步"
            else:  # 本轮没有刷新最优，只累加耐心计数、不存盘
                stale += 1  # 本轮无改善，累计一次
            msg: str = f"epoch {epoch + 1} train {sum(losses) / steps:.4f} dev {dev * scale:.3f} C best {self.best * scale:.3f} C lr {lr_now:.2e}"  # train 用平均值代表本轮，dev/best 乘 std 换成摄氏度便于直读
            print(msg)  # 逐轮打印，方便观察收敛和早停时机
            if stale >= patience:  # 连续 patience 轮没进步
                print(f"早停：连续 {patience} 轮 dev 无改善")  # 说明为什么停下，避免看起来像训练崩了
                break  # 直接跳出循环，checkpoint 里已保存的是最优那轮
