from datetime import datetime  # 只用于在表头打时间戳，事后翻记录时能分清哪一轮跑的

from torch import cuda, manual_seed  # 只借全局随机种子接口：CPU 和 GPU 两条随机流都得固定，缺失位置和批内抽样才不会漂

from data import JenaClimate  # 缺口的生成逻辑全在采样器里，评测脚本不自己造脏数据，才保证各模型吃到同一种缺失
from models import LSTMModel  # 按通道数重建同结构模型，checkpoint 才载得进去
from trainer import Trainer  # 封装了 load/evaluate，评测循环不用碰 state_dict 细节

ROWS: list[tuple[str, str, int]] = [  # 矩阵的行=模型变体，第三字段是训练时的输入通道数（15=无掩码通道，16=带掩码），决定测试时该用哪套缺失表示
    ("普通", "data/checkpoint.pt", 15),  # 干净数据训练，作为基线；它没有掩码通道，测缺失只能靠删步
    ("连续zero", "data/checkpoint-zero.pt", 16),  # 训练时整段置零并给掩码，测试也要用同样的表示，否则比的是输入格式而非鲁棒性
    ("连续del", "data/checkpoint-del.pt", 15),  # 训练时整段真删除，序列真的变短，网络自己承担时间跳变
    ("碎片zero", "data/checkpoint-fragzero.pt", 16),  # 训练时随机散点置零，模拟传感器掉包
    ("碎片del", "data/checkpoint-fragdel.pt", 15),  # 训练时随机散点删除，与上行只差"补零还是真删"
]  # 行的顺序就是打印顺序，按训练策略从常规排到更强鲁棒，便于顺着看趋势
SCENARIOS: list[tuple[str, int, str]] = [  # 矩阵的列=测试场景；第二字段是必须保留的最少步数，0 表示这一列不挖缺失
    ("干净", 0, "clean"),  # 无缺失列：同一模型在缺失列上的退化量要靠它做分母，才能把"模型本身强弱"和"抗缺口能力"分开
    ("碎片缺", 12, "frag"),  # 散点缺失：留 12 步下限，避免整窗被挖空后网络根本没有输入
    ("连续缺", 12, "seg"),  # 整段缺失：最坏情况是模型得跨过一长段空洞再预测下一小时
]  # 列的先后固定，报告里的表格直接按此排列
REPS: int = 5  # 每格重复 5 次：缺口位置是随机的，单次结果波动大，取均值才稳得住


def mode_for(channel: int, kind: str) -> str:  # 把（通道数，场景）翻译成采样器的缺失模式，是本脚本唯一的适配逻辑
    if kind == "clean":  # 干净场景没有真实缺口，但带掩码的模型仍必须喂满 16 通道
        return "zero" if channel == 16 else "clean"  # keep_min=0 时抽到的缺口长度恰为 0，zero 模式退化成"掩码全 1、什么都没置零"
    if kind == "frag":  # 碎片缺失这一列
        return "frag-zero" if channel == 16 else "frag-del"  # 带掩码的模型补零，不带掩码的就删掉那几步
    return "zero" if channel == 16 else "delete"  # 连续缺失同理，两条技术路线各自沿用训练时的表示


if __name__ == "__main__":  # 只在直接运行时评测；被 import 时不应触发长时间 GPU 计算
    print(f"学号 2024611031  缺失鲁棒总评测（每格 5 次重复，每次重复重置种子 1031 配对比较）  {datetime.now():%Y-%m-%d %H:%M}")  # 协议写进标题，输出本身就是可归档的原始记录
    print(f"{'模型':<9} " + " ".join(f"{s[0]:>8}" for s in SCENARIOS))  # 先打表头，表格粘进报告时不用再对列名
    for name, ck, ch in ROWS:  # 外层循环行：一个模型跑完所有场景
        line: list[str] = []  # 先攒齐本行各列再一次性打印，列宽才不会错位
        for _, keep_min, kind in SCENARIOS:  # 内层循环列：场景名已在表头出现，这里只需要缺口规模与模式
            maes: list[float] = []  # 存本格 5 次重复的结果，报告值取平均
            for _ in range(REPS):  # 配对比较的核心：每次重复都从同一个种子重新起步
                manual_seed(1031)  # 重置 CPU 随机流；不重置的话第 2 次起的缺口位置就与前一次不同
                cuda.manual_seed_all(1031)  # GPU 侧同样重置，两处都设才能真正对齐整条随机流
                data: JenaClimate = JenaClimate()  # 必须在种子重置之后新建，采样器的随机序列才会从同一位置出发
                trainer: Trainer = Trainer(LSTMModel(input_size=ch), device="cuda", checkpoint=ck)  # 每格重建模型与优化器，上一格的残留状态不会渗进来
                trainer.load()  # 载入该变体训练好的权重
                maes.append(trainer.evaluate(data, "test", 100, 64, keep_min=keep_min, mode=mode_for(ch, kind)) * float(data.std[data.target]))  # evaluate 给的是标准化单位的 MAE，乘标准差还原成摄氏度；100 批×64 窗足以稳定估计测试段
            line.append(f"{sum(maes) / REPS:.3f}")  # 5 次取均值以压掉缺口位置的随机性，固定 3 位小数方便逐格横向比
        print(f"{name:<9} " + " ".join(f"{v:>8}" for v in line))  # 打一行"模型名 + 三个场景的 MAE"，列宽与表头对齐
