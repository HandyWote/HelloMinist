from datetime import datetime  # 表头打出运行时刻，同一张图多次重跑时能对上日志

from numpy import concatenate, float32, ndarray  # 本文件只用到 ndarray 做标注；其余符号是原有导入，按"只加注释"的要求保持不动
from sklearn.manifold import TSNE  # 64 维没法直接画，用 t-SNE 压到 2 维；它优先保住局部邻域，正好用来观察是否成簇
from torch import Tensor, cat, cuda, from_numpy, manual_seed, no_grad  # cat 拼批、no_grad 省显存、种子接口固定随机流

from data import JenaClimate  # 复用统一的数据管道，图上的样本与评测所用数据同源
from models import LSTMModel  # 隐藏状态必须来自同结构模型，权重才对得上
from trainer import Trainer  # 用它的 load 读 checkpoint，省得手写 state_dict 加载

if __name__ == "__main__":  # 直接运行才取特征画图；被 import 时不应写文件
    manual_seed(1031)  # 固定 CPU 随机流
    cuda.manual_seed_all(1031)  # 固定 GPU 随机流：抽样窗口与 dropout 都受它影响，两处都设才真正可复现
    print(f"学号 2024611031  t-SNE 隐藏状态可视化  {datetime.now():%Y-%m-%d %H:%M}")  # 打标题，输出即实验记录
    data: JenaClimate = JenaClimate()  # test 段只在最后报告成绩，拿它做可视化不构成训练信息泄漏
    trainer: Trainer = Trainer(LSTMModel(), device="cuda", checkpoint="data/checkpoint.pt")  # 用普通训练的权重，反映未经缺失增强时的隐藏空间
    trainer.load()  # 载入权重，否则拿到的是随机初始化特征，图没有意义

    batch: int = 400  # 每批 400 个窗口，分 5 批正好凑 2000 个：样本够多能看出结构，显存又不至于爆
    hiddens: list[Tensor] = []  # 分批攒特征，避免一次在显存里摊开整批样本的所有时间步
    temps: list[float] = []  # 与每行特征一一对应的真实气温，后面用来着色
    scale: float = float(data.std[data.target])  # 标签是标准化过的，先取目标列标准差
    mean_t: float = float(data.mean[data.target])  # 再取均值；两个统计量只来自训练集，与训练时的标准化口径一致
    with no_grad():  # 只是取特征，不做反向传播，关掉计算图省显存也更快
        for _ in range(5):  # 5 批×400 = 2000 个测试窗口
            x, y = data.sample("test", batch)  # 干净模式抽样，确保图反映的是常态表示而不是缺口下的应急表示
            hidden: Tensor = trainer.model(from_numpy(x).to("cuda"), return_hidden=True)  # return_hidden=True 绕过线性头，直接拿末层 64 维表示
            hiddens.append(hidden.cpu())  # 立刻搬到内存，GPU 占用不随批数增长
            temps.extend((y * scale + mean_t).tolist())  # 反标准化回摄氏度再转列表，顺序与特征行严格对齐
    features: ndarray = cat(hiddens).numpy()  # 沿批维拼成 (2000, 64)；sklearn 只吃 numpy
    print("隐藏向量矩阵:", features.shape)  # 打印形状当自检，正常应是 (2000, 64)

    embedded: ndarray = TSNE(n_components=2, perplexity=30, init="pca", random_state=1031).fit_transform(features)  # perplexity=30 是 2000 样本下稳妥的邻域尺度；init="pca" 配固定 random_state=1031 才能每次给出同一张图，否则 t-SNE 每次布局都不同，图之间无法比对
    print("t-SNE 完成")  # 提示最耗时的一步结束，卡住时能判断停在哪

    import matplotlib  # 延后到画图时才导入，取特征阶段不必付这份开销

    matplotlib.use("Agg")  # 无显示器的环境也要出图，必须选非交互后端
    from matplotlib.axes import Axes  # 仅用于变量类型标注
    from matplotlib import pyplot as plt  # 画布与坐标轴
    from matplotlib.font_manager import FontProperties  # 指定字体文件，否则标题里的汉字会显示成方块
    from matplotlib.figure import Figure  # 仅用于变量类型标注

    zh: FontProperties = FontProperties(fname="/home/handy/.fonts/FandolSong-Regular.otf")  # 本机可用的中文字体路径；换机器要改成实际存在的字体
    figure: Figure  # 先声明类型，下面 subplots 的返回值就不会被推断成 Any
    ax: Axes  # 同上，后面设标题和轴标签要用
    figure, ax = plt.subplots(figsize=(7.5, 5.8))  # 固定画布尺寸，插图进报告时比例稳定
    points = ax.scatter(embedded[:, 0], embedded[:, 1], c=temps, cmap="coolwarm", s=12, alpha=0.85)  # 按真实气温着色是本图的目的：若隐藏空间按温度有序组织，颜色会呈连续渐变，否则是打散的杂色；小点半透明是为了减轻 2000 点互相遮挡
    colorbar = figure.colorbar(points, ax=ax)  # 附颜色条，读图时才能把颜色换算回具体温度
    colorbar.set_label("真实气温 (℃)", fontproperties=zh)  # 标明着色含义与单位
    ax.set_title("LSTM 末层隐藏状态的 t-SNE 降维（2000 个测试窗口，按真实温度着色）", fontproperties=zh)  # 标题写明数据来源与样本量，图脱离正文也能看懂
    ax.set_xlabel("t-SNE 维度 1", fontproperties=zh)  # t-SNE 的两个轴没有物理单位，只能按序号标注
    ax.set_ylabel("t-SNE 维度 2", fontproperties=zh)  # 同上
    figure.tight_layout()  # 自动收紧边距，防止中文标题和右侧颜色条被裁掉
    figure.savefig("docs/assets/tsne.png", dpi=150)  # 存进 docs 资源目录供报告引用；150 dpi 兼顾清晰度与文件体积
    print("saved docs/assets/tsne.png")  # 打出落盘路径，命令结束即可确认文件已生成
