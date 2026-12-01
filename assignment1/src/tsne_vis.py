from datetime import datetime

from numpy import concatenate, float32, ndarray
from sklearn.manifold import TSNE
from torch import Tensor, cat, cuda, from_numpy, manual_seed, no_grad

from data import JenaClimate
from models import LSTMModel
from trainer import Trainer

if __name__ == "__main__":
    manual_seed(1031)
    cuda.manual_seed_all(1031)
    print(f"学号 2024611031  t-SNE 隐藏状态可视化  {datetime.now():%Y-%m-%d %H:%M}")
    data: JenaClimate = JenaClimate()
    trainer: Trainer = Trainer(LSTMModel(), device="cuda", checkpoint="data/checkpoint.pt")
    trainer.load()

    batch: int = 400
    hiddens: list[Tensor] = []
    temps: list[float] = []
    scale: float = float(data.std[data.target])
    mean_t: float = float(data.mean[data.target])
    with no_grad():
        for _ in range(5):
            x, y = data.sample("test", batch)
            hidden: Tensor = trainer.model(from_numpy(x).to("cuda"), return_hidden=True)
            hiddens.append(hidden.cpu())
            temps.extend((y * scale + mean_t).tolist())
    features: ndarray = cat(hiddens).numpy()
    print("隐藏向量矩阵:", features.shape)

    embedded: ndarray = TSNE(n_components=2, perplexity=30, init="pca", random_state=1031).fit_transform(features)
    print("t-SNE 完成")

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.axes import Axes
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.figure import Figure

    zh: FontProperties = FontProperties(fname="/home/handy/.fonts/FandolSong-Regular.otf")
    figure: Figure
    ax: Axes
    figure, ax = plt.subplots(figsize=(7.5, 5.8))
    points = ax.scatter(embedded[:, 0], embedded[:, 1], c=temps, cmap="coolwarm", s=12, alpha=0.85)
    colorbar = figure.colorbar(points, ax=ax)
    colorbar.set_label("真实气温 (℃)", fontproperties=zh)
    ax.set_title("LSTM 末层隐藏状态的 t-SNE 降维（2000 个测试窗口，按真实温度着色）", fontproperties=zh)
    ax.set_xlabel("t-SNE 维度 1", fontproperties=zh)
    ax.set_ylabel("t-SNE 维度 2", fontproperties=zh)
    figure.tight_layout()
    figure.savefig("docs/assets/tsne.png", dpi=150)
    print("saved docs/assets/tsne.png")
