from datetime import datetime

from sklearn.manifold import TSNE
from torch import cuda, from_numpy, manual_seed, no_grad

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
    hiddens: list = []
    temps: list = []
    with no_grad():
        for _ in range(5):
            x, y = data.sample("test", batch)
            hidden = trainer.model(from_numpy(x).to("cuda"), return_hidden=True)
            hiddens.append(hidden.cpu())
            temps.extend((y * float(data.std[data.target]) + float(data.mean[data.target])).tolist())
    import torch

    H = torch.cat(hiddens).numpy()
    print("隐藏向量矩阵:", H.shape)

    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=1031).fit_transform(H)
    print("t-SNE 完成")

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.font_manager import FontProperties
    import matplotlib.pyplot as plt

    zh: FontProperties = FontProperties(fname="/home/handy/.fonts/FandolSong-Regular.otf")
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=temps, cmap="coolwarm", s=12, alpha=0.85)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("真实气温 (℃)", fontproperties=zh)
    ax.set_title("LSTM 末层隐藏状态的 t-SNE 降维（2000 个测试窗口，按真实温度着色）", fontproperties=zh)
    ax.set_xlabel("t-SNE 维度 1", fontproperties=zh)
    ax.set_ylabel("t-SNE 维度 2", fontproperties=zh)
    fig.tight_layout()
    fig.savefig("docs/assets/tsne.png", dpi=150)
    print("saved docs/assets/tsne.png")
