from pathlib import Path  # 用Path对象管理数据目录，路径拼接和存在性判断都比拼字符串安全、跨平台
from http.client import HTTPMessage  # 只为标注urlretrieve返回的响应头类型，满足类型检查器的严格模式
from urllib.request import urlretrieve  # 标准库下载器，为了一个zip包不值得额外引入requests依赖
from zipfile import ZipFile  # 用标准库解压，免去依赖外部unzip命令或shell调用

from numpy import arange, concatenate, float32, ndarray, ones, setdiff1d, stack  # 只导入确实用到的numpy符号，下文代码因此可读且不必反复写np.前缀
from typing import cast  # numpy的类型推断在严格模式下常退化为Any，cast用于把结果收敛回ndarray
from numpy.random import Generator, default_rng  # 显式持有生成器对象而非全局随机状态，保证划分间互不干扰、结果可复现
from pandas import DataFrame, Series, read_csv, to_datetime  # 读CSV、解析时间戳、切分段落都依赖pandas

DATA_URL: str = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"  # 数据源地址写成常量，换数据时只改一处
SEED: int = 1031  # 全局种子，固定划分与采样顺序，使不同实验的结果可横向对比


class JenaClimate:  # 把下载、清洗、归一化、窗口采样集中在一个类里，所有实验脚本共用同一套数据流程以保证对比公平
    def __init__(self, data_dir: str = "data", window: int = 72, horizon: int = 1) -> None:  # 默认用72小时历史预测之后第1小时，与作业基线设定一致
        self.data_dir: Path = Path(data_dir)  # 把字符串入参转成Path，后续/运算和exists判断都靠它
        self.data_dir.mkdir(parents=True, exist_ok=True)  # 首次运行时自动建目录；exist_ok=True让重复运行不报错
        self.zip_path: Path = self.data_dir / "jena_climate_2009_2016.csv.zip"  # 下载先落到zip临时文件，解压完即删除
        self.csv_path: Path = self.data_dir / "jena_climate_2009_2016.csv"  # 解压出的CSV，同时充当"是否已下载"的缓存判据
        if not self.csv_path.exists():  # 已有CSV就跳过下载，避免每次跑实验都耗费流量和等待时间
            try:  # 用try/finally保证下载或解压失败时也不留下半个zip占空间
                _: tuple[str, HTTPMessage] = urlretrieve(DATA_URL, self.zip_path)  # 下载到本地；返回的路径和响应头没有用处，因此赋给_丢弃
                with ZipFile(self.zip_path) as archive:  # with确保压缩包文件句柄即使中途出错也会关闭
                    archive.extractall(self.data_dir)  # 解压到data目录，CSV恰好落在csv_path所指位置
            finally:  # 无论成功或异常都要清理
                self.zip_path.unlink(missing_ok=True)  # missing_ok=True避免文件已被删除时二次报错
        self.df: DataFrame = read_csv(self.csv_path)  # 整表读进内存（约42万行、十几列，内存完全够用），后续切成数组更快
        self.df = self.df.iloc[::6].reset_index(drop=True)  # 原始是10分钟一条，每6条取1条降到小时级，与小时级预测目标对齐；reset_index避免后续iloc按旧索引错位
        self.df = self.df[self.df["wv (m/s)"] != -9999.0].reset_index(drop=True)  # -9999是该数据集表示缺测的哨兵值，整行不可信，且该列缺测时其它列也常一起缺失，故按行剔除
        stamps: Series = to_datetime(self.df["Date Time"], format="%d.%m.%Y %H:%M:%S")  # 指定格式解析，比让pandas逐行猜格式更快也更确定
        td: Series = stamps - stamps.iloc[0]  # 转成相对首条记录的时间差，才能变成纯数值时间轴
        seconds: Series = td.dt.total_seconds()  # 时间差取秒，下一步再换成小时
        hours: ndarray = cast(ndarray, seconds.to_numpy(dtype=float32)) / 3600.0  # 换成小时并统一用float32，与特征精度一致，省一半内存
        self.feature_names: list[str] = [name for name in self.df.columns if name != "Date Time"]  # 只把数值列当特征；时间列另有位置通道用途，不能混进标准化
        self.target: int = self.feature_names.index("T (degC)")  # 记住目标列下标，采样时按列号取标签，避免每批都按列名查找开销
        raw: ndarray = self.df[self.feature_names].to_numpy(dtype=float32)  # 转成纯数值矩阵，后续切片、标准化、索引全部基于数组而非DataFrame
        self.window: int = window  # 保存默认窗口长度，供sample在不传参时使用
        self.horizon: int = horizon  # 保存预测提前量：预测窗口末尾之后第horizon步
        count: int = len(raw)  # 总条数，用于按比例切分
        self.bounds: dict[str, tuple[int, int]] = {  # 按时间先后7:2:1切分；时间序列绝不能随机打乱，否则训练集里会混入未来信息造成泄漏
            "train": (0, int(count * 0.7)),  # 前70%训练
            "dev": (int(count * 0.7), int(count * 0.9)),  # 中间20%验证，用于早停和超参选择
            "test": (int(count * 0.9), count),  # 后10%测试，只在最后报告成绩
        }  # 划分边界字典结束
        low: int = self.bounds["train"][0]  # 标准化统计量只允许来自训练集，先取训练段下界
        high: int = self.bounds["train"][1]  # 再取训练段上界
        self.mean: ndarray = raw[low:high].mean(axis=0)  # 逐列求均值；只用训练集是为了避免验证/测试信息泄漏到输入
        self.std: ndarray = raw[low:high].std(axis=0)  # 逐列求标准差，配合均值做z-score标准化，使各通道量级可比
        self.parts: dict[str, dict[str, ndarray]] = {}  # 缓存各划分的时间轴与标准化特征，避免每次采样都重算
        for name, (low, high) in self.bounds.items():  # 三个划分都切一遍，共用同一组归一化参数
            frame: DataFrame = self.df.iloc[low:high].reset_index(drop=True)  # 取出该段原始表；重置索引使行号与数组下标对齐
            frame.to_csv(self.data_dir / f"{name}.csv", index=False)  # 顺手落盘成CSV，便于人工抽查；index=False防止多写一列无名索引
            self.parts[name] = {  # 每个划分存两项，采样时都用得上
                "hours": hours[low:high],  # 该段小时轴，位置通道由它算出
                "values": (raw[low:high] - self.mean) / self.std,  # 用训练集均值和方差标准化，让各通道量级一致、便于LSTM收敛
            }  # 该划分的hours与values字典结束
        self.rngs: dict[str, Generator] = {name: default_rng(SEED + index) for index, name in enumerate(self.bounds)}  # 每个划分独立生成器且种子递增，既有差异又完全可复现

    def sample(  # 按划分随机抽一批窗口样本，是所有实验脚本唯一的数据入口
        self,  # 需要读实例里的缓存与随机生成器
        split: str,  # "train"/"dev"/"test"，决定取哪段数据、用哪个随机流
        batch_size: int,  # 一批抽多少个窗口
        window: int | None = None,  # 允许临时覆盖默认窗口长度，用于窗口长度对比实验
        keep_min: int = 0,  # 缺失模拟时必须保留的最少步数，防止整条序列被挖空后网络无输入
        mode: str = "clean",  # 缺失模式：clean/zero/delete/frag-zero/frag-del，对应不同的鲁棒性实验设定
        clean_ratio: float = 0.0,  # 碎片缺失模式下保持完整序列的概率，用来构造"部分干净"的混合批次
    ) -> tuple[ndarray, ndarray]:  # 返回(输入, 标签)；输入已含位置通道，缺失模式下还额外拼上掩码通道
        length: int = window if window else self.window  # 传入值优先；为None或0时退回默认值（写法上不用or，以免0被误判为未传）
        values: ndarray = self.parts[split]["values"]  # 当前划分的标准化特征矩阵
        hours: ndarray = self.parts[split]["hours"]  # 与之等长的小时轴，用于计算位置通道
        starts: ndarray = self.rngs[split].integers(0, len(values) - length - self.horizon + 1, size=batch_size)  # 随机窗口起点；上界减去length和horizon并加1，确保窗口与标签都不越界
        index: ndarray = starts[:, None] + arange(length)[None, :]  # 广播成(batch, length)的时间步下标矩阵，一次批量取出整批窗口
        position: ndarray = (hours[index] - hours[starts][:, None])[:, :, None]  # 位置通道=相对窗口起点经过的小时数；没有它网络分不清"多久之后"，因为标准化后的数值本身不含时刻信息
        x: ndarray = concatenate([values[index], position], axis=2)  # 特征与位置通道沿最后一维拼接，得到(batch, length, 特征数+1)
        target: ndarray = cast(ndarray, values[starts + length + self.horizon - 1, self.target])  # 标签取窗口末尾之后第horizon步的目标列，单独存放以免标签混入输入造成泄漏
        gap: int = int(self.rngs[split].integers(0, length - keep_min + 1)) if length > keep_min > 0 else 0  # 抽取缺失段长度；上界保证删完仍剩keep_min步，条件不成立时退化为0（即无缺失）
        first: int = int(self.rngs[split].integers(0, length - gap + 1)) if gap > 0 else 0  # 缺失段起点；上界用length-gap防止区间跨出窗口
        if mode == "delete":  # 删除式缺失：把整段区间剪掉，序列真的变短，交给LSTM按变长输入处理
            kept: ndarray = concatenate([index[:, :first], index[:, first + gap :]], axis=1) if gap > 0 else index  # 用切片拼出保留下来的时间步；gap为0时原样不动，省一次拷贝
            position = (hours[kept] - hours[starts][:, None])[:, :, None]  # 删除后时间步不再连续，必须按真实小时重算位置通道，否则时刻会错位
            return concatenate([values[kept], position], axis=2), target  # 直接返回变长序列，不补零不加掩码：缺了多久本身就是信息，硬补零反而引入假数据
        if mode in ("frag-zero", "frag-del"):  # 碎片缺失：缺的是多个散点而非一整段，更接近传感器随机掉包的真实情形
            count: int = int(self.rngs[split].integers(0, length - keep_min + 1)) if length > keep_min > 0 else 0  # 要挖掉的散点个数，同样保证至少留keep_min步
            if clean_ratio > 0.0 and self.rngs[split].random() < clean_ratio:  # 以一定概率把这条样本改成完整窗口，模拟"一批里只有部分样本有缺失"的真实混合场景
                count = 0  # 置0后两个分支都不做任何删除或置零
            if mode == "frag-del":  # 散点删除版：各条样本删掉的点数虽同，但保留长度一致、被删位置不同，需要逐条构造
                rows: list[ndarray] = []  # 逐条收集，因为要按行算出各自的保留位置
                for row in range(batch_size):  # 只能一条一条处理，牺牲点向量化效率换取真实的散点缺失
                    kept_frag: ndarray = arange(length)  # 默认保留全部时间步，作为"无缺失"的基线
                    if count > 0:  # 有缺失时才需要挑被删位置
                        kept_frag = setdiff1d(arange(length), self.rngs[split].choice(length, size=count, replace=False))  # 无放回抽count个下标，再用差集取保留下来的；差集结果天然有序，不会打乱时间顺序
                    position_frag: ndarray = cast(ndarray, (hours[index[row][kept_frag]] - hours[starts][row])[:, None])  # 位置仍按"距起点多少小时"算，被删掉的时刻就留下真实的时间空档
                    rows.append(concatenate([values[index[row][kept_frag]], position_frag], axis=1))  # 每行拼成(保留步数, 特征数+1)
                return stack(rows), target  # 各条保留步数相同，可以stack成(batch, 保留步数, 通道)的规整张量
            mask: ndarray = ones(x.shape[:2], dtype=float32)  # 掩码初始全1，语义是"这一步是真实观测"
            if count > 0:  # 没有缺失就不必逐条处理，省时间
                for row in range(batch_size):  # 每条样本单独抽散点，使缺失位置互不相同
                    drop: ndarray = self.rngs[split].choice(length, size=count, replace=False)  # 无放回抽要置零的时间步
                    x[row, drop, : len(self.feature_names)] = 0.0  # 只把真实特征置零，位置通道保留原值，网络才能靠位置推断"这里是人为补的0"
                    mask[row, drop] = 0.0  # 掩码同位置置0，作为显式的缺失指示信号
            x = concatenate([x, mask[:, :, None]], axis=2)  # 掩码加一维拼进输入，网络不必自己猜哪一步缺了
            return x, target  # 返回定长序列，便于整批一次算完
        if mode == "zero":  # 单段置零版：序列长度保持不变，用掩码告诉网络哪一段是填充的假数据
            mask = ones(x.shape[:2], dtype=float32)  # 掩码初始全1
            if gap > 0:  # gap为0说明这次抽样没有缺失
                x[:, first : first + gap, : len(self.feature_names)] = 0.0  # 缺失区间整段置零；整批共用同一位置，便于与删除式做同分布对照
                mask[:, first : first + gap] = 0.0  # 掩码标出这段是补出来的
            x = concatenate([x, mask[:, :, None]], axis=2)  # 同样把掩码拼进通道维
        return x, target  # clean模式与zero模式走同一条返回路径：clean只是掩码恰好全1，形状因此始终一致


if __name__ == "__main__":  # 直接运行本文件时做一次冒烟自检；被import时不执行，避免拖慢其它脚本
    data: JenaClimate = JenaClimate()  # 用默认配置构造，顺带验证下载、解压、清洗、切分整条链路可用
    hours: ndarray = data.parts["train"]["hours"]  # 取训练段时间轴检查单位
    step: ndarray = hours[1:100] - hours[0:99]  # 相邻时刻之差；若误用秒，这里会是3600而非1
    assert float(step.min()) == 1.0 and float(step.max()) == 1.0, "hours 必须是连续小时（步长 1.0；若为秒会=3600）"  # 要求严格等于1.0：位置通道的数值尺度全靠它，单位一错整个时间信息就失真
    for split in ["train", "dev", "test"]:  # 三个划分各查一遍，防止某段归一化写错却只在训练集上看不出来
        x, y = data.sample(split, 64)  # 用默认clean模式抽一批样本
        assert x.max() < 100.0, f"{split} 输入数值范围异常: {x.max()}"  # 标准化后数值应在个位数附近；出现极大值说明漏了归一化或用了未清洗的数据
    x, y = data.sample("train", 1)  # 再抽一条，用可读表格人工核对列名与数值是否对得上
    frame: DataFrame = DataFrame(x[0], columns=data.feature_names + ["position"])  # 列名顺序必须与sample拼装通道的顺序一致，否则表格会标错
    print(frame.head(1).to_string())  # 只打印第一行，避免刷屏
    print("target (degC)", float(y[0] * data.std[data.target] + data.mean[data.target]))  # 反标准化回摄氏度，确认标签量级确实是气温
    print("自检通过：hours 单位/连续性、输入数值范围均正常")  # 上面几条断言全过才会执行到这里
