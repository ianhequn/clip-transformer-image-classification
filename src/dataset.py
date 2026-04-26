from pathlib import Path
import pandas as pd
from typing import Optional, Callable, Tuple, Dict
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


# =========================
# 1. 一些辅助函数
# =========================

def find_csv_file(dataset_dir: Path) -> Path:
    """
    在 dataset2 里自动寻找 csv 文件
    """
    csv_files = list(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"在 {dataset_dir} 中没有找到 csv 文件")
    if len(csv_files) > 1:
        print("检测到多个 csv 文件，默认使用第一个：", csv_files[0].name)
    return csv_files[0]


def guess_column(columns, candidates):
    """
    根据候选列名猜测真实列名
    """
    for c in candidates:
        if c in columns:
            return c
    return None


def load_dataframe(dataset_dir: Path) -> Tuple[pd.DataFrame, str, str]:
    """
    读取 csv，并自动猜测:
    - 图片 id 列
    - 标签列
    返回:
        df, id_col, label_col
    """
    csv_path = find_csv_file(dataset_dir)
    df = pd.read_csv(csv_path)

    # 你这里的数据集可能叫 style.csv / styles.csv，列名也可能略有差异
    id_candidates = ["id", "image_id", "image", "imageId", "productId"]
    label_candidates = ["new_label", "label", "category", "subCategory", "articleType", "masterCategory"]

    id_col = guess_column(df.columns, id_candidates)
    label_col = guess_column(df.columns, label_candidates)

    if id_col is None:
        raise ValueError(
            f"没自动找到图片 id 列。当前列名为：{df.columns.tolist()}"
        )

    if label_col is None:
        raise ValueError(
            f"没自动找到标签列。当前列名为：{df.columns.tolist()}"
        )

    return df, id_col, label_col


def build_image_path(image_dir: Path, image_id) -> Path:
    """
    根据图片 id 拼接图片路径
    默认格式: images/12345.jpg
    """
    try:
        image_id = int(image_id)
        return image_dir / f"{image_id}.jpg"
    except Exception:
        # 如果 id 本身就是字符串文件名，就直接拼
        return image_dir / str(image_id)


def prepare_dataframe(dataset_dir: Path) -> Tuple[pd.DataFrame, Dict[str, int], Dict[int, str]]:
    """
    读取并清洗数据，生成:
    - image_path
    - label_id
    返回:
        df, label2idx, idx2label
    """
    image_dir = dataset_dir / "images"
    if not image_dir.exists():
        raise FileNotFoundError(f"没有找到图片文件夹: {image_dir}")

    df, id_col, label_col = load_dataframe(dataset_dir)

    # 构造图片路径
    df["image_path"] = df[id_col].apply(lambda x: build_image_path(image_dir, x))
    df["exists"] = df["image_path"].apply(lambda p: p.exists())

    # 只保留图片真实存在的样本
    df = df[df["exists"]].copy()

    # 去掉空标签
    df = df.dropna(subset=[label_col]).copy()

    # 标签转字符串，防止奇怪类型问题
    df["label_name"] = df[label_col].astype(str)

    # 建立标签映射
    classes = sorted(df["label_name"].unique().tolist())
    label2idx = {name: idx for idx, name in enumerate(classes)}
    idx2label = {idx: name for name, idx in label2idx.items()}

    df["label_id"] = df["label_name"].map(label2idx)

    print("=" * 60)
    print("数据集清洗完成")
    print("样本数:", len(df))
    print("类别数:", len(classes))
    print("类别映射:", label2idx)
    print("各类别数量:")
    print(df["label_name"].value_counts())
    print("=" * 60)

    return df, label2idx, idx2label


# =========================
# 2. Dataset 类
# =========================

class FashionDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Optional[Callable] = None,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        label = int(row["label_id"])

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# =========================
# 3. 划分训练/测试集
# =========================

def split_dataframe(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    按 8:2 划分，并且按标签分层抽样
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label_id"]
    )
    return train_df, test_df


# =========================
# 4. 创建 DataLoader
# =========================

def build_dataloaders(
    dataset_dir: str,
    train_transform: Optional[Callable],
    test_transform: Optional[Callable],
    batch_size: int = 16,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, Dict[str, int], Dict[int, str]]:
    """
    给训练脚本直接调用
    """
    dataset_dir = Path(dataset_dir)
    df, label2idx, idx2label = prepare_dataframe(dataset_dir)
    train_df, test_df = split_dataframe(df)

    train_dataset = FashionDataset(train_df, transform=train_transform)
    test_dataset = FashionDataset(test_df, transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader, label2idx, idx2label


# =========================
# 5. 单独运行时做检查
# =========================

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dataset_dir = root / "dataset2"

    df, label2idx, idx2label = prepare_dataframe(dataset_dir)
    train_df, test_df = split_dataframe(df)

    print("训练集大小:", len(train_df))
    print("测试集大小:", len(test_df))

    print("\n训练集类别分布:")
    print(train_df["label_name"].value_counts())

    print("\n测试集类别分布:")
    print(test_df["label_name"].value_counts())

    print("\n前3条样本预览:")
    print(df[["image_path", "label_name", "label_id"]].head(3))