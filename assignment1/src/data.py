from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
from pandas import DataFrame, read_csv

DATA_URL: str = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"


class JenaClimate:
    def __init__(self, data_dir: str = "data") -> None:
        self.data_dir: Path = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.zip_path: Path = self.data_dir / "jena_climate_2009_2016.csv.zip"
        self.csv_path: Path = self.data_dir / "jena_climate_2009_2016.csv"
        if not self.csv_path.exists():
            try:
                urlretrieve(DATA_URL, self.zip_path)
                with ZipFile(self.zip_path) as archive:
                    archive.extractall(self.data_dir)
            finally:
                self.zip_path.unlink(missing_ok=True)
        self.df: DataFrame = read_csv(self.csv_path)
        self.df = self.df.iloc[::6].reset_index(drop=True)
        self.df = self.df.replace(-9999.0, 0.0)


if __name__ == "__main__":
    data = JenaClimate()
    
