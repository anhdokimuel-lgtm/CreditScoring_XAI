import pickle
from pathlib import Path


class FileUtil:
    @staticmethod
    def save_model(model, filename: str | Path) -> bool:
        try:
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
            return True
        except Exception as e:
            print(f"Loi khi luu file {filename}: {e}")
            return False

    @staticmethod
    def load_model(filename: str | Path):
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(f"Khong tim thay file model: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    test_path = Path(__file__).resolve().parent / "test_model.pkl"
    sample_obj = {"model_name": "credit_scoring_test", "version": 1.0}
    if FileUtil.save_model(sample_obj, test_path):
        loaded = FileUtil.load_model(test_path)
        print("Test load thanh cong:", loaded)
        test_path.unlink(missing_ok=True)