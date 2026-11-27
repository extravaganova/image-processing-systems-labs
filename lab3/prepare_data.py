import shutil
import random
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
F360_DIR = BASE_DIR / "_tmp_fruits360" / "Training"
FRUIT8_DIR = BASE_DIR / "_raw_datasets" / "fruit8" / "80_percent"
F30_DIR = BASE_DIR / "_raw_datasets" / "fruits30" / "FruitImageDataset"

DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

CLASSES = ["apple", "banana", "orange"]


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def collect_and_split():
    random.seed(42)

    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls in CLASSES:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)

    # 1. Сбор Домена 1 (Fruits-360, студийный белый фон) - по 300 на класс
    f360_map = {
        "apple": ["Apple Red 1", "Apple Golden 1"],
        "banana": ["Banana 1", "Banana 2"],
        "orange": ["Orange 1", "Orange 2"],
    }

    # 2. Сбор Домена 2 (Fruit8, реальные условия)
    f8_map = {
        "apple": ["apple - red", "apple - green"],
        "banana": ["banana"],
        "orange": ["navel orange"],
    }

    print("--- Формирование мультидоменной выборки (Train / Val) ---")
    for cls in CLASSES:
        f360_files = []
        for sub in f360_map[cls]:
            folder = F360_DIR / sub
            if folder.exists():
                f360_files.extend([f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        random.shuffle(f360_files)
        f360_selected = f360_files[:300]

        f8_files = []
        for sub in f8_map[cls]:
            folder = FRUIT8_DIR / sub
            if folder.exists():
                f8_files.extend([f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        random.shuffle(f8_files)

        # Стратифицированное разбиение 80/20 для каждого домена отдельно
        for domain_name, files in [("f360", f360_selected), ("fruit8", f8_files)]:
            valid_files = [f for f in files if is_valid_image(f)]
            split_idx = int(0.8 * len(valid_files))
            train_files = valid_files[:split_idx]
            val_files = valid_files[split_idx:]

            for idx, src in enumerate(train_files):
                dst = TRAIN_DIR / cls / f"{domain_name}_{cls}_{idx:04d}{src.suffix.lower()}"
                shutil.copy2(src, dst)

            for idx, src in enumerate(val_files):
                dst = VAL_DIR / cls / f"{domain_name}_{cls}_{idx:04d}{src.suffix.lower()}"
                shutil.copy2(src, dst)

        n_train = len(list((TRAIN_DIR / cls).glob("*")))
        n_val = len(list((VAL_DIR / cls).glob("*")))
        print(f"  Класс {cls:6s}: Train = {n_train}, Val = {n_val}")

    # 3. Сбор Независимого Теста (Домен 3: VinayHajare/Fruits-30)
    print("\n--- Формирование независимого теста (Fruits-30) ---")
    f30_map = {
        "apple": "apples",
        "banana": "bananas",
        "orange": "oranges",
    }
    total_test = 0
    for cls, sub in f30_map.items():
        folder = F30_DIR / sub
        files = [f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        cnt = 0
        for idx, src in enumerate(files):
            if is_valid_image(src):
                dst = TEST_DIR / cls / f"fruits30_{cls}_{idx:04d}.jpg"
                with Image.open(src) as img:
                    img.convert("RGB").save(dst, "JPEG", quality=95)
                cnt += 1
        total_test += cnt
        print(f"  Класс {cls:6s}: Test = {cnt}")
    print(f"Всего в независимом тесте: {total_test} изображений (требуется >= 50).")


if __name__ == "__main__":
    collect_and_split()
