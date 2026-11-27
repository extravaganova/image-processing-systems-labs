from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

from train import SimpleFruitCNN

BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "data" / "test"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, model_name, weights_path, img_size, cm_filename, cmap="Blues", save_samples=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_ds = datasets.ImageFolder(TEST_DIR, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=16, shuffle=False)
    class_names = test_ds.classes

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean() * 100

    print(f"\n=== РЕЗУЛЬТАТЫ {model_name} НА НЕЗАВИСИМОМ ТЕСТЕ (Fruits-30, {len(test_ds)} фото) ===")
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4, zero_division=0)
    print(report)

    report_file = RESULTS_DIR / f"{model_name.lower().replace(' ', '_').replace('-', '')}_test_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Матрица ошибок {model_name} (Точность {acc:.1f}%)")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / cm_filename, dpi=300)
    plt.close()

    if save_samples:
        np.random.seed(42)
        plt.figure(figsize=(12, 12))
        indices = np.random.choice(len(test_ds), min(16, len(test_ds)), replace=False)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        for i, idx in enumerate(indices):
            tensor, true_lbl = test_ds[idx]
            with torch.no_grad():
                pred_lbl = model(tensor.unsqueeze(0).to(device)).argmax(1).item()

            img_np = tensor.permute(1, 2, 0).numpy() * std + mean
            img_np = np.clip(img_np, 0, 1)

            plt.subplot(4, 4, i + 1)
            plt.imshow(img_np)
            color = "green" if pred_lbl == true_lbl else "red"
            plt.title(f"Истина: {class_names[true_lbl]}\nПредсказано: {class_names[pred_lbl]}",
                      color=color, fontsize=10)
            plt.axis("off")

        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "resnet_test_samples.png", dpi=300)
        plt.close()


def main():
    # 1. Тест SimpleFruitCNN
    cnn = SimpleFruitCNN(num_classes=3)
    evaluate_model(
        cnn, "SimpleFruitCNN",
        RESULTS_DIR / "best_cnn.pth",
        img_size=(128, 128),
        cm_filename="cnn_test_cm.png",
        cmap="Greens",
        save_samples=False
    )

    # 2. Тест ResNet-18
    resnet = models.resnet18()
    resnet.fc = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(resnet.fc.in_features, 3))
    evaluate_model(
        resnet, "ResNet-18",
        RESULTS_DIR / "resnet18_best.pth",
        img_size=(224, 224),
        cm_filename="resnet_test_cm.png",
        cmap="Blues",
        save_samples=True
    )


if __name__ == "__main__":
    main()
