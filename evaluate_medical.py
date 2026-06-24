"""
跨域评估：用 MVTec AD 训练的 MAE 模型在医学图像(HS-CMU)上测试
=============================================================
思路: 如果模型只在工业零件上训练，它对医学图像的重建误差会偏大。
     比较 MVTec 正常/异常 vs 医学图像的重建误差分布。
"""

import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

BASE_DIR = r"C:\Users\hyh\OneDrive\桌面\期末作业"
MEDICAL_DIR = os.path.join(BASE_DIR, "HS-CMU")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MVTEC_DIR = os.path.join(BASE_DIR, "mvtec_ad")
RESULT_DIR = os.path.join(BASE_DIR, "results", "medical_eval")
os.makedirs(RESULT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

# ── 导入模型 ──
from mae_defect_detection import MAE, MVTecDataset, compute_auroc, compute_pixel_auroc

TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_mae_models():
    """加载所有已训练的 MAE 模型"""
    models = {}
    for fname in sorted(os.listdir(MODEL_DIR)):
        if fname.startswith("mae_") and fname.endswith(".pt"):
            cat = fname[4:-3]
            mae = MAE(img_size=224, patch_size=16, enc_embed_dim=384, enc_depth=12,
                      enc_heads=6, dec_embed_dim=192, dec_depth=4, dec_heads=3,
                      mlp_ratio=4, mask_ratio=0.75).to(DEVICE)
            mae.load_state_dict(torch.load(os.path.join(MODEL_DIR, fname),
                                map_location=DEVICE, weights_only=True))
            mae.eval()
            models[cat] = mae
    print(f"加载了 {len(models)} 个 MAE 模型: {list(models.keys())}")
    return models


def load_medical_images():
    """加载所有医学图像和标签"""
    img_dir = os.path.join(MEDICAL_DIR, "image")
    label_dir = os.path.join(MEDICAL_DIR, "label")
    images = []
    labels = []

    for fname in sorted(os.listdir(img_dir)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(img_dir, fname)
            label_path = os.path.join(label_dir, fname.replace('.jpg', '.txt').replace('.jpeg', '.txt'))

            # 读取标签: 每行 class_id x y w h
            has_finding = False
            finding_classes = []
            if os.path.exists(label_path):
                with open(label_path) as f:
                    lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        has_finding = True
                        for line in lines:
                            parts = line.split()
                            if parts:
                                finding_classes.append(int(parts[0]))

            images.append(img_path)
            labels.append({
                'has_finding': has_finding,
                'num_findings': len(finding_classes),
                'classes': finding_classes,
                'label_file': label_path,
            })

    print(f"加载了 {len(images)} 张医学图像")
    print(f"  有病灶: {sum(1 for l in labels if l['has_finding'])} 张")
    print(f"  无病灶: {sum(1 for l in labels if not l['has_finding'])} 张")

    # 类别分布
    class_counts = {}
    for l in labels:
        for c in l['classes']:
            class_counts[c] = class_counts.get(c, 0) + 1
    print(f"  病灶类别分布: {class_counts}")
    return images, labels


@torch.no_grad()
def compute_reconstruction_errors(models, image_paths, max_images=None):
    """计算每张图像在每个模型上的重建误差"""
    if max_images:
        image_paths = image_paths[:max_images]

    results = {cat: [] for cat in models}

    for img_path in tqdm(image_paths, desc="重建误差计算"):
        try:
            img = Image.open(img_path).convert('RGB')
            tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)

            for cat, model in models.items():
                pred = model.reconstruct(tensor)
                mse = float(F.mse_loss(pred, tensor).item())
                results[cat].append(mse)
        except Exception as e:
            for cat in models:
                results[cat].append(np.nan)

    return results


@torch.no_grad()
def compute_mvtec_baselines(models, max_per_cat=50):
    """在 MVTec AD 正常/异常测试样本上计算基线重建误差"""
    baselines = {}
    for cat, model in models.items():
        dataset = MVTecDataset(cat, mode='test', img_size=IMG_SIZE)
        normal_errors = []
        anomaly_errors = []

        for i in tqdm(range(min(len(dataset), max_per_cat * 2)), desc=f"MVTec baseline [{cat}]", leave=False):
            item = dataset[i]
            img = item['image'].unsqueeze(0).to(DEVICE)
            pred = model.reconstruct(img)
            mse = float(F.mse_loss(pred, img).item())
            if item['label'] == 0:
                normal_errors.append(mse)
            else:
                anomaly_errors.append(mse)

        baselines[cat] = {
            'normal_mean': np.mean(normal_errors),
            'normal_std': np.std(normal_errors),
            'anomaly_mean': np.mean(anomaly_errors),
            'anomaly_std': np.std(anomaly_errors),
        }
    return baselines


def evaluate_and_report(models, medical_errors, labels, baselines):
    """评估并生成报告"""
    print("\n" + "=" * 80)
    print("跨域评估报告: MVTec AD 模型 → HS-CMU 医学图像")
    print("=" * 80)

    # ── 1. 每个模型的平均重建误差 ──
    print("\n【1. 各类别模型在医学图像上的平均重建误差】")
    print(f"{'MVTec模型':<15} {'医学图像MSE':<15} {'MVTec正常MSE':<15} {'MVTec异常MSE':<15} {'医学/正常比':<12}")
    print("-" * 72)
    for cat in sorted(medical_errors.keys()):
        med_mean = np.nanmean(medical_errors[cat])
        n_mean = baselines[cat]['normal_mean']
        a_mean = baselines[cat]['anomaly_mean']
        ratio = med_mean / n_mean if n_mean > 0 else 0
        print(f"{cat:<15} {med_mean:<15.6f} {n_mean:<15.6f} {a_mean:<15.6f} {ratio:<12.2f}x")

    # ── 2. "最佳匹配" — 哪个MVTec模型重建误差最低 ──
    print("\n【2. 每张医学图像的最佳匹配 MVTec 类别 (最低重建误差)】")
    n_imgs = len(next(iter(medical_errors.values())))
    best_counts = {}
    for i in range(n_imgs):
        errors = {cat: medical_errors[cat][i] for cat in medical_errors}
        best_cat = min(errors, key=errors.get)
        best_counts[best_cat] = best_counts.get(best_cat, 0) + 1

    for cat in sorted(best_counts.keys(), key=lambda c: best_counts[c], reverse=True):
        pct = best_counts[cat] / n_imgs * 100
        bar = "█" * int(pct / 2)
        print(f"  {cat:<15} {best_counts[cat]:>5} 张 ({pct:5.1f}%) {bar}")

    # ── 3. 按病灶类别分组的重建误差 ──
    print("\n【3. 按病灶类别分组的重建误差 (使用全部15个模型的平均)】")
    # 对每张图像，计算所有模型重建误差的中位数
    all_med_errors = []
    for i in range(n_imgs):
        errs = [medical_errors[cat][i] for cat in medical_errors]
        all_med_errors.append(np.median(errs))

    # 按病灶类别分组
    class_errors = {}
    for i, label in enumerate(labels[:n_imgs]):
        for c in label['classes']:
            if c not in class_errors:
                class_errors[c] = []
            class_errors[c].append(all_med_errors[i])
        # 也统计总的
        if 'all' not in class_errors:
            class_errors['all'] = []
        class_errors['all'].append(all_med_errors[i])

    print(f"{'病灶类别':<10} {'图像数':<8} {'平均MSE':<12} {'标准差':<10}")
    print("-" * 42)
    for c in sorted(class_errors.keys(), key=lambda x: len(class_errors[x]) if x != 'all' else 0, reverse=True):
        if c == 'all':
            continue
        vals = class_errors[c]
        print(f"  Class {c:<5} {len(vals):<8} {np.mean(vals):<12.6f} {np.std(vals):<10.6f}")
    print(f"  {'全部':<10} {len(class_errors['all']):<8} {np.mean(class_errors['all']):<12.6f} {np.std(class_errors['all']):<10.6f}")

    # ── 4. 按病灶数量分组的重建误差 ──
    print("\n【4. 按病灶数量分组的重建误差】")
    count_errors = {}
    for i, label in enumerate(labels[:n_imgs]):
        n = label['num_findings']
        bucket = min(n, 5)  # 5+ grouped together
        key = f"{bucket}个" if bucket < 5 else "5+个"
        if key not in count_errors:
            count_errors[key] = []
        count_errors[key].append(all_med_errors[i])

    for key in sorted(count_errors.keys(), key=lambda k: int(k.replace('个','').replace('+',''))):
        vals = count_errors[key]
        print(f"  {key:<8} {len(vals):>5} 张  平均MSE: {np.mean(vals):.6f} ± {np.std(vals):.6f}")

    # ── 5. 统计分析 ──
    print("\n【5. 统计分析】")
    # 找最低和最高重建误差的图像
    sorted_indices = np.argsort(all_med_errors)
    print(f"  重建误差最低 (最像工业零件):")
    for rank, idx in enumerate(sorted_indices[:3]):
        fname = os.path.basename(images[idx])
        print(f"    #{rank+1}: {fname}  MSE={all_med_errors[idx]:.6f}  "
              f"病灶数={labels[idx]['num_findings']}")

    print(f"  重建误差最高 (最不像工业零件):")
    for rank, idx in enumerate(sorted_indices[-3:]):
        fname = os.path.basename(images[idx])
        print(f"    #{rank+1}: {fname}  MSE={all_med_errors[idx]:.6f}  "
              f"病灶数={labels[idx]['num_findings']}")

    # ── 6. 域偏移量化 ──
    print("\n【6. 域偏移量化】")
    med_avg = np.mean(all_med_errors)
    # 所有MVtec类别的正常均值
    mvtec_normal_avg = np.mean([baselines[c]['normal_mean'] for c in baselines])
    mvtec_anomaly_avg = np.mean([baselines[c]['anomaly_mean'] for c in baselines])
    print(f"  MVTec 正常样本平均重建误差: {mvtec_normal_avg:.6f}")
    print(f"  MVTec 异常样本平均重建误差: {mvtec_anomaly_avg:.6f}")
    print(f"  医学图像平均重建误差:       {med_avg:.6f}")
    print(f"  域偏移倍数 (医学/vs MVTec正常): {med_avg/mvtec_normal_avg:.2f}x")
    print(f"  域偏移倍数 (医学/vs MVTec异常): {med_avg/mvtec_anomaly_avg:.2f}x")

    return all_med_errors


if __name__ == "__main__":
    print("=" * 60)
    print("跨域评估: MVTec AD → HS-CMU 医学图像")
    print("=" * 60)

    # 1. 加载模型
    print("\n[1/4] 加载 MAE 模型...")
    models = load_mae_models()

    # 2. 加载医学图像
    print("\n[2/4] 加载医学图像...")
    images, labels = load_medical_images()

    # 3. 计算 MVTec 基线 (采样)
    print("\n[3/4] 计算 MVTec 基线...")
    baselines = compute_mvtec_baselines(models, max_per_cat=60)

    # 4. 计算医学图像重建误差 (采样100张加快速度)
    print("\n[4/4] 计算医学图像重建误差 (采样 200 张)...")
    sample_size = min(200, len(images))
    medical_errors = compute_reconstruction_errors(models, images, max_images=sample_size)

    # 5. 报告
    all_errors = evaluate_and_report(models, medical_errors, labels, baselines)

    print(f"\n评估完成! 结果保存在: {RESULT_DIR}")
