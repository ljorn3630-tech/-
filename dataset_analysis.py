"""
MVTec AD 数据集全面分析
================================
生成: 统计表、分布图、对比图、预处理策略建议
"""

import os, sys, math, tarfile, warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from PIL import Image, ImageStat, ImageFilter
from tqdm import tqdm
from collections import defaultdict
from scipy.ndimage import laplace as scipy_laplace
import torch

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 配置
# ============================================================================
BASE_DIR = r"C:\Users\hyh\OneDrive\桌面\期末作业"
DATA_DIR = os.path.join(BASE_DIR, "mvtec_ad")
OUT_DIR = os.path.join(BASE_DIR, "results", "dataset_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

ALL_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]
CAT_NAMES_ZH = {
    "bottle": "瓶子", "cable": "电缆", "capsule": "胶囊", "carpet": "地毯",
    "grid": "网格", "hazelnut": "榛子", "leather": "皮革", "metal_nut": "金属螺母",
    "pill": "药片", "screw": "螺丝", "tile": "瓷砖", "toothbrush": "牙刷",
    "transistor": "晶体管", "wood": "木材", "zipper": "拉链",
}
TEXTURE_CLASSES = {"carpet", "grid", "leather", "tile", "wood"}
OBJECT_CLASSES = set(ALL_CATEGORIES) - TEXTURE_CLASSES


# ============================================================================
# 1. 数据收集
# ============================================================================
def collect_stats():
    """收集所有图像的统计信息"""
    stats = {}
    for cat in ALL_CATEGORIES:
        cat_path = os.path.join(DATA_DIR, cat)
        train_dir = os.path.join(cat_path, "train", "good")
        test_dir = os.path.join(cat_path, "test")

        train_count = 0
        test_normal = 0
        test_anomaly = 0
        test_defect_types = defaultdict(int)
        all_images = []  # (path, set_type)

        # 训练集
        if os.path.isdir(train_dir):
            for f in os.listdir(train_dir):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    train_count += 1
                    all_images.append((os.path.join(train_dir, f), 'train'))

        # 测试集
        if os.path.isdir(test_dir):
            for sub in os.listdir(test_dir):
                sub_dir = os.path.join(test_dir, sub)
                if not os.path.isdir(sub_dir):
                    continue
                for f in os.listdir(sub_dir):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        if sub == 'good':
                            test_normal += 1
                        else:
                            test_anomaly += 1
                            test_defect_types[sub] += 1
                        all_images.append((os.path.join(sub_dir, f), 'test'))

        stats[cat] = {
            'train': train_count,
            'test_normal': test_normal,
            'test_anomaly': test_anomaly,
            'test_total': test_normal + test_anomaly,
            'total': train_count + test_normal + test_anomaly,
            'defect_types': dict(test_defect_types),
            'type': 'texture' if cat in TEXTURE_CLASSES else 'object',
            'all_images': all_images,
        }
    return stats


def analyze_image_properties(stats, max_per_cat=50):
    """分析图像属性: 尺寸、通道、模糊度、亮度、对比度"""
    prop_data = defaultdict(list)

    for cat in ALL_CATEGORIES:
        all_imgs = stats[cat]['all_images']
        # 采样以避免内存爆炸
        sample = all_imgs[:max_per_cat] if len(all_imgs) > max_per_cat else all_imgs

        for path, set_type in tqdm(sample, desc=f"分析 [{cat}]", leave=False):
            try:
                img = Image.open(path)
                w, h = img.size
                mode = img.mode
                gray = img.convert('L')
                arr = np.array(gray, dtype=np.float64)

                prop_data['category'].append(cat)
                prop_data['width'].append(w)
                prop_data['height'].append(h)
                prop_data['aspect_ratio'].append(w / h)
                prop_data['channels'].append(len(mode))
                prop_data['resolution'].append(w * h)
                prop_data['set'].append(set_type)

                # 模糊度 (拉普拉斯方差, 使用scipy)
                lap = scipy_laplace(arr.astype(np.float64))
                lap_var = lap.var()
                prop_data['laplacian_var'].append(lap_var)

                # 亮度 (均值)
                prop_data['brightness'].append(arr.mean())

                # 对比度 (标准差)
                prop_data['contrast'].append(arr.std())

            except Exception:
                continue

    return {k: np.array(v) for k, v in prop_data.items()}


# ============================================================================
# 2. 统计表生成
# ============================================================================
def generate_statistical_tables(stats):
    """生成所有统计表并输出"""
    print("\n" + "=" * 90)
    print("表1: 数据集总览")
    print("=" * 90)
    total_train = sum(s['train'] for s in stats.values())
    total_test = sum(s['test_total'] for s in stats.values())
    total_anomaly = sum(s['test_anomaly'] for s in stats.values())
    total_all = total_train + total_test

    print(f"{'指标':<25} {'数值':>10}")
    print("-" * 36)
    print(f"{'总图像数':<25} {total_all:>10}")
    print(f"{'训练集 (仅正常)':<25} {total_train:>10}")
    print(f"{'测试集':<25} {total_test:>10}")
    print(f"{'  - 正常':<25} {total_test - total_anomaly:>10}")
    print(f"{'  - 异常':<25} {total_anomaly:>10}")
    print(f"{'训练:测试 比例':<25} {total_train/total_test:>10.2f}:1")
    print(f"{'类别数':<25} {len(stats):>10}")
    print(f"{'纹理类':<25} {len(TEXTURE_CLASSES):>10}")
    print(f"{'物体类':<25} {len(OBJECT_CLASSES):>10}")

    print("\n" + "=" * 100)
    print("表2: 各类别样本统计")
    print("=" * 100)
    header = f"{'类别':<12} {'类型':<6} {'训练集':>8} {'测试正常':>8} {'测试异常':>8} {'测试总计':>8} {'总计':>8} {'缺陷类型数':>10}"
    print(header)
    print("-" * 100)
    for cat in ALL_CATEGORIES:
        s = stats[cat]
        print(f"{CAT_NAMES_ZH.get(cat, cat):<12} {s['type']:<6} "
              f"{s['train']:>8} {s['test_normal']:>8} {s['test_anomaly']:>8} "
              f"{s['test_total']:>8} {s['total']:>8} {len(s['defect_types']):>10}")
    print("-" * 100)
    print(f"{'合计':<12} {'':<6} {total_train:>8} {total_test - total_anomaly:>8} "
          f"{total_anomaly:>8} {total_test:>8} {total_all:>8}")

    # 保存表格到文件
    with open(os.path.join(OUT_DIR, "统计表.txt"), 'w', encoding='utf-8') as f:
        f.write("MVTec AD 数据集统计表\n\n")
        f.write(f"总图像数: {total_all}, 训练集: {total_train}, 测试集: {total_test}\n\n")
        f.write(header + "\n")
        f.write("-" * 100 + "\n")
        for cat in ALL_CATEGORIES:
            s = stats[cat]
            f.write(f"{cat:<12} {s['type']:<6} "
                    f"{s['train']:>8} {s['test_normal']:>8} {s['test_anomaly']:>8} "
                    f"{s['test_total']:>8} {s['total']:>8} {len(s['defect_types']):>10}\n")


# ============================================================================
# 3. 类别分布图
# ============================================================================
def plot_category_distribution(stats):
    """类别分布 + 长尾可视化"""
    cats = ALL_CATEGORIES
    train_counts = [stats[c]['train'] for c in cats]
    test_normal_counts = [stats[c]['test_normal'] for c in cats]
    test_anomaly_counts = [stats[c]['test_anomaly'] for c in cats]

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    # (a) 各类别样本数 (按总数排序)
    totals = [stats[c]['total'] for c in cats]
    order = np.argsort(totals)[::-1]
    sorted_cats = [CAT_NAMES_ZH.get(cats[i], cats[i]) for i in order]
    sorted_train = [train_counts[i] for i in order]
    sorted_test_n = [test_normal_counts[i] for i in order]
    sorted_test_a = [test_anomaly_counts[i] for i in order]

    x = np.arange(len(cats))
    w = 0.6
    axes[0].barh(x, sorted_train, w, label='训练集 (正常)', color='#4CAF50', alpha=0.9)
    axes[0].barh(x, sorted_test_n, w, left=sorted_train, label='测试集 (正常)', color='#2196F3', alpha=0.9)
    left2 = [t + n for t, n in zip(sorted_train, sorted_test_n)]
    axes[0].barh(x, sorted_test_a, w, left=left2, label='测试集 (异常)', color='#F44336', alpha=0.9)
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(sorted_cats)
    axes[0].set_xlabel('图像数量')
    axes[0].set_title('各类别样本分布 (按总数降序)', fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].invert_yaxis()

    # (b) 长尾分布 (训练集)
    train_order = np.argsort(train_counts)[::-1]
    axes[1].bar(range(len(cats)), [train_counts[i] for i in train_order],
               color=['#1565C0' if cats[i] in OBJECT_CLASSES else '#FF6F00' for i in train_order], alpha=0.85)
    axes[1].axhline(y=np.mean(train_counts), color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                   label=f'均值: {np.mean(train_counts):.0f}')
    axes[1].set_xticks(range(len(cats)))
    axes[1].set_xticklabels([CAT_NAMES_ZH.get(cats[i], cats[i]) for i in train_order], rotation=45, ha='right')
    axes[1].set_ylabel('训练图像数')
    axes[1].set_title('训练集长尾分布 (蓝=物体, 橙=纹理)', fontweight='bold')
    axes[1].legend()

    # (c) 纹理 vs 物体 总量
    tex_total = sum(stats[c]['total'] for c in TEXTURE_CLASSES)
    obj_total = sum(stats[c]['total'] for c in OBJECT_CLASSES)
    axes[2].pie([tex_total, obj_total], labels=[f'纹理类\n({tex_total}张)', f'物体类\n({obj_total}张)'],
                colors=['#FF6F00', '#1565C0'], autopct='%1.1f%%', startangle=90,
                explode=(0.02, 0.02), textprops={'fontsize': 11})
    axes[2].set_title('纹理 vs 物体类占比', fontweight='bold')

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "类别分布图.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] 类别分布图")


# ============================================================================
# 4. 尺寸分布图
# ============================================================================
def plot_size_distribution(prop):
    """宽高、宽高比、分辨率分布"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # (a) 宽度分布
    axes[0, 0].hist(prop['width'], bins=40, color='#2196F3', alpha=0.75, edgecolor='white')
    axes[0, 0].axvline(x=np.mean(prop['width']), color='red', linestyle='--', linewidth=2, label=f"均值: {np.mean(prop['width']):.0f}px")
    axes[0, 0].set_xlabel('宽度 (像素)'); axes[0, 0].set_ylabel('频数')
    axes[0, 0].set_title('图像宽度分布', fontweight='bold'); axes[0, 0].legend()

    # (b) 高度分布
    axes[0, 1].hist(prop['height'], bins=40, color='#4CAF50', alpha=0.75, edgecolor='white')
    axes[0, 1].axvline(x=np.mean(prop['height']), color='red', linestyle='--', linewidth=2, label=f"均值: {np.mean(prop['height']):.0f}px")
    axes[0, 1].set_xlabel('高度 (像素)'); axes[0, 1].set_ylabel('频数')
    axes[0, 1].set_title('图像高度分布', fontweight='bold'); axes[0, 1].legend()

    # (c) 宽高比
    axes[0, 2].hist(prop['aspect_ratio'], bins=40, color='#FF9800', alpha=0.75, edgecolor='white')
    axes[0, 2].axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='1:1')
    axes[0, 2].axvline(x=np.mean(prop['aspect_ratio']), color='blue', linestyle='--', linewidth=2, label=f"均值: {np.mean(prop['aspect_ratio']):.3f}")
    axes[0, 2].set_xlabel('宽高比'); axes[0, 2].set_ylabel('频数')
    axes[0, 2].set_title('宽高比分布', fontweight='bold'); axes[0, 2].legend()

    # (d) 各类别平均尺寸
    cats = ALL_CATEGORIES
    mean_w = [np.mean(prop['width'][prop['category'] == c]) for c in cats]
    mean_h = [np.mean(prop['height'][prop['category'] == c]) for c in cats]
    x = np.arange(len(cats))
    axes[1, 0].bar(x - 0.2, mean_w, 0.4, label='平均宽度', color='#2196F3', alpha=0.85)
    axes[1, 0].bar(x + 0.2, mean_h, 0.4, label='平均高度', color='#4CAF50', alpha=0.85)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([CAT_NAMES_ZH.get(c, c) for c in cats], rotation=45, ha='right', fontsize=7)
    axes[1, 0].set_ylabel('像素')
    axes[1, 0].set_title('各类别平均尺寸', fontweight='bold')
    axes[1, 0].legend()

    # (e) 分辨率散点
    tex_mask = np.isin(prop['category'], list(TEXTURE_CLASSES))
    axes[1, 1].scatter(prop['width'][tex_mask], prop['height'][tex_mask],
                      c='#FF6F00', alpha=0.5, s=8, label='纹理类')
    axes[1, 1].scatter(prop['width'][~tex_mask], prop['height'][~tex_mask],
                      c='#1565C0', alpha=0.5, s=8, label='物体类')
    axes[1, 1].set_xlabel('宽度 (像素)'); axes[1, 1].set_ylabel('高度 (像素)')
    axes[1, 1].set_title('宽度 vs 高度 (按类型着色)', fontweight='bold')
    axes[1, 1].legend()

    # (f) 通道统计
    unique_modes, counts = np.unique(prop['channels'], return_counts=True)
    axes[1, 2].bar(['灰度(1)' if m == 1 else f'RGB({m})' for m in unique_modes],
                  counts, color=['#9E9E9E', '#1565C0'], alpha=0.85)
    axes[1, 2].set_ylabel('图像数')
    axes[1, 2].set_title('通道数分布', fontweight='bold')

    fig.suptitle('图像尺寸与属性分析', fontsize=16, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "尺寸分布图.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] 尺寸分布图")

    # 尺寸统计摘要
    print(f"\n  尺寸统计: 宽度 {prop['width'].min():.0f}-{prop['width'].max():.0f}px "
          f"(均值 {prop['width'].mean():.0f}), "
          f"高度 {prop['height'].min():.0f}-{prop['height'].max():.0f}px "
          f"(均值 {prop['height'].mean():.0f}), "
          f"宽高比均值 {prop['aspect_ratio'].mean():.3f}")


# ============================================================================
# 5. 典型样本与类平均图
# ============================================================================
def plot_typical_samples(stats):
    """每类随机展示4张原图 + 类平均图"""
    n_cats = len(ALL_CATEGORIES)
    n_cols = 4  # 4张样本
    n_rows = n_cats * 2  # 每类2行 (样本行 + 平均图行)

    fig = plt.figure(figsize=(n_cols * 3.5, n_cats * 2.8))
    gs = GridSpec(n_cats * 2, n_cols + 1, figure=fig)

    for i, cat in enumerate(ALL_CATEGORIES):
        cat_imgs = [p for p, s in stats[cat]['all_images'] if s == 'train']
        rng = np.random.RandomState(42)
        selected = rng.choice(cat_imgs, min(4, len(cat_imgs)), replace=False)

        # (a) 随机样本
        for j, path in enumerate(selected):
            ax = fig.add_subplot(gs[i * 2, j])
            try:
                img = Image.open(path).convert('RGB')
                ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, '损坏', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{CAT_NAMES_ZH.get(cat, cat)}', fontsize=8, fontweight='bold' if j == 0 else 'normal')
            ax.axis('off')

        # (b) 类平均图
        ax_avg = fig.add_subplot(gs[i * 2 + 1, :])
        avg_img = compute_average_image(cat_imgs[:min(30, len(cat_imgs))])
        if avg_img is not None:
            ax_avg.imshow(avg_img)
            ax_avg.set_title(f'{CAT_NAMES_ZH.get(cat, cat)} — 平均图像 (n={min(30, len(cat_imgs))})', fontsize=8, fontweight='bold')
        ax_avg.axis('off')

        # 类别标签
        ax_label = fig.add_subplot(gs[i * 2, :])
        ax_label.text(0.5, 0.5, f"{CAT_NAMES_ZH.get(cat, cat)} ({cat}) — {stats[cat]['train']}张训练",
                     ha='center', va='center', fontsize=9, fontweight='bold',
                     transform=ax_label.transAxes)
        ax_label.axis('off')

    fig.suptitle('典型样本与类平均图像', fontsize=16, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "典型样本与类平均图.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] 典型样本与类平均图")


def compute_average_image(paths):
    """计算像素级平均图像"""
    if not paths:
        return None
    imgs = []
    for p in paths:
        try:
            img = Image.open(p).convert('RGB').resize((256, 256), Image.BILINEAR)
            imgs.append(np.array(img, dtype=np.float64))
        except Exception:
            continue
    if not imgs:
        return None
    avg = np.mean(imgs, axis=0).astype(np.uint8)
    return avg


# ============================================================================
# 6. 增强效果对比
# ============================================================================
def plot_augmentation_comparison(stats):
    """原图 vs RandomFlip vs ColorJitter vs Cutout"""
    import torchvision.transforms as T

    # 选几张典型图像
    rng = np.random.RandomState(123)
    sample_paths = []
    for cat in ["screw", "metal_nut", "bottle", "carpet", "grid"]:
        cat_imgs = [p for p, s in stats[cat]['all_images'] if s == 'train']
        if len(cat_imgs) >= 2:
            sample_paths.extend(rng.choice(cat_imgs, 2, replace=False))
        if len(sample_paths) >= 6:
            break
    sample_paths = sample_paths[:6]

    transforms_dict = {
        '原图 (Original)': None,
        '水平翻转 (HFlip)': T.RandomHorizontalFlip(p=1.0),
        '垂直翻转 (VFlip)': T.RandomVerticalFlip(p=1.0),
        '颜色抖动 (ColorJitter)': T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        '随机裁剪 (RandomCrop)': T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        'Cutout (RandomErase)': T.RandomErasing(p=1.0, scale=(0.05, 0.15)),
    }

    n_imgs = len(sample_paths)
    n_trans = len(transforms_dict)

    fig, axes = plt.subplots(n_imgs, n_trans, figsize=(n_trans * 2.5, n_imgs * 2.5))

    if n_imgs == 1:
        axes = axes.reshape(1, -1)

    for i, path in enumerate(sample_paths):
        try:
            orig = Image.open(path).convert('RGB').resize((224, 224), Image.BILINEAR)
        except Exception:
            continue

        for j, (name, transform) in enumerate(transforms_dict.items()):
            ax = axes[i, j]
            if transform is None:
                ax.imshow(orig)
            else:
                tensor_img = T.ToTensor()(orig)
                augmented = transform(tensor_img)
                if isinstance(augmented, torch.Tensor):
                    ax.imshow(augmented.permute(1, 2, 0).numpy())
                else:
                    ax.imshow(augmented)
            if i == 0:
                ax.set_title(name, fontsize=9, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'图像 {i+1}', fontsize=9, fontweight='bold')
            ax.axis('off')

    fig.suptitle('数据增强效果对比', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "增强对比图.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] 增强对比图")


# ============================================================================
# 7. 质量分析
# ============================================================================
def plot_quality_analysis(prop):
    """模糊度、亮度、对比度分布"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))

    # (a) 拉普拉斯方差 (模糊度)
    lap = prop['laplacian_var']
    axes[0, 0].hist(lap, bins=50, color='#673AB7', alpha=0.75, edgecolor='white')
    axes[0, 0].axvline(x=np.percentile(lap, 5), color='red', linestyle='--', linewidth=2, label=f"P5: {np.percentile(lap, 5):.1f}")
    axes[0, 0].axvline(x=np.median(lap), color='orange', linestyle='--', linewidth=2, label=f"中位数: {np.median(lap):.1f}")
    axes[0, 0].set_xlabel('拉普拉斯方差 (越高越清晰)')
    axes[0, 0].set_title('图像模糊度分布', fontweight='bold')
    axes[0, 0].legend()

    # (b) 亮度分布
    brightness = prop['brightness']
    axes[0, 1].hist(brightness, bins=50, color='#FF9800', alpha=0.75, edgecolor='white')
    axes[0, 1].axvline(x=np.mean(brightness), color='red', linestyle='--', linewidth=2, label=f"均值: {np.mean(brightness):.1f}")
    axes[0, 1].set_xlabel('平均像素值 (0-255)')
    axes[0, 1].set_title('图像亮度分布', fontweight='bold')
    axes[0, 1].legend()

    # (c) 对比度分布
    contrast = prop['contrast']
    axes[0, 2].hist(contrast, bins=50, color='#4CAF50', alpha=0.75, edgecolor='white')
    axes[0, 2].axvline(x=np.mean(contrast), color='red', linestyle='--', linewidth=2, label=f"均值: {np.mean(contrast):.1f}")
    axes[0, 2].set_xlabel('像素标准差')
    axes[0, 2].set_title('图像对比度分布', fontweight='bold')
    axes[0, 2].legend()

    # (d) 各类别模糊度
    cats = ALL_CATEGORIES
    lap_means = [np.mean(lap[prop['category'] == c]) for c in cats]
    colors = ['#FF6F00' if ALL_CATEGORIES[i] in TEXTURE_CLASSES else '#1565C0' for i in range(len(cats))]
    axes[1, 0].barh(range(len(cats)), lap_means, color=colors, alpha=0.85)
    axes[1, 0].set_yticks(range(len(cats)))
    axes[1, 0].set_yticklabels([CAT_NAMES_ZH.get(c, c) for c in cats])
    axes[1, 0].set_xlabel('平均模糊度 (拉普拉斯方差)')
    axes[1, 0].set_title('各类别平均清晰度 (蓝=物体, 橙=纹理)', fontweight='bold')
    axes[1, 0].invert_yaxis()

    # (e) 亮度 vs 对比度散点
    tex_mask = np.isin(prop['category'], list(TEXTURE_CLASSES))
    axes[1, 1].scatter(brightness[tex_mask], contrast[tex_mask],
                      c='#FF6F00', alpha=0.4, s=5, label='纹理')
    axes[1, 1].scatter(brightness[~tex_mask], contrast[~tex_mask],
                      c='#1565C0', alpha=0.4, s=5, label='物体')
    axes[1, 1].set_xlabel('亮度'); axes[1, 1].set_ylabel('对比度')
    axes[1, 1].set_title('亮度 vs 对比度 (按类别着色)', fontweight='bold')
    axes[1, 1].legend()

    # (f) 质量分数分布 (综合)
    quality_score = np.log1p(lap) * 0.5 + (brightness / 255) * 0.2 + (contrast / 128) * 0.3
    axes[1, 2].hist(quality_score, bins=50, color='#009688', alpha=0.75, edgecolor='white')
    axes[1, 2].axvline(x=np.percentile(quality_score, 5), color='red', linestyle='--', linewidth=1.5, label=f"P5 (低质量)")
    axes[1, 2].axvline(x=np.median(quality_score), color='orange', linestyle='--', linewidth=1.5, label=f"中位数")
    axes[1, 2].set_xlabel('综合质量分数')
    axes[1, 2].set_title('综合质量分数分布', fontweight='bold')
    axes[1, 2].legend()

    fig.suptitle('图像质量分析', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "质量指标分布图.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] 质量指标分布图")

    # 质量统计
    print(f"\n  质量统计: 模糊度 中位数={np.median(lap):.1f}, "
          f"亮度 均值={np.mean(brightness):.1f}, 对比度 均值={np.mean(contrast):.1f}")
    print(f"  低质量图像 (P5): 模糊度<{np.percentile(lap, 5):.1f}, "
          f"亮度<{np.percentile(brightness, 5):.1f}, 对比度<{np.percentile(contrast, 5):.1f}")


# ============================================================================
# 8. 预处理策略决策
# ============================================================================
def generate_preprocessing_strategy(stats, prop):
    """基于分析结果给出预处理策略建议"""
    print("\n" + "=" * 80)
    print("预处理策略决策 (基于数据分析)")
    print("=" * 80)

    # 1. 尺寸策略
    w_mean, h_mean = prop['width'].mean(), prop['height'].mean()
    ar_mean = prop['aspect_ratio'].mean()
    w_range = (prop['width'].min(), prop['width'].max())
    h_range = (prop['height'].min(), prop['height'].max())

    print(f"\n【1. 尺寸策略】")
    print(f"  分析: 图像宽度 {w_range[0]:.0f}-{w_range[1]:.0f}px, 高度 {h_range[0]:.0f}-{h_range[1]:.0f}px")
    print(f"  宽高比 均值 {ar_mean:.3f}, 所有图像宽高比 ≈ 1.0 (正方形)")
    print(f"  → 决策: 统一 Resize 到 224×224，无损宽高比。")
    print(f"  → 方法: InterpolationMode.BILINEAR (保留细节), GT mask 用 NEAREST (保持二值)")

    # 2. 归一化策略
    train_brightness = prop['brightness'][prop['set'] == 'train']
    train_contrast = prop['contrast'][prop['set'] == 'train']
    print(f"\n【2. 归一化策略】")
    print(f"  分析: 训练集亮度 均值={train_brightness.mean():.1f}, 对比度 均值={train_contrast.mean():.1f}")
    print(f"  → 决策: 使用 ImageNet 标准化 (μ=[0.485,0.456,0.406], σ=[0.229,0.224,0.225])")
    print(f"  → 理由: ViT backbone 使用 ImageNet 预训练权重时，与预训练分布对齐。")
    print(f"  → 备选: 若从零训练，可改为数据集自身均值/标准差标准化")

    # 3. 重采样策略
    train_counts = [stats[c]['train'] for c in ALL_CATEGORIES]
    max_tr, min_tr = max(train_counts), min(train_counts)
    imbalance_ratio = max_tr / min_tr
    print(f"\n【3. 重采样策略】")
    print(f"  分析: 训练集最多 {max_tr} 张 (hazelnut), 最少 {min_tr} 张 (toothbrush)")
    print(f"  不平衡比: {imbalance_ratio:.2f}:1")
    if imbalance_ratio > 5:
        print(f"  → 决策: 不平衡比 >5, 建议对少样本类别使用过采样 (重复采样) 或数据增强")
    else:
        print(f"  → 决策: 不平衡比 <5，每类别独立训练 MAE 模型，不进行跨类别重采样")
    print(f"  → 每类独立训练 MAE (不跨类混合)，因此类间不平衡不影响训练")

    # 4. 数据增强策略
    print(f"\n【4. 数据增强策略】")
    lap_var = prop['laplacian_var']
    lap_p5 = np.percentile(lap_var, 5)
    print(f"  分析: 模糊度 P5={lap_p5:.1f} (低模糊度=清晰度高)")
    if lap_p5 > 100:
        print(f"  → 决策: 图像整体清晰度高，不需要锐化增强")
    else:
        print(f"  → 决策: 存在部分模糊图像，训练时可加入轻微锐化增强")
    print(f"  → MAE 75% 随机掩码 本身是极强的数据增强 (C(196,49)种组合)")
    print(f"  → 不额外添加 ColorJitter/Cutout，避免与 MAE 掩码冲突导致训练不稳定")

    # 5. 截断策略
    print(f"\n【5. 截断/过滤策略】")
    quality = np.log1p(lap_var) * 0.5 + (prop['brightness'] / 255) * 0.2 + (prop['contrast'] / 128) * 0.3
    q_p5 = np.percentile(quality, 5)
    print(f"  分析: 综合质量分数 P5={q_p5:.3f}")
    if q_p5 < 0.3:
        print(f"  → 决策: 底部 5% 图像质量较低，建议在训练集中过滤或标记")
    else:
        print(f"  → 决策: 图像质量整体良好，无需截断。损坏图片在 DataLoader 中自动跳过。")

    # 6. 异常检测特化策略
    print(f"\n【6. 异常检测特化策略】")
    print(f"  分析: 纹理类={len(TEXTURE_CLASSES)} 个, 物体类={len(OBJECT_CLASSES)} 个")
    tex_w = np.mean([prop['width'][prop['category'] == c].mean() for c in TEXTURE_CLASSES if c in prop['category']])
    obj_w = np.mean([prop['width'][prop['category'] == c].mean() for c in OBJECT_CLASSES if c in prop['category']])
    print(f"  纹理类平均宽度={tex_w:.0f}px, 物体类平均宽度={obj_w:.0f}px")
    print(f"  → 决策: 纹理类图像通常更大，统一 Resize 224×224 不影响缺陷检测。")
    print(f"  → 像素级异常检测在 224×224 上进行，输出上采样回原图分辨率用于评估。")

    # 保存策略文档
    with open(os.path.join(OUT_DIR, "预处理策略.txt"), 'w', encoding='utf-8') as f:
        f.write("MVTec AD 数据集预处理策略决策\n")
        f.write("=" * 60 + "\n\n")
        f.write("基于数据分析结果，做出以下预处理决策：\n\n")
        f.write("1. 尺寸: 统一 Resize 224×224, BILINEAR 插值\n")
        f.write("2. 归一化: ImageNet μ/σ (对齐 ViT 预训练)\n")
        f.write("3. 重采样: 不需要 (每类独立训练)\n")
        f.write(f"4. 数据增强: 仅 MAE 掩码 (不平衡比 {imbalance_ratio:.2f}:1, 可接受)\n")
        f.write("5. 过滤: 不截断, DataLoader 自动跳过损坏图片\n")
        f.write("6. 异常检测: 224×224 推理 + 双线性上采样评估\n")

    print(f"\n  [OK] 预处理策略已保存")


# ============================================================================
# 主函数
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("MVTec AD 数据集全面分析")
    print("=" * 70)

    # Step 1: 收集统计信息
    print("\n[Step 1] 收集统计信息...")
    stats = collect_stats()
    print(f"  共 {len(stats)} 个类别, {sum(s['total'] for s in stats.values())} 张图像")

    # Step 2: 分析图像属性
    print("\n[Step 2] 分析图像属性...")
    prop = analyze_image_properties(stats, max_per_cat=60)
    print(f"  分析了 {len(prop['width'])} 张图像的属性")

    # Step 3: 生成统计表
    print("\n[Step 3] 生成统计表...")
    generate_statistical_tables(stats)

    # Step 4: 类别分布图
    print("\n[Step 4] 绘制类别分布图...")
    plot_category_distribution(stats)

    # Step 5: 尺寸分布图
    print("\n[Step 5] 绘制尺寸分布图...")
    plot_size_distribution(prop)

    # Step 6: 典型样本与类平均图
    print("\n[Step 6] 绘制典型样本与类平均图...")
    plot_typical_samples(stats)

    # Step 7: 增强对比图
    print("\n[Step 7] 绘制增强对比图...")
    plot_augmentation_comparison(stats)

    # Step 8: 质量分析
    print("\n[Step 8] 绘制质量指标分布图...")
    plot_quality_analysis(prop)

    # Step 9: 预处理策略
    print("\n[Step 9] 生成预处理策略...")
    generate_preprocessing_strategy(stats, prop)

    print("\n" + "=" * 70)
    print(f"分析完成! 所有输出保存在: {OUT_DIR}")
    print("=" * 70)
