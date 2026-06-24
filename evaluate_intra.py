"""
IntrA 颅内动脉瘤数据集 — 2D渲染 + MAE异常检测评估
=====================================================
数据: 1694健康血管 + 215动脉瘤 (3D .obj网格)
方法: 6视角2D渲染 → MAE在健康血管上训练 → 测试动脉瘤检出
"""

import os, sys, math
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve

BASE_DIR = r"C:\Users\hyh\OneDrive\桌面\期末作业"
INTRA_DIR = os.path.join(BASE_DIR, "OpenDataLab___IntrA", "extracted", "IntrA")
RENDER_DIR = os.path.join(BASE_DIR, "intra_rendered")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results", "intra_eval")
os.makedirs(RENDER_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

from mae_defect_detection import MAE

TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])


def render_mesh_to_2d(mesh_path, output_dir, prefix, n_views=6):
    """将3D网格渲染为多视角2D图像"""
    try:
        mesh = trimesh.load(mesh_path, force='mesh')
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
    except Exception:
        return []

    vertices = mesh.vertices
    # 中心化 + 归一化
    center = vertices.mean(axis=0)
    vertices = vertices - center
    scale = np.abs(vertices).max() * 1.2
    if scale == 0:
        return []

    saved_paths = []
    for vi in range(n_views):
        # 多视角旋转
        if vi == 0:   elev, azim = 0, 0      # 正面
        elif vi == 1: elev, azim = 0, 90      # 右侧
        elif vi == 2: elev, azim = 0, 180     # 背面
        elif vi == 3: elev, azim = 0, 270     # 左侧
        elif vi == 4: elev, azim = 90, 0      # 顶部
        else:         elev, azim = -90, 0     # 底部

        fig, ax = plt.subplots(figsize=(2.5, 2.5), subplot_kw={'projection': '3d'})
        ax.set_facecolor('black')
        fig.patch.set_facecolor('black')

        # 渲染三角面片
        if hasattr(mesh, 'faces') and len(mesh.faces) > 0:
            try:
                ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                              triangles=mesh.faces, color='cyan', linewidth=0.1,
                              alpha=0.9, shade=True)
            except Exception:
                # fallback: 只画顶点
                ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                          c='cyan', s=0.3, alpha=0.9)
        else:
            ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                      c='cyan', s=0.3, alpha=0.9)

        ax.view_init(elev=elev, azim=azim)
        ax.set_xlim(-scale, scale); ax.set_ylim(-scale, scale); ax.set_zlim(-scale, scale)
        ax.axis('off')
        ax.set_aspect('equal')

        out_path = os.path.join(output_dir, f"{prefix}_view{vi}.png")
        fig.savefig(out_path, dpi=100, bbox_inches='tight', facecolor='black', pad_inches=0)
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def render_dataset(normal_dir, anomaly_dir, max_normal=400, max_anomaly=200):
    """渲染全部数据集（采样加速）"""
    normal_objs = sorted([f for f in os.listdir(normal_dir) if f.endswith('.obj')])
    anomaly_objs = sorted([f for f in os.listdir(anomaly_dir) if f.endswith('.obj')])

    if max_normal and len(normal_objs) > max_normal:
        normal_objs = np.random.RandomState(42).choice(normal_objs, max_normal, replace=False)
    if max_anomaly and len(anomaly_objs) > max_anomaly:
        anomaly_objs = anomaly_objs[:max_anomaly]

    print(f"渲染 {len(normal_objs)} 个健康血管 + {len(anomaly_objs)} 个动脉瘤...")

    normal_paths = []
    for obj in tqdm(normal_objs, desc="渲染健康血管"):
        paths = render_mesh_to_2d(os.path.join(normal_dir, obj), RENDER_DIR, f"normal_{obj}")
        normal_paths.extend(paths)

    anomaly_paths = []
    for obj in tqdm(anomaly_objs, desc="渲染动脉瘤"):
        paths = render_mesh_to_2d(os.path.join(anomaly_dir, obj), RENDER_DIR, f"aneurysm_{obj}")
        anomaly_paths.extend(paths)

    print(f"  → {len(normal_paths)} 张正常 | {len(anomaly_paths)} 张异常")
    return normal_paths, anomaly_paths


def create_dataset_split(normal_paths, anomaly_paths, train_ratio=0.7):
    """划分训练/测试集（训练仅正常）"""
    np.random.seed(42)
    normal_indices = np.random.permutation(len(normal_paths))
    n_train = int(len(normal_indices) * train_ratio)

    train_paths = [normal_paths[i] for i in normal_indices[:n_train]]
    test_normal_paths = [normal_paths[i] for i in normal_indices[n_train:]]
    test_anomaly_paths = list(anomaly_paths)

    print(f"训练集 (仅正常): {len(train_paths)} 张")
    print(f"测试集: {len(test_normal_paths)} 正常 + {len(test_anomaly_paths)} 异常")
    return train_paths, test_normal_paths, test_anomaly_paths


def train_mae_intra(train_paths, epochs=50):
    """在血管渲染图上训练MAE"""
    from torch.utils.data import DataLoader

    class RenderDataset(torch.utils.data.Dataset):
        def __init__(self, paths):
            self.paths = paths
        def __len__(self):
            return len(self.paths)
        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert('RGB')
            return TRANSFORM(img)

    ds = RenderDataset(train_paths)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

    model = MAE(img_size=224, patch_size=16, enc_embed_dim=384, enc_depth=12,
                enc_heads=6, dec_embed_dim=192, dec_depth=4, dec_heads=3,
                mlp_ratio=4, mask_ratio=0.75).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    losses = []
    pbar = tqdm(range(epochs), desc="MAE训练 (血管)")
    for ep in pbar:
        ep_loss = []
        for batch in loader:
            imgs = batch.to(DEVICE)
            opt.zero_grad()
            loss, _, _ = model(imgs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss.append(loss.item())
        avg = np.mean(ep_loss)
        losses.append(avg)
        sched.step()
        pbar.set_postfix({'loss': f'{avg:.4f}'})

    model.eval()
    return model, losses


@torch.no_grad()
def evaluate_anomaly_detection(model, test_normal_paths, test_anomaly_paths):
    """评估异常检测性能"""
    all_scores = []
    all_labels = []

    for paths, label in [(test_normal_paths, 0), (test_anomaly_paths, 1)]:
        for path in tqdm(paths, desc=f"评估 (label={label})"):
            try:
                img = Image.open(path).convert('RGB')
                tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
                pred = model.reconstruct(tensor)
                mse = float(F.mse_loss(pred, tensor).item())
                all_scores.append(mse)
                all_labels.append(label)
            except Exception:
                continue

    scores = np.array(all_scores)
    labels = np.array(all_labels)

    auroc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)

    # 在 FPR=0.1 时找最佳阈值
    idx_01 = np.argmin(np.abs(fpr - 0.1))
    thresh = np.percentile(scores[labels == 0], 90)

    # 统计
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]

    return {
        'auroc': auroc,
        'normal_mean': float(normal_scores.mean()),
        'normal_std': float(normal_scores.std()),
        'anomaly_mean': float(anomaly_scores.mean()),
        'anomaly_std': float(anomaly_scores.std()),
        'fpr': fpr, 'tpr': tpr,
        'all_scores': scores, 'all_labels': labels,
    }


def plot_results(results, losses):
    """绘制评估结果"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC
    axes[0].plot(results['fpr'], results['tpr'], 'b-', lw=2, label=f"AUROC={results['auroc']:.4f}")
    axes[0].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
    axes[0].set_title('ROC Curve - IntrA Aneurysm Detection'); axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 分数分布
    scores = results['all_scores']
    labels = results['all_labels']
    axes[1].hist(scores[labels == 0], bins=40, alpha=0.6, label=f"正常 (μ={results['normal_mean']:.4f})", color='green')
    axes[1].hist(scores[labels == 1], bins=40, alpha=0.6, label=f"动脉瘤 (μ={results['anomaly_mean']:.4f})", color='red')
    axes[1].set_xlabel('Reconstruction MSE'); axes[1].set_ylabel('Count')
    axes[1].set_title('Reconstruction Error Distribution'); axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Loss
    axes[2].plot(losses, 'b-', lw=1.5)
    axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('MSE Loss')
    axes[2].set_title('MAE Training Loss'); axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "intra_results.png"), dpi=150)
    plt.close(fig)


def visualize_samples(normal_paths, anomaly_paths, results):
    """可视化典型样本"""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))

    # 找最低/最高重建误差的样本
    scores = results['all_scores']
    labels = results['all_labels']
    normal_idx = np.where(labels == 0)[0]
    anomaly_idx = np.where(labels == 1)[0]

    normal_best = normal_idx[np.argmin(scores[normal_idx])]
    normal_worst = normal_idx[np.argmax(scores[normal_idx])]
    anomaly_best = anomaly_idx[np.argmin(scores[anomaly_idx])]
    anomaly_worst = anomaly_idx[np.argmax(scores[anomaly_idx])]

    samples = [
        (normal_best, 'Normal (lowest error)'), (normal_worst, 'Normal (highest error)'),
        (None, 'Normal sample'), (None, 'Normal sample'),
        (anomaly_best, 'Aneurysm (lowest error)'), (anomaly_worst, 'Aneurysm (highest error)'),
        (None, 'Aneurysm sample'), (None, 'Aneurysm sample'),
    ]

    for i, (idx, title) in enumerate(samples):
        ax = axes[i // 4, i % 4]
        if idx is not None:
            all_paths = list(normal_paths) + list(anomaly_paths)
            img = Image.open(all_paths[idx]).convert('RGB')
            ax.imshow(img)
            ax.set_title(f"{title}\nMSE={scores[idx]:.4f}", fontsize=9)
        else:
            # 随机抽一张
            pool = normal_paths if 'Normal' in title else anomaly_paths
            path = np.random.choice(pool)
            img = Image.open(path).convert('RGB')
            ax.imshow(img)
            ax.set_title(title, fontsize=9)
        ax.axis('off')

    fig.suptitle('IntrA Aneurysm Detection - Sample Visualizations', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "intra_samples.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("=" * 60)
    print("IntrA 颅内动脉瘤 — 2D渲染 + MAE 异常检测")
    print("=" * 60)

    normal_dir = os.path.join(INTRA_DIR, "generated", "vessel", "obj")
    anomaly_dir = os.path.join(INTRA_DIR, "generated", "aneurysm", "obj")

    # [1] 渲染
    print("\n[1/5] 渲染3D模型到2D图像...")
    normal_paths, anomaly_paths = render_dataset(normal_dir, anomaly_dir,
                                                  max_normal=300, max_anomaly=200)

    # [2] 划分
    print("\n[2/5] 划分训练/测试集...")
    train_paths, test_norm, test_anom = create_dataset_split(normal_paths, anomaly_paths)

    # [3] 训练MAE
    print("\n[3/5] 训练MAE...")
    model, losses = train_mae_intra(train_paths, epochs=50)

    # [4] 评估
    print("\n[4/5] 评估异常检测...")
    results = evaluate_anomaly_detection(model, test_norm, test_anom)

    # [5] 可视化
    print("\n[5/5] 生成报告...")
    plot_results(results, losses)
    visualize_samples(normal_paths, anomaly_paths, results)

    # 输出结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"  AUROC:                 {results['auroc']:.4f}")
    print(f"  正常血管 MSE:          {results['normal_mean']:.6f} ± {results['normal_std']:.6f}")
    print(f"  动脉瘤 MSE:            {results['anomaly_mean']:.6f} ± {results['anomaly_std']:.6f}")
    print(f"  异常/正常 MSE比:       {results['anomaly_mean']/results['normal_mean']:.2f}x")

    # 敏感度/特异度
    scores = results['all_scores']
    labels = results['all_labels']
    thresh = np.percentile(scores[labels == 0], 90)
    pred = (scores > thresh).astype(int)
    tp = ((pred == 1) & (labels == 1)).sum()
    tn = ((pred == 0) & (labels == 0)).sum()
    fp = ((pred == 1) & (labels == 0)).sum()
    fn = ((pred == 0) & (labels == 1)).sum()
    print(f"  阈值(FPR≈0.1):         {thresh:.6f}")
    print(f"  敏感度 (Recall):       {tp/(tp+fn):.4f}")
    print(f"  特异度:                {tn/(tn+fp):.4f}")

    print(f"\n结果保存在: {RESULT_DIR}")
