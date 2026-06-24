"""消融实验：掩码率 / Decoder深度 / 特征维度"""
import os, json
import torch, torch.nn.functional as F
import torchvision.transforms as T
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']

from mae_defect_detection import MAE, MVTecDataset

BASE = r"C:\Users\hyh\OneDrive\桌面\期末作业"
DEVICE = "cuda"
IMG_SIZE = 224; PATCH = 16

TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

# ═══ 工具函数 ═══

def train_mae_model(category, enc_dim=384, dec_depth=4, mask_ratio=0.75, epochs=40):
    """训练MAE并返回模型 + loss曲线"""
    from torch.utils.data import DataLoader
    ds = MVTecDataset(category, 'train', IMG_SIZE)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

    enc_heads = max(2, enc_dim // 64)
    dec_dim = enc_dim // 2
    dec_heads = max(2, dec_dim // 64)

    model = MAE(IMG_SIZE, PATCH, enc_dim, 12, enc_heads,
                dec_dim, dec_depth, dec_heads, 4.0, mask_ratio).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    losses = []
    pbar = tqdm(range(epochs), desc=f"MAE(dim={enc_dim},decD={dec_depth},mask={mask_ratio})", leave=False)
    for ep in pbar:
        ep_loss = []
        for batch in loader:
            imgs = batch['image'].to(DEVICE)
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
def evaluate_mae(model, category):
    """评估：返回Image AUROC, Pixel AUROC, PRO"""
    ds = MVTecDataset(category, 'test', IMG_SIZE)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    img_scores, img_labels, amaps, masks = [], [], [], []
    for batch in loader:
        img = batch['image'].to(DEVICE)
        amap = model.compute_anomaly_map(img)
        score = float(amap.mean().item())
        img_scores.append(score)
        img_labels.append(int(batch['label'].item()))
        amaps.append(amap.cpu().numpy()[0,0])
        masks.append(batch['mask'].numpy()[0])

    img_auc = roc_auc_score(img_labels, img_scores)
    # Pixel AUROC
    px_all, px_gt = [], []
    for am, mk, lb in zip(amaps, masks, img_labels):
        if lb == 1 and mk.max() > 0:
            px_all.append(am.flatten())
            px_gt.append(mk.flatten())
    px_auc = roc_auc_score(np.concatenate(px_gt), np.concatenate(px_all)) if px_all else 0.5

    # PRO
    from scipy.ndimage import label as scipy_label
    all_pro = []
    thresholds = np.linspace(0, 1, 100)
    for am, mk, lb in zip(amaps, masks, img_labels):
        if lb == 0 or mk.max() == 0:
            continue
        am_n = (am - am.min()) / (am.max() - am.min() + 1e-8)
        lbl, n = scipy_label(mk > 0, structure=np.ones((3,3)))
        if n == 0:
            continue
        per_r = np.zeros(len(thresholds))
        for cid in range(1, n+1):
            cm = lbl == cid
            if cm.sum() < 4:
                continue
            for ti, th in enumerate(thresholds):
                per_r[ti] += ((am_n >= th) & cm).sum() / cm.sum()
        per_r /= n
        all_pro.append(per_r)
    pro = np.trapezoid(np.mean(all_pro, axis=0), thresholds) if all_pro else 0.0

    return img_auc, px_auc, pro


def run_ablation(name, variations, category="screw", epochs=40):
    """运行一组消融实验"""
    results = []
    for label, kwargs in tqdm(variations, desc=name):
        print(f"\n  [{name}] {label}: {kwargs}")
        model, losses = train_mae_model(category, epochs=epochs, **kwargs)
        img_auc, px_auc, pro = evaluate_mae(model, category)
        results.append({
            'label': label, 'kwargs': kwargs,
            'img_auc': img_auc, 'px_auc': px_auc, 'pro': pro,
            'losses': losses,
        })
        print(f"  → ImgAUC={img_auc:.4f}  PixAUC={px_auc:.4f}  PRO={pro:.4f}")
    return results


def plot_ablation_results(all_results, save_dir):
    """绘制消融实验对比图"""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # ── Mask Ratio ──
    ax = axes[0, 0]
    data = all_results['mask_ratio']
    x = ['0.50', '0.75', '0.90']
    ax.bar(np.arange(3)-0.15, [r['img_auc'] for r in data], 0.28, label='Image AUROC', color='#2196F3')
    ax.bar(np.arange(3)+0.15, [r['px_auc'] for r in data], 0.28, label='Pixel AUROC', color='#4CAF50')
    ax.set_xticks(range(3)); ax.set_xticklabels(x)
    ax.set_ylabel('AUROC'); ax.set_title('Mask Ratio Ablation', fontweight='bold'); ax.legend()
    ax.grid(alpha=0.3); ax.set_ylim(0, 1)

    # ── Decoder Depth ──
    ax = axes[0, 1]
    data = all_results['dec_depth']
    x = ['2 Layers', '4 Layers', '8 Layers']
    ax.bar(np.arange(3)-0.15, [r['img_auc'] for r in data], 0.28, label='Image AUROC', color='#2196F3')
    ax.bar(np.arange(3)+0.15, [r['px_auc'] for r in data], 0.28, label='Pixel AUROC', color='#4CAF50')
    ax.set_xticks(range(3)); ax.set_xticklabels(x)
    ax.set_ylabel('AUROC'); ax.set_title('Decoder Depth Ablation', fontweight='bold'); ax.legend()
    ax.grid(alpha=0.3); ax.set_ylim(0, 1)

    # ── Feature Dimension ──
    ax = axes[0, 2]
    data = all_results['enc_dim']
    x = ['192 (Tiny)', '384 (Small)']
    ax.bar(np.arange(2)-0.15, [r['img_auc'] for r in data], 0.28, label='Image AUROC', color='#2196F3')
    ax.bar(np.arange(2)+0.15, [r['px_auc'] for r in data], 0.28, label='Pixel AUROC', color='#4CAF50')
    ax.set_xticks(range(2)); ax.set_xticklabels(x)
    ax.set_ylabel('AUROC'); ax.set_title('Feature Dimension Ablation', fontweight='bold'); ax.legend()
    ax.grid(alpha=0.3); ax.set_ylim(0, 1)

    # ── PRO Comparison ──
    ax = axes[1, 0]
    data = all_results['mask_ratio']
    ax.bar(np.arange(3)-0.15, [r['pro'] for r in data], 0.28, label='Mask Ratio', color='#FF9800')
    data2 = all_results['dec_depth']
    ax.bar(np.arange(3)+0.15, [r['pro'] for r in data2], 0.28, label='Dec Depth', color='#9C27B0')
    ax.set_xticks(range(3))
    ax.set_xticklabels(['Low/Shallow', 'Medium', 'High/Deep'])
    ax.set_ylabel('PRO'); ax.set_title('PRO Comparison', fontweight='bold'); ax.legend()
    ax.grid(alpha=0.3); ax.set_ylim(0, 1)

    # ── Training Loss ──
    ax = axes[1, 1]
    colors = ['#FF9800','#2196F3','#4CAF50']
    for i, r in enumerate(all_results['mask_ratio']):
        ax.plot(r['losses'], color=colors[i], lw=1.5, alpha=0.7, label=f"mask={['0.50','0.75','0.90'][i]}")
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
    ax.set_title('Training Loss by Mask Ratio', fontweight='bold'); ax.legend()
    ax.grid(alpha=0.3)

    # ── 汇总表 ──
    ax = axes[1, 2]; ax.axis('off')
    summary_text = "消融实验汇总 (screw)\n\n"
    summary_text += "掩码率:\n"
    for r in all_results['mask_ratio']:
        summary_text += f"  {r['label']}: Img={r['img_auc']:.4f} Pix={r['px_auc']:.4f}\n"
    summary_text += "\nDecoder深度:\n"
    for r in all_results['dec_depth']:
        summary_text += f"  {r['label']}: Img={r['img_auc']:.4f} Pix={r['px_auc']:.4f}\n"
    summary_text += "\n特征维度:\n"
    for r in all_results['enc_dim']:
        summary_text += f"  {r['label']}: Img={r['img_auc']:.4f} Pix={r['px_auc']:.4f}\n"
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace')

    fig.suptitle('消融实验 — MAE异常检测 (screw类别)', fontsize=16, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(save_dir, 'ablation_results.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'[OK] 消融实验图 → {path}')
    return path


if __name__ == "__main__":
    print("=" * 60)
    print("消融实验: MAE异常检测")
    print("=" * 60)

    all_results = {}
    save_dir = os.path.join(BASE, "thesis-workspace", "workspace", "final", "images")
    json_path = os.path.join(BASE, "thesis-workspace", "workspace", "ablation_results.json")

    # (1) 掩码率消融
    print("\n[1/3] 掩码率消融...")
    all_results['mask_ratio'] = run_ablation('掩码率', [
        ("mask=0.50", {"mask_ratio": 0.50}),
        ("mask=0.75", {"mask_ratio": 0.75}),
        ("mask=0.90", {"mask_ratio": 0.90}),
    ])

    # (2) Decoder深度消融
    print("\n[2/3] Decoder深度消融...")
    all_results['dec_depth'] = run_ablation('Decoder深度', [
        ("dec_depth=2", {"dec_depth": 2}),
        ("dec_depth=4", {"dec_depth": 4}),
        ("dec_depth=8", {"dec_depth": 8}),
    ])

    # (3) 特征维度消融
    print("\n[3/3] 特征维度消融...")
    all_results['enc_dim'] = run_ablation('特征维度', [
        ("dim=192 (Tiny)", {"enc_dim": 192}),
        ("dim=384 (Small)", {"enc_dim": 384}),
    ])

    # ── 保存结果 ──
    # JSON (去掉losses减少体积)
    save_data = {}
    for k, v in all_results.items():
        save_data[k] = [{kk: vv for kk, vv in r.items() if kk != 'losses'} for r in v]
    with open(json_path, 'w') as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] 结果JSON → {json_path}")

    # ── 绘制对比图 ──
    plot_ablation_results(all_results, save_dir)

    # ── 打印总结 ──
    print("\n" + "=" * 60)
    print("消融实验结果汇总 (screw)")
    print("=" * 60)
    for name, results in all_results.items():
        print(f"\n{name}:")
        for r in results:
            print(f"  {r['label']}: ImgAUROC={r['img_auc']:.4f}  "
                  f"PixAUROC={r['px_auc']:.4f}  PRO={r['pro']:.4f}")
