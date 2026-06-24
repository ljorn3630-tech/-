"""
工业视觉异常检测系统 — Gradio Web 界面 (专业版)
================================================
功能: 图像上传 → 15类自动识别 → 3方法异常检测 → 热力图定位
"""

import os
import sys
import time
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import gradio as gr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib
matplotlib.use('Agg')

from mae_defect_detection import (
    MAE, PatchCore, Config, denorm
)
ALL_CATEGORIES = Config.ALL_CATEGORIES

# ============================================================================
# 配置
# ============================================================================
BASE_DIR = r"C:\Users\hyh\OneDrive\桌面\期末作业"
MODEL_DIR = os.path.join(BASE_DIR, "models")
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

CAT_NAMES = {
    "bottle": "瓶子", "cable": "电缆", "capsule": "胶囊", "carpet": "地毯",
    "grid": "网格", "hazelnut": "榛子", "leather": "皮革", "metal_nut": "金属螺母",
    "pill": "药片", "screw": "螺丝", "tile": "瓷砖", "toothbrush": "牙刷",
    "transistor": "晶体管", "wood": "木材", "zipper": "拉链",
}

# 自定义工业热力色图
def industrial_cmap():
    colors = [(0, 0, 0.2), (0, 0.3, 0.6), (0, 0.6, 0.8), (0, 0.8, 0.6),
              (0.5, 1, 0), (1, 0.9, 0), (1, 0.5, 0), (1, 0, 0), (0.8, 0, 0.4)]
    return LinearSegmentedColormap.from_list('industrial', colors, N=256)


# ============================================================================
# 类别分类器 (ResNet50 预训练特征 + 余弦相似度)
# ============================================================================
class CategoryClassifier:
    """使用预训练ResNet50特征进行准确类别识别"""
    def __init__(self):
        import torchvision.models as models
        self.resnet = models.resnet50(weights='IMAGENET1K_V2').to(DEVICE)
        self.resnet.fc = torch.nn.Identity()  # 去掉分类头，只要特征
        self.resnet.eval()
        self.prototypes = {}   # {cat: (mean_feat, std_feat)}
        self.feat_dim = 2048
        self.transform = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_feat(self, img_pil):
        """提取单张图像的ResNet50特征"""
        tensor = self.transform(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feat = self.resnet(tensor)
        return feat.squeeze(0)  # (2048,)

    def build_prototypes(self, categories):
        """为每个类别构建特征原型（有缓存则直接加载）"""
        from mae_defect_detection import MVTecDataset as DS
        print("构建类别原型...")
        cache_dir = os.path.join(BASE_DIR, "models", "prototypes")
        os.makedirs(cache_dir, exist_ok=True)

        for cat in categories:
            cache_path = os.path.join(cache_dir, f"prototype_{cat}.pt")
            if os.path.exists(cache_path):
                data = torch.load(cache_path, map_location='cpu', weights_only=True)
                self.prototypes[cat] = {'mean': data['mean'], 'std': data['std']}
                print(f"  [{cat}] 原型已缓存, 加载")
                continue

            ds = DS(cat, mode='train', img_size=224)
            if len(ds) == 0:
                continue
            feats = []
            for i in range(0, len(ds), 16):
                batch_imgs = []
                for j in range(i, min(i + 16, len(ds))):
                    try:
                        pil_img = Image.open(ds.images[j]).convert('RGB')
                        batch_imgs.append(self.transform(pil_img))
                    except Exception:
                        continue
                if batch_imgs:
                    batch_tensor = torch.stack(batch_imgs).to(DEVICE)
                    with torch.no_grad():
                        batch_feats = self.resnet(batch_tensor)
                    feats.append(batch_feats.cpu())
            if feats:
                all_feats = torch.cat(feats, dim=0)
                proto = {'mean': all_feats.mean(dim=0), 'std': all_feats.std(dim=0).clamp(min=1e-6)}
                self.prototypes[cat] = proto
                # 缓存到磁盘
                torch.save(proto, cache_path)
                print(f"  [{cat}] 原型构建 + 缓存: {all_feats.shape[0]} 张图像")
        print(f"原型就绪: {len(self.prototypes)} 个类别")

    def predict(self, img_pil):
        """预测图像类别，返回 (category, confidence, all_scores)"""
        feat = self.extract_feat(img_pil)
        scores = {}
        for cat, proto in self.prototypes.items():
            # 余弦相似度
            sim = torch.nn.functional.cosine_similarity(
                feat.unsqueeze(0), proto['mean'].unsqueeze(0).to(DEVICE)
            ).item()
            scores[cat] = sim
        # 最高相似度 → 预测类别
        best_cat = max(scores, key=scores.get)
        # Softmax 置信度
        sims = torch.tensor(list(scores.values()))
        confs = torch.softmax(sims / 0.1, dim=0)  # temperature=0.1
        confidence = confs[list(scores.keys()).index(best_cat)].item()
        return best_cat, confidence, scores


# ============================================================================
# 模型管理器
# ============================================================================
class ModelManager:
    def __init__(self):
        self.mae = {}
        self.patchcore = {}
        self.classifier = None
        self.loaded_cats = []

    def get_available(self):
        cats = []
        for c in ALL_CATEGORIES:
            if os.path.exists(os.path.join(MODEL_DIR, f"mae_{c}.pt")):
                cats.append(c)
        return cats

    def load_all(self):
        self.loaded_cats = self.get_available()
        print(f"发现 {len(self.loaded_cats)} 个模型: {self.loaded_cats}")

        # 加载MAE + PatchCore
        for cat in self.loaded_cats:
            self._load_one(cat)
        print(f"加载完成: {len(self.mae)} MAE, {len(self.patchcore)} PatchCore")

        # 构建ResNet50类别分类器
        print("初始化类别分类器...")
        self.classifier = CategoryClassifier()
        self.classifier.build_prototypes(self.loaded_cats)
        print("分类器就绪")

    def _load_one(self, cat):
        path = os.path.join(MODEL_DIR, f"mae_{cat}.pt")
        bank_path = os.path.join(MODEL_DIR, f"patchcore_{cat}.pt")

        mae = MAE(img_size=224, patch_size=16, enc_embed_dim=384, enc_depth=12,
                  enc_heads=6, dec_embed_dim=192, dec_depth=4, dec_heads=3,
                  mlp_ratio=4, mask_ratio=0.75).to(DEVICE)
        mae.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        mae.eval()
        self.mae[cat] = mae

        try:
            pc = PatchCore(mae, coreset_ratio=0.10)
            # 有缓存则直接加载记忆库
            if os.path.exists(bank_path):
                pc.memory_bank = torch.load(bank_path, map_location=DEVICE, weights_only=True)
                print(f"  [{cat}] PatchCore 记忆库已缓存, 加载 ({pc.memory_bank.shape[0]} 条)")
            else:
                pc.build_memory_bank(cat)
                # 缓存到磁盘
                torch.save(pc.memory_bank.cpu(), bank_path)
                print(f"  [{cat}] PatchCore 记忆库构建 + 缓存")
            self.patchcore[cat] = pc
        except Exception as e:
            print(f"  [{cat}] PatchCore: {e}")

    def detect_category(self, img_pil):
        """使用ResNet50分类器识别类别"""
        if self.classifier is None or not self.classifier.prototypes:
            return None, 0, {}
        cat, conf, scores = self.classifier.predict(img_pil)
        return cat, conf, scores

    @torch.no_grad()
    def anomaly_mae(self, img_tensor, category):
        if category not in self.mae:
            return None, 0
        m = self.mae[category]
        amap = m.compute_anomaly_map(img_tensor)
        score = float(amap.mean().item())
        return amap.cpu().numpy()[0, 0], score

    @torch.no_grad()
    def anomaly_patchcore(self, img_tensor, category):
        if category not in self.patchcore:
            return None, 0
        scores, amaps = self.patchcore[category].predict(img_tensor)
        return amaps[0], float(scores[0])


# 全局单例
MGR = ModelManager()


# ============================================================================
# 核心推理
# ============================================================================
def run_inference(image, method, category_mode, threshold):
    if image is None:
        return None, None, None, None, "### ⚠️ 请先上传图像"

    # PIL转换
    if isinstance(image, np.ndarray):
        img_pil = Image.fromarray(image).convert('RGB')
    else:
        img_pil = image.convert('RGB')
    orig_w, orig_h = img_pil.size

    # 预处理
    img_tensor = IMG_TRANSFORM(img_pil).unsqueeze(0).to(DEVICE)

    # ---- 类别识别 (ResNet50 + 余弦相似度) ----
    if category_mode == "auto":
        best_cat, confidence, cat_scores = MGR.detect_category(img_pil)
    else:
        best_cat = category_mode
        confidence = 1.0
        cat_scores = {}
    if best_cat is None:
        return None, None, None, None, "### ❌ 无可用模型，请先训练"

    # ---- 异常检测 ----
    t0 = time.time()
    if method == "MAE Reconstruction":
        amap, score = MGR.anomaly_mae(img_tensor, best_cat)
    elif method == "PatchCore":
        amap, score = MGR.anomaly_patchcore(img_tensor, best_cat)
    else:  # 融合
        amap1, s1 = MGR.anomaly_mae(img_tensor, best_cat)
        amap2, s2 = MGR.anomaly_patchcore(img_tensor, best_cat)
        if amap1 is not None and amap2 is not None:
            amap = 0.5 * amap1 + 0.5 * amap2
            score = 0.5 * s1 + 0.5 * s2
        elif amap1 is not None:
            amap, score = amap1, s1
        else:
            amap, score = amap2, s2
    elapsed = (time.time() - t0) * 1000

    if amap is None:
        return None, None, None, None, "### ❌ 检测失败"

    # 归一化
    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)

    # 缩放到原图尺寸
    amap_pil = Image.fromarray((amap * 255).astype(np.uint8))
    amap_orig = amap_pil.resize((orig_w, orig_h), Image.BILINEAR)
    amap_orig = np.array(amap_orig) / 255.0

    # ---- 生成可视化 ----
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    cmap = industrial_cmap()

    # (a) 原图
    axes[0].imshow(img_pil)
    axes[0].set_title('Input Image', fontsize=11, fontweight='bold')
    axes[0].axis('off')

    # (b) 异常热力图
    im1 = axes[1].imshow(amap_orig, cmap=cmap, vmin=0, vmax=1)
    axes[1].set_title('Anomaly Heatmap', fontsize=11, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # (c) 叠加图
    axes[2].imshow(img_pil)
    axes[2].imshow(amap_orig, cmap=cmap, alpha=0.6, vmin=0, vmax=1)
    axes[2].set_title('Overlay', fontsize=11, fontweight='bold')
    axes[2].axis('off')

    # (d) 二值掩膜
    binary = (amap_orig > threshold).astype(np.uint8)
    axes[3].imshow(img_pil)
    axes[3].imshow(binary, cmap='hot', alpha=0.4, vmin=0, vmax=1)
    axes[3].set_title(f'Seg. Mask (t={threshold:.2f})', fontsize=11, fontweight='bold')
    axes[3].axis('off')

    fig.tight_layout(pad=0.5)
    viz_path = os.path.join(BASE_DIR, "results", "temp_viz.png")
    os.makedirs(os.path.dirname(viz_path), exist_ok=True)
    fig.savefig(viz_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # 单独热力图
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    im2 = ax2.imshow(amap_orig, cmap=cmap, vmin=0, vmax=1)
    ax2.set_title('Anomaly Heatmap', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    heatmap_path = os.path.join(BASE_DIR, "results", "temp_heat.png")
    fig2.savefig(heatmap_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig2)

    # ---- 报告文本 ----
    is_anomaly = score > 0.015
    status_icon = "🔴" if is_anomaly else "🟢"
    status_text = "ANOMALY DETECTED" if is_anomaly else "NORMAL"

    report = f"""
| 项目 | 值 |
|------|-----|
| **识别类别** | {CAT_NAMES.get(best_cat, best_cat)} ({best_cat}) |
| **置信度** | {confidence*100:.1f}% |
| **检测方法** | {method} |
| **异常分数** | {score:.6f} |
| **判定结果** | {status_icon} {status_text} |
| **推理耗时** | {elapsed:.1f} ms |
    """.strip()

    if cat_scores:
        report += "\n\n**各类别余弦相似度 (越高越匹配):**\n"
        for c, s in sorted(cat_scores.items(), key=lambda x: x[1], reverse=True)[:5]:
            mark = " ✓" if c == best_cat else ""
            report += f"- {CAT_NAMES.get(c, c)}: {s:.4f}{mark}\n"

    # 异常分数条 (HTML)
    pct = min(100, max(0, score / 0.05 * 100))
    bar_color = "#f44336" if pct > 50 else "#ff9800" if pct > 30 else "#4caf50"
    score_bar = f"""
    <div style="margin-top:8px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;">
        <span>Normal</span><span>Anomaly Score: {score:.4f}</span><span>Anomaly</span>
      </div>
      <div style="background:#e0e0e0;border-radius:4px;height:10px;margin-top:4px;">
        <div style="width:{pct}%;background:{bar_color};border-radius:4px;height:10px;"></div>
      </div>
    </div>
    """

    summary = f"{status_icon} {status_text} | {CAT_NAMES.get(best_cat, best_cat)} | {score:.4f}"

    return viz_path, heatmap_path, report, summary, score_bar


# ============================================================================
# 界面
# ============================================================================
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

.gradio-container { max-width: 1300px !important; margin: auto !important; }

/* 顶部标题栏 */
.header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 40%, #1a3a4a 100%);
    border-bottom: 3px solid #2196F3;
    padding: 1.8rem 2rem;
    border-radius: 16px 16px 0 0;
    margin-bottom: 0;
}
.header h1 { color: #ffffff; font-size: 1.6rem; font-weight: 700; margin: 0; letter-spacing: 0.02em; }
.header .subtitle { color: #90caf9; font-size: 0.9rem; margin-top: 0.3rem; font-weight: 400; }
.header .badges { margin-top: 0.6rem; display: flex; gap: 10px; flex-wrap: wrap; }
.header .badge {
    background: rgba(255,255,255,0.1); color: #bbdefb; padding: 4px 14px;
    border-radius: 20px; font-size: 0.78rem; border: 1px solid rgba(255,255,255,0.15);
}

/* 卡片面板 */
.panel {
    background: #ffffff; border-radius: 12px; padding: 1.5rem;
    border: 1px solid #e8eaed; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    margin-bottom: 1rem;
}
.panel h3 { color: #1a237e; font-size: 1rem; font-weight: 600; margin: 0 0 1rem 0; padding-bottom: 0.6rem; border-bottom: 2px solid #e8eaed; }

/* 状态标签 */
.status-ok { color: #2e7d32; font-weight: 700; }
.status-warn { color: #f57c00; font-weight: 700; }
.status-err { color: #c62828; font-weight: 700; }

/* 页脚 */
.footer {
    text-align: center; color: #9e9e9e; padding: 1.5rem 0 0.5rem 0;
    font-size: 0.82rem; border-top: 1px solid #eeeeee; margin-top: 1rem;
}

/* 按钮 */
.gr-button-primary {
    background: linear-gradient(135deg, #1565c0, #0d47a1) !important;
    border: none !important; font-weight: 600 !important; letter-spacing: 0.03em !important;
    transition: all 0.2s !important;
}
.gr-button-primary:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(21,101,192,0.4) !important; }

/* 上传区域 */
.upload-box { border: 2px dashed #90caf9 !important; border-radius: 12px !important; background: #f5f9ff !important; }
"""


def build_ui():
    with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Soft(primary_hue="blue",
                  font=gr.themes.GoogleFont("Inter")), title="工业视觉异常检测系统") as demo:

        # ═══ 标题栏 ═══
        gr.HTML(f"""
        <div class="header">
            <h1>Industrial Visual Anomaly Detection System</h1>
            <div class="subtitle">工业视觉异常检测系统 | MAE Self-Supervised · PatchCore · SimpleNet | MVTec AD</div>
            <div class="badges">
                <span class="badge">ViT-Small Encoder</span>
                <span class="badge">384-dim Features</span>
                <span class="badge">15 Categories</span>
                <span class="badge">RTX 4050 GPU</span>
                <span class="badge">Gradio 6.x</span>
            </div>
        </div>
        """)

        # ═══ 主体 ═══
        with gr.Row():
            # 左侧面板
            with gr.Column(scale=1, min_width=320):
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### 📤 输入设置")
                    input_image = gr.Image(
                        label="上传工业产品图像",
                        type="pil", height=280,
                        elem_classes=["upload-box"],
                    )

                    method_choice = gr.Radio(
                        label="检测方法",
                        choices=[
                            "MAE Reconstruction",
                            "PatchCore",
                            "MAE + PatchCore (融合)",
                        ],
                        value="MAE + PatchCore (融合)",
                    )

                    available = MGR.get_available()
                    cat_opts = [("自动识别", "auto")]
                    for c in available:
                        cat_opts.append((f"{CAT_NAMES.get(c, c)} ({c})", c))

                    category_choice = gr.Radio(
                        label="目标类别",
                        choices=cat_opts,
                        value="auto",
                    )

                    threshold_slider = gr.Slider(
                        label="异常分割阈值", minimum=0.1, maximum=0.9,
                        value=0.5, step=0.05,
                    )

                    detect_btn = gr.Button("🔍 开始检测", variant="primary", size="lg")

                # 状态
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### 📊 检测报告")
                    result_md = gr.Markdown(
                        "上传图像并点击「开始检测」后，结果将显示在这里。"
                    )
                    score_bar_html = gr.HTML()
                    result_label = gr.Label(label="摘要", value="等待输入...")

            # 右侧结果
            with gr.Column(scale=2):
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### 🔥 可视化结果")
                    combined_viz = gr.Image(label="综合分析 (原图 + 热力图 + 叠加 + 分割)", height=350)
                    heatmap_only = gr.Image(label="异常热力图 (全尺寸)", height=350)

        # ═══ 示例 ═══
        with gr.Accordion("📋 快速体验 (点击展开)", open=False):
            examples_list = []
            for cat in ["screw", "metal_nut", "bottle", "cable", "capsule"]:
                test_dir = os.path.join(BASE_DIR, "mvtec_ad", cat, "test")
                if os.path.isdir(test_dir):
                    # 收集所有异常子目录的图片
                    for sub in sorted(os.listdir(test_dir)):
                        sub_dir = os.path.join(test_dir, sub)
                        if os.path.isdir(sub_dir) and sub != "good":
                            for f in sorted(os.listdir(sub_dir))[:1]:
                                p = os.path.join(sub_dir, f)
                                if p.lower().endswith(('.png', '.jpg')):
                                    examples_list.append(p)
                                    break
                        if len(examples_list) >= 8:
                            break
                if len(examples_list) >= 8:
                    break
            if examples_list:
                gr.Examples(examples=examples_list, inputs=input_image,
                          label=f"异常样本示例 ({len(examples_list)} 张)")

        # ═══ 页脚 ═══
        gr.HTML("""
        <div class="footer">
            <strong>MVTec AD Benchmark</strong> · 15 categories · 5,354 high-res images · Pixel-level annotations<br>
            PyTorch Implementation · MAE Self-Supervised Learning · Real-time Inference
        </div>
        """)

        # ═══ 事件绑定 ═══
        detect_btn.click(
            fn=run_inference,
            inputs=[input_image, method_choice, category_choice, threshold_slider],
            outputs=[combined_viz, heatmap_only, result_md, result_label, score_bar_html],
        )

        # 启动加载
        demo.load(fn=lambda: f"✅ {len(MGR.get_available())} 个模型就绪 | 设备: {DEVICE.upper()}", outputs=result_label)

    return demo


if __name__ == "__main__":
    print("Loading models...")
    MGR.load_all()
    print("Starting server...")
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True)
