"""
基于MAE自监督重建的精密零部件表面缺陷检测
====================================================
方法:
  1. MAE Reconstruction: 在正常样本上预训练Masked Autoencoder，以重建误差作为异常分数
  2. PatchCore: 基于MAE编码器特征的记忆库+最近邻异常检测
  3. SimpleNet: 基于MAE编码器特征+高斯噪声+判别器的异常检测

数据集: MVTec AD (15个类别)
指标: Image-AUROC, Pixel-AUROC, PRO
"""

import os
import sys
import math
import random
import tarfile
import warnings
from collections import defaultdict
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score
from scipy.ndimage import label as scipy_label

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

# ============================================================================
# 全局配置
# ============================================================================

class Config:
    # 路径
    BASE_DIR = r"C:\Users\hyh\OneDrive\桌面\期末作业"
    RAW_DIR = os.path.join(BASE_DIR, "OpenDataLab___MVTecAD", "raw")
    DATA_DIR = os.path.join(BASE_DIR, "mvtec_ad")  # 解压后
    RESULT_DIR = os.path.join(BASE_DIR, "results")
    MODEL_DIR = os.path.join(BASE_DIR, "models")

    # 重点类别
    FOCUS_CATEGORIES = ["screw", "metal_nut"]  # 航空螺栓、轴承滚子
    # 可选：全15类
    ALL_CATEGORIES = [
        "bottle", "cable", "capsule", "carpet", "grid",
        "hazelnut", "leather", "metal_nut", "pill", "screw",
        "tile", "toothbrush", "transistor", "wood", "zipper"
    ]
    CATEGORIES = ALL_CATEGORIES  # 改为 FOCUS_CATEGORIES 可只跑重点类别

    # MAE 模型参数 (ViT-Small，GPU训练)
    IMG_SIZE = 224
    PATCH_SIZE = 16
    N_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2  # 196
    ENC_EMBED_DIM = 384      # ViT-Small
    ENC_DEPTH = 12
    ENC_HEADS = 6            # 384/6 = 64 head_dim
    DEC_EMBED_DIM = 192
    DEC_DEPTH = 4
    DEC_HEADS = 3
    MLP_RATIO = 4
    MASK_RATIO = 0.75

    # 训练参数 (GPU优化)
    BATCH_SIZE = 16          # RTX 4050 6GB
    MAE_EPOCHS = 100         # GPU下可训练更多epoch
    SIMPLENET_EPOCHS = 40
    LR = 1.5e-4
    WEIGHT_DECAY = 0.05
    WARMUP_EPOCHS = 5

    # PatchCore 参数
    CORESET_RATIO = 0.10
    NN_K = 1

    # SimpleNet 参数
    NOISE_STD = 0.015

    # 设备
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 随机种子
    SEED = 42

    @classmethod
    def setup(cls):
        os.makedirs(cls.DATA_DIR, exist_ok=True)
        os.makedirs(cls.RESULT_DIR, exist_ok=True)
        os.makedirs(cls.MODEL_DIR, exist_ok=True)
        random.seed(cls.SEED)
        np.random.seed(cls.SEED)
        torch.manual_seed(cls.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cls.SEED)


cfg = Config()

# ============================================================================
# Part 1: 数据集提取与加载
# ============================================================================

def extract_dataset():
    """解压所有 tar.xz 文件到 DATA_DIR"""
    if not os.path.isdir(cfg.RAW_DIR):
        print(f"错误：原始数据目录 {cfg.RAW_DIR} 不存在")
        return

    tar_files = [f for f in os.listdir(cfg.RAW_DIR) if f.endswith('.tar.xz')]
    if not tar_files:
        print("未找到 tar.xz 文件")
        return

    for fname in sorted(tar_files):
        cat_name = fname.replace('.tar.xz', '')
        cat_dir = os.path.join(cfg.DATA_DIR, cat_name)
        if os.path.isdir(cat_dir):
            print(f"  [{cat_name}] 已解压，跳过")
            continue

        print(f"  解压 {fname} ...")
        with tarfile.open(os.path.join(cfg.RAW_DIR, fname), 'r:xz') as tar:
            tar.extractall(path=cfg.DATA_DIR)
        print(f"  [{cat_name}] 完成")


class MVTecDataset(Dataset):
    """MVTec AD 单类别数据集 (使用torchvision transforms)"""
    def __init__(self, category, mode='train', img_size=224):
        self.category = category
        self.mode = mode
        self.img_size = img_size

        base = os.path.join(cfg.DATA_DIR, category)
        self.images = []
        self.labels = []
        self.masks = []

        if mode == 'train':
            train_dir = os.path.join(base, 'train', 'good')
            if os.path.isdir(train_dir):
                for f in sorted(os.listdir(train_dir)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(train_dir, f))
                        self.labels.append(0)
                        self.masks.append(None)
        elif mode == 'test':
            test_base = os.path.join(base, 'test')
            gt_base = os.path.join(base, 'ground_truth')
            if os.path.isdir(test_base):
                for sub in sorted(os.listdir(test_base)):
                    sub_dir = os.path.join(test_base, sub)
                    if not os.path.isdir(sub_dir):
                        continue
                    is_good = (sub == 'good')
                    gt_sub_dir = os.path.join(gt_base, sub) if not is_good else None
                    for f in sorted(os.listdir(sub_dir)):
                        if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                            continue
                        img_path = os.path.join(sub_dir, f)
                        self.images.append(img_path)
                        self.labels.append(0 if is_good else 1)
                        if is_good or gt_sub_dir is None:
                            self.masks.append(None)
                        else:
                            name, ext = os.path.splitext(f)
                            mask_path = os.path.join(gt_sub_dir, f"{name}_mask{ext}")
                            self.masks.append(mask_path if os.path.exists(mask_path) else None)

        # 图像transform: 训练时加随机增强，测试时仅resize+归一化
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.mask_transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.images)

    @staticmethod
    def _safe_load(path):
        """安全加载图像，损坏则返回None"""
        try:
            img = Image.open(path)
            img.load()  # 强制读取，触发解码错误
            return img
        except (OSError, IOError, SyntaxError):
            return None

    def __getitem__(self, idx):
        # 尝试加载原图
        img = self._safe_load(self.images[idx])
        if img is None:
            # 损坏图片：print一次警告，返回全零tensor
            print(f"\n  [警告] 损坏图片已跳过: {self.images[idx]}")
            return {'image': torch.zeros(3, self.img_size, self.img_size),
                    'label': 0, 'mask': torch.zeros(self.img_size, self.img_size),
                    'path': self.images[idx]}

        img = img.convert('RGB')
        img_tensor = self.img_transform(img)
        result = {'image': img_tensor, 'label': self.labels[idx],
                  'path': self.images[idx]}

        if self.mode == 'test' and idx < len(self.masks) and self.masks[idx] is not None:
            mask = self._safe_load(self.masks[idx])
            if mask is not None:
                mask = mask.convert('L')
                mask_tensor = self.mask_transform(mask)
                mask_tensor = (mask_tensor > 0.5).float().squeeze(0)
                result['mask'] = mask_tensor
            else:
                result['mask'] = torch.zeros(self.img_size, self.img_size)
        elif self.mode == 'test':
            result['mask'] = torch.zeros(self.img_size, self.img_size)
        else:
            result['mask'] = torch.zeros(self.img_size, self.img_size)

        return result


# ============================================================================
# Part 2: Vision Transformer & MAE 模型 (从零实现)
# ============================================================================

class PatchEmbed(nn.Module):
    """将图像切分为patch并线性投影"""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, 3, H, W) -> (B, embed_dim, H/P, W/P) -> (B, n_patches, embed_dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


def get_sinusoidal_pos_embed(n_patches, embed_dim, device='cpu'):
    """正弦-余弦位置编码 (与原始MAE一致)"""
    position = torch.arange(n_patches, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float, device=device)
                         * (-math.log(10000.0) / embed_dim))
    pos_embed = torch.zeros(1, n_patches, embed_dim, device=device)
    pos_embed[0, :, 0::2] = torch.sin(position * div_term)
    pos_embed[0, :, 1::2] = torch.cos(position * div_term)
    return pos_embed


class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MAEEncoder(nn.Module):
    """MAE编码器：仅处理可见(未mask)的patch"""
    def __init__(self, img_size=224, patch_size=16, embed_dim=192, depth=12, n_heads=3, mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.n_patches = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_sinusoidal_pos_embed(self.n_patches, self.pos_embed.shape[-1])
        self.pos_embed.data.copy_(torch.cat([torch.zeros(1, 1, self.pos_embed.shape[-1]), pos_embed], dim=1))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def embed_patches(self, x):
        """图像 -> patch嵌入 + 位置编码"""
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, N, embed_dim)
        x = x + self.pos_embed[:, 1:, :]  # 加位置编码
        return x

    def forward(self, patches, ids_keep):
        """
        patches: (B, N, embed_dim) — 已嵌入+位置编码的patch
        ids_keep: (B, len_keep) — 保留的patch索引
        返回: encoded patches + cls_token
        """
        B = patches.shape[0]
        pos_embed = self.pos_embed[:, 1:, :]

        # 筛选可见patch
        x_visible = torch.gather(patches, dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, patches.shape[-1]))

        # 添加cls_token
        cls_token = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1, :]
        x_visible = torch.cat([cls_token, x_visible], dim=1)

        # Transformer编码
        for blk in self.blocks:
            x_visible = blk(x_visible)
        x_visible = self.norm(x_visible)

        return x_visible


class MAEDecoder(nn.Module):
    """MAE解码器：从编码特征重建完整图像"""
    def __init__(self, n_patches=196, enc_embed_dim=192, dec_embed_dim=128, depth=4, n_heads=2,
                 patch_size=16, mlp_ratio=4.0):
        super().__init__()
        self.n_patches = n_patches
        self.dec_embed = nn.Linear(enc_embed_dim, dec_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dec_embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(dec_embed_dim, n_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dec_embed_dim)
        self.pred = nn.Linear(dec_embed_dim, patch_size * patch_size * 3)
        self.patch_size = patch_size
        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_sinusoidal_pos_embed(self.n_patches, self.pos_embed.shape[-1])
        self.pos_embed.data.copy_(torch.cat([torch.zeros(1, 1, self.pos_embed.shape[-1]), pos_embed], dim=1))
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, ids_restore):
        """
        x: encoder输出 (包含cls_token)
        ids_restore: 恢复原始patch顺序的索引
        """
        B = x.shape[0]
        # 去掉cls_token，线性投影到decoder维度
        x = self.dec_embed(x[:, 1:, :])

        # 添加mask_token
        mask_tokens = self.mask_token.repeat(B, self.n_patches - x.shape[1], 1)
        x_full = torch.cat([x, mask_tokens], dim=1)

        # 恢复原始顺序
        x_full = torch.gather(x_full, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[-1]))

        # 添加cls_token和位置编码
        cls_token = self.pos_embed[:, :1, :].expand(B, -1, -1)
        x_full = torch.cat([cls_token, x_full], dim=1)
        x_full = x_full + self.pos_embed

        # Transformer解码
        for blk in self.blocks:
            x_full = blk(x_full)
        x_full = self.norm(x_full)

        # 预测像素 (去掉cls_token)
        x_full = self.pred(x_full[:, 1:, :])
        p = self.patch_size
        x_full = x_full.reshape(B, self.n_patches, 3, p, p)
        # 按grid排列 -> (B, 3, H, W)
        h = w = int(self.n_patches ** 0.5)
        x_full = x_full.reshape(B, h, w, 3, p, p)
        x_full = x_full.permute(0, 3, 1, 4, 2, 5).reshape(B, 3, h * p, w * p)
        return x_full


class MAE(nn.Module):
    """完整的Masked Autoencoder"""
    def __init__(self, img_size=224, patch_size=16, enc_embed_dim=192, enc_depth=12, enc_heads=3,
                 dec_embed_dim=128, dec_depth=4, dec_heads=2, mlp_ratio=4.0, mask_ratio=0.75):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.n_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size
        self.encoder = MAEEncoder(img_size, patch_size, enc_embed_dim, enc_depth, enc_heads, mlp_ratio)
        self.decoder = MAEDecoder(self.n_patches, enc_embed_dim, dec_embed_dim, dec_depth, dec_heads,
                                  patch_size, mlp_ratio)

    def random_masking(self, x):
        """随机mask patch，返回 (mask, ids_restore, ids_keep)"""
        B, N, C = x.shape
        len_keep = int(N * (1 - self.mask_ratio))
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)          # 随机排列
        ids_restore = torch.argsort(ids_shuffle, dim=1)    # 逆排列 (恢复原序)
        ids_keep = ids_shuffle[:, :len_keep]               # 可见patch (shuffle序)
        mask = torch.zeros(B, N, device=x.device, dtype=torch.bool)
        mask.scatter_(1, ids_keep, True)                   # True=保留
        return mask, ids_restore, ids_keep

    def forward(self, imgs):
        B = imgs.shape[0]
        patches = self.encoder.embed_patches(imgs)  # (B, N, D) 含位置编码
        mask, ids_restore, ids_keep = self.random_masking(patches)
        latent = self.encoder(patches, ids_keep)
        pred = self.decoder(latent, ids_restore)
        target = self.patchify(imgs)
        pred_patches = self.patchify(pred)
        loss = ((pred_patches - target) ** 2).mean(dim=-1)  # (B, N)
        mask_indices = ~mask  # True=masked位置，需要计算loss
        loss = (loss * mask_indices.float()).sum() / mask_indices.float().sum().clamp(min=1)
        return loss, pred, mask

    def patchify(self, imgs):
        """将图像转为patch序列: (B,3,H,W) -> (B,N,3*p*p)"""
        p = self.patch_size
        B, C, H, W = imgs.shape
        h, w = H // p, W // p
        x = imgs.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, C * p * p)
        return x

    def reconstruct(self, imgs):
        """完整重建（推理时用：全部patch可见）"""
        B = imgs.shape[0]
        patches = self.encoder.embed_patches(imgs)
        ids_keep = torch.arange(self.n_patches, device=imgs.device).unsqueeze(0).expand(B, -1)
        ids_restore = torch.arange(self.n_patches, device=imgs.device).unsqueeze(0).expand(B, -1)
        latent = self.encoder(patches, ids_keep)
        pred = self.decoder(latent, ids_restore)
        return pred

    @torch.no_grad()
    def compute_anomaly_map(self, imgs):
        """计算异常分数图：重建误差"""
        self.eval()
        pred = self.reconstruct(imgs)
        # 逐像素MSE
        anomaly_map = ((pred - imgs) ** 2).mean(dim=1, keepdim=True)  # (B, 1, H, W)
        return anomaly_map

    def extract_patch_features(self, imgs):
        """提取编码器patch特征 (用于PatchCore/SimpleNet)"""
        self.eval()
        x = self.encoder.patch_embed(imgs)
        pos_embed = self.encoder.pos_embed[:, 1:, :]
        x = x + pos_embed
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)  # (B, N, enc_embed_dim)
        return x


# ============================================================================
# Part 3: MAE 训练
# ============================================================================

def train_mae_category(category, epochs=None):
    """在单个类别的正常样本上训练MAE（已有模型则直接加载）"""
    if epochs is None:
        epochs = cfg.MAE_EPOCHS

    model_path = os.path.join(cfg.MODEL_DIR, f"mae_{category}.pt")

    # 创建模型结构
    model = MAE(
        img_size=cfg.IMG_SIZE, patch_size=cfg.PATCH_SIZE,
        enc_embed_dim=cfg.ENC_EMBED_DIM, enc_depth=cfg.ENC_DEPTH, enc_heads=cfg.ENC_HEADS,
        dec_embed_dim=cfg.DEC_EMBED_DIM, dec_depth=cfg.DEC_DEPTH, dec_heads=cfg.DEC_HEADS,
        mlp_ratio=cfg.MLP_RATIO, mask_ratio=cfg.MASK_RATIO
    ).to(cfg.DEVICE)

    # 断点续训：已有模型则直接加载
    if os.path.exists(model_path):
        print(f"  [{category}] 已有模型，加载: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=cfg.DEVICE))
        model.eval()
        return model

    print(f"\n{'='*60}")
    print(f"训练 MAE on [{category}]")
    print(f"{'='*60}")

    dataset = MVTecDataset(category, mode='train', img_size=cfg.IMG_SIZE)
    if len(dataset) == 0:
        print(f"  [{category}] 无训练数据，跳过")
        return None
    loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    losses = []
    pbar = tqdm(range(epochs), desc=f"MAE [{category}]")
    for epoch in pbar:
        epoch_losses = []
        for batch in loader:
            imgs = batch['image'].to(cfg.DEVICE)
            optimizer.zero_grad()
            loss, _, _ = model(imgs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        scheduler.step()
        pbar.set_postfix({'loss': f'{avg_loss:.6f}'})

    # 保存模型
    torch.save(model.state_dict(), model_path)
    print(f"  模型已保存至 {model_path}")

    # 绘制loss曲线
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(losses)
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
    ax.set_title(f'MAE Training Loss - {category}')
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.RESULT_DIR, f"loss_{category}.png"), dpi=100)
    plt.close(fig)

    return model


# ============================================================================
# Part 4: PatchCore 实现
# ============================================================================

class PatchCore:
    """基于MAE编码器特征的PatchCore异常检测"""
    def __init__(self, mae_model, coreset_ratio=0.10):
        self.mae = mae_model
        self.coreset_ratio = coreset_ratio
        self.memory_bank = None  # 正常样本的特征库

    @torch.no_grad()
    def build_memory_bank(self, category):
        """构建正常样本特征记忆库"""
        self.mae.eval()
        dataset = MVTecDataset(category, mode='train', img_size=cfg.IMG_SIZE)
        loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

        all_features = []
        for batch in tqdm(loader, desc=f"PatchCore 特征提取 [{category}]"):
            imgs = batch['image'].to(cfg.DEVICE)
            feats = self.mae.extract_patch_features(imgs)  # (B, N, D)
            B, N, D = feats.shape
            feats = feats.reshape(B * N, D)
            all_features.append(feats.cpu().numpy())

        all_features = np.concatenate(all_features, axis=0)  # (M, D)
        print(f"  总特征数: {all_features.shape[0]}, 维度: {all_features.shape[1]}")

        # Greedy Coreset 子采样
        n_coreset = max(1, int(all_features.shape[0] * self.coreset_ratio))
        coreset = self._greedy_coreset(all_features, n_coreset)
        self.memory_bank = torch.from_numpy(coreset).to(cfg.DEVICE)
        print(f"  Coreset大小: {self.memory_bank.shape[0]}")

    def _greedy_coreset(self, features, n_samples):
        """贪心coreset选择 - 最小化最大距离"""
        n = features.shape[0]
        if n_samples >= n:
            return features

        # 随机选择第一个点
        idx = np.random.choice(n)
        selected = [idx]
        # 每个点到最近选中点的距离
        min_distances = np.full(n, np.inf)

        for _ in tqdm(range(1, n_samples), desc="Coreset采样", leave=False):
            last = features[selected[-1]]
            dist = np.sum((features - last) ** 2, axis=1)
            min_distances = np.minimum(min_distances, dist)
            # 选距离最大的点
            next_idx = np.argmax(min_distances)
            selected.append(next_idx)

        return features[np.array(selected)]

    @torch.no_grad()
    def predict(self, imgs):
        """
        预测异常分数
        返回: image_score, anomaly_map
        """
        self.mae.eval()
        feats = self.mae.extract_patch_features(imgs)  # (B, N_patches, D)
        B, N, D = feats.shape

        # 计算每个patch到记忆库的最近邻距离
        feat_flat = feats.reshape(-1, D)  # (B*N, D)
        mem = self.memory_bank  # (M, D)

        # 分批计算距离以节省内存
        chunk_size = 1024
        distances = []
        for i in range(0, feat_flat.shape[0], chunk_size):
            chunk = feat_flat[i:i + chunk_size]
            # L2距离: ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a·b
            dist_chunk = (chunk ** 2).sum(dim=1, keepdim=True) + \
                         (mem ** 2).sum(dim=1) - \
                         2 * chunk @ mem.T
            dist_chunk = torch.sqrt(torch.clamp(dist_chunk, min=0))
            distances.append(dist_chunk.min(dim=1)[0])  # 最近邻距离

        distances = torch.cat(distances, dim=0).reshape(B, N)

        # 图像级分数 = 最大patch距离
        image_scores = distances.max(dim=1)[0]

        # 像素级异常图: reshape到空间grid
        h = w = int(N ** 0.5)
        anomaly_maps = distances.reshape(B, h, w)
        anomaly_maps = F.interpolate(
            anomaly_maps.unsqueeze(1), size=(cfg.IMG_SIZE, cfg.IMG_SIZE), mode='bilinear', align_corners=False
        ).squeeze(1)

        return image_scores.cpu().numpy(), anomaly_maps.cpu().numpy()


# ============================================================================
# Part 5: SimpleNet 实现
# ============================================================================

class SimpleNetDiscriminator(nn.Module):
    """简单判别器：将patch特征映射为异常分数"""
    def __init__(self, in_dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SimpleNet:
    """基于MAE特征+噪声判别器的异常检测"""
    def __init__(self, mae_model, noise_std=0.015):
        self.mae = mae_model
        self.noise_std = noise_std
        self.discriminator = SimpleNetDiscriminator(cfg.ENC_EMBED_DIM).to(cfg.DEVICE)

    def train(self, category, epochs=None):
        """训练判别器：用高斯噪声生成伪异常"""
        if epochs is None:
            epochs = cfg.SIMPLENET_EPOCHS

        self.mae.eval()
        dataset = MVTecDataset(category, mode='train', img_size=cfg.IMG_SIZE)
        loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)

        optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.LR)
        criterion = nn.BCEWithLogitsLoss()

        losses = []
        pbar = tqdm(range(epochs), desc=f"SimpleNet [{category}]")
        for epoch in pbar:
            epoch_losses = []
            for batch in loader:
                imgs = batch['image'].to(cfg.DEVICE)
                B = imgs.shape[0]

                # 提取正常特征
                with torch.no_grad():
                    feats = self.mae.extract_patch_features(imgs)  # (B, N, D)
                N = feats.shape[1]
                feats_flat = feats.reshape(-1, cfg.ENC_EMBED_DIM)  # (B*N, D)

                # 生成伪异常特征 (加高斯噪声)
                noise = torch.randn_like(feats_flat) * self.noise_std
                feats_noisy = feats_flat + noise

                # 标签: 正常=1, 伪异常=0
                all_feats = torch.cat([feats_flat, feats_noisy], dim=0)
                labels = torch.cat([
                    torch.ones(feats_flat.shape[0], device=cfg.DEVICE),
                    torch.zeros(feats_noisy.shape[0], device=cfg.DEVICE)
                ])

                # 训练判别器
                optimizer.zero_grad()
                logits = self.discriminator(all_feats)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)
            pbar.set_postfix({'loss': f'{avg_loss:.4f}'})

        return losses

    @torch.no_grad()
    def predict(self, imgs):
        """预测异常分数"""
        self.mae.eval()
        self.discriminator.eval()

        feats = self.mae.extract_patch_features(imgs)  # (B, N, D)
        B, N, D = feats.shape

        feats_flat = feats.reshape(-1, D)
        logits = self.discriminator(feats_flat)
        # sigmoid转换为概率，1-p为异常分数(正常=1 -> 异常=0)
        probs = torch.sigmoid(logits).reshape(B, N)
        anomaly_scores = 1.0 - probs  # 异常分数

        # 图像级分数
        image_scores = anomaly_scores.max(dim=1)[0]

        # 像素级异常图
        h = w = int(N ** 0.5)
        anomaly_maps = anomaly_scores.reshape(B, h, w)
        anomaly_maps = F.interpolate(
            anomaly_maps.unsqueeze(1), size=(cfg.IMG_SIZE, cfg.IMG_SIZE), mode='bilinear', align_corners=False
        ).squeeze(1)

        return image_scores.cpu().numpy(), anomaly_maps.cpu().numpy()


# ============================================================================
# Part 6: 评估指标 (从零实现)
# ============================================================================

def compute_auroc(scores, labels):
    """使用sklearn计算AUROC"""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, scores))


def compute_pixel_auroc(anomaly_maps, masks, labels):
    """
    计算Pixel-level AUROC
    anomaly_maps: list of (H, W) arrays
    masks: list of (H, W) arrays (0=normal, 1=anomalous)
    labels: list of int (0=normal, 1=anomalous) - 仅对异常样本计算
    """
    all_scores = []
    all_gts = []

    for amap, mask, label in zip(anomaly_maps, masks, labels):
        if label == 1 and mask.max() > 0:  # 仅异常样本且有ground truth
            all_scores.append(amap.flatten())
            all_gts.append(mask.flatten())

    if len(all_scores) == 0:
        return 0.5

    all_scores = np.concatenate(all_scores)
    all_gts = np.concatenate(all_gts)

    return compute_auroc(all_scores, all_gts)


def connected_components(binary_mask):
    """使用scipy.ndimage.label进行8连通分量标记"""
    binary_mask = (binary_mask > 0).astype(np.int32)
    labeled, n_comps = scipy_label(binary_mask, structure=np.ones((3, 3)))
    return labeled, n_comps


def compute_pro(anomaly_maps, masks, labels, n_thresholds=200):
    """
    计算PRO (Per-Region Overlap)
    对每个ground truth连通分量，计算在不同阈值下的overlap，积分得到PRO
    """
    all_pros = []
    thresholds = np.linspace(0, 1, n_thresholds)

    for amap, mask, label in zip(anomaly_maps, masks, labels):
        if label == 0 or mask.max() == 0:
            continue

        # 归一化异常图
        amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)

        # 找到ground truth连通分量
        comp_labels, n_comps = connected_components(mask)
        if n_comps == 0:
            continue

        # 对每个连通分量计算PRO
        per_region_pro = np.zeros(n_thresholds)
        for cid in range(1, n_comps + 1):
            comp_mask = (comp_labels == cid)
            comp_size = comp_mask.sum()
            if comp_size < 4:  # 忽略太小的分量
                continue

            for ti, thresh in enumerate(thresholds):
                pred = (amap_norm >= thresh)
                # Per-Region Overlap = |pred ∩ gt| / |gt|
                overlap = (pred & comp_mask).sum() / comp_size
                per_region_pro[ti] += overlap

        per_region_pro /= max(1, n_comps)
        all_pros.append(per_region_pro)

    if not all_pros:
        return 0.0

    # 平均所有图像的PRO，积分
    mean_pro_curve = np.mean(all_pros, axis=0)
    # Integration up to FPR=0.3 (standard)
    # We integrate the full curve
    pro_score = np.trapezoid(mean_pro_curve, thresholds)

    return float(pro_score)


def plot_roc_curve(image_scores, image_labels, pixel_scores, pixel_labels,
                   anomaly_maps, masks, test_labels, category, save_dir):
    """绘制并保存ROC曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Image-level ROC
    order = np.argsort(image_scores)[::-1]
    sorted_labels = np.asarray(image_labels)[order]
    n_pos = max(1, np.sum(sorted_labels == 1))
    n_neg = max(1, np.sum(sorted_labels == 0))
    tpr_img = np.cumsum(sorted_labels == 1) / n_pos
    fpr_img = np.cumsum(sorted_labels == 0) / n_neg
    fpr_img = np.concatenate([[0], fpr_img, [1]])
    tpr_img = np.concatenate([[0], tpr_img, [1]])
    img_auc = compute_auroc(image_scores, image_labels)

    axes[0].plot(fpr_img, tpr_img, 'b-', lw=2, label=f'AUROC={img_auc:.4f}')
    axes[0].plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title(f'Image-Level ROC - {category}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Pixel-level ROC
    px_scores_all = []
    px_labels_all = []
    for amap, mask, lbl in zip(anomaly_maps, masks, test_labels):
        if lbl == 1 and mask.max() > 0:
            px_scores_all.append(amap.flatten())
            px_labels_all.append(mask.flatten())
    if px_scores_all:
        px_scores_all = np.concatenate(px_scores_all)
        px_labels_all = np.concatenate(px_labels_all)
        order = np.argsort(px_scores_all)[::-1]
        sorted_px_labels = px_labels_all[order]
        n_pos_px = max(1, np.sum(sorted_px_labels == 1))
        n_neg_px = max(1, np.sum(sorted_px_labels == 0))
        tpr_px = np.cumsum(sorted_px_labels == 1) / n_pos_px
        fpr_px = np.cumsum(sorted_px_labels == 0) / n_neg_px
        fpr_px = np.concatenate([[0], fpr_px, [1]])
        tpr_px = np.concatenate([[0], tpr_px, [1]])
        px_auc = compute_pixel_auroc(anomaly_maps, masks, test_labels)
    else:
        fpr_px, tpr_px = [0, 1], [0, 1]
        px_auc = 0.5

    axes[1].plot(fpr_px, tpr_px, 'r-', lw=2, label=f'AUROC={px_auc:.4f}')
    axes[1].plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title(f'Pixel-Level ROC - {category}')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # PRO Curve
    thresholds = np.linspace(0, 1, 200)
    all_pro_curves = []
    for amap, mask, lbl in zip(anomaly_maps, masks, test_labels):
        if lbl == 0 or mask.max() == 0:
            continue
        amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
        comp_labels, n_comps = connected_components(mask)
        if n_comps == 0:
            continue
        per_region = np.zeros(len(thresholds))
        for cid in range(1, n_comps + 1):
            comp_mask = (comp_labels == cid)
            if comp_mask.sum() < 4:
                continue
            for ti, thresh in enumerate(thresholds):
                pred = (amap_norm >= thresh)
                per_region[ti] += (pred & comp_mask).sum() / comp_mask.sum()
        per_region /= max(1, n_comps)
        all_pro_curves.append(per_region)

    if all_pro_curves:
        mean_pro = np.mean(all_pro_curves, axis=0)
        pro_score = np.trapezoid(mean_pro, thresholds)
        axes[2].plot(thresholds, mean_pro, 'g-', lw=2, label=f'PRO={pro_score:.4f}')
    else:
        pro_score = 0.0
    axes[2].set_xlabel('Threshold')
    axes[2].set_ylabel('Per-Region Overlap')
    axes[2].set_title(f'PRO Curve - {category}')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"roc_{category}.png"), dpi=150)
    plt.close(fig)

    return img_auc, px_auc, pro_score


# ============================================================================
# Part 7: 可视化
# ============================================================================

def denorm(tensor):
    """ImageNet反归一化: (C,H,W) -> (H,W,C) numpy, clip [0,1]"""
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor.device).view(3, 1, 1)
    img = tensor * std + mean
    img = img.permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return img


def visualize_results(category, dataset, image_scores, anomaly_maps, method_name, save_dir):
    """可视化异常检测结果：原图、异常热力图、分割掩膜"""
    os.makedirs(save_dir, exist_ok=True)

    # 找到分数最高和最低的样本
    normal_indices = [i for i, l in enumerate(dataset.labels) if l == 0]
    anomaly_indices = [i for i, l in enumerate(dataset.labels) if l == 1]

    samples = []
    # 最低分的正常样本
    if normal_indices:
        idx = normal_indices[np.argmin([image_scores[i] for i in normal_indices])]
        samples.append(('Normal\n(low score)', idx))
    # 最高分的正常样本
    if normal_indices:
        idx = normal_indices[np.argmax([image_scores[i] for i in normal_indices])]
        samples.append(('Normal\n(high score)', idx))
    # 异常样本展示2个
    for k, idx in enumerate(anomaly_indices[:2]):
        samples.append((f'Anomaly {k+1}', idx))

    n_samples = len(samples)
    fig = plt.figure(figsize=(4 * n_samples, 10))

    for col, (title, idx) in enumerate(samples):
        item = dataset[idx]
        img = denorm(item['image'])
        mask = item['mask'].numpy()
        amap = anomaly_maps[idx]
        amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)

        # 原图
        ax1 = fig.add_subplot(2, n_samples, col + 1)
        ax1.imshow(np.clip(img, 0, 1))
        ax1.set_title(f'{title}\nScore={image_scores[idx]:.4f}', fontsize=9)
        ax1.axis('off')

        # 热力图叠加
        ax2 = fig.add_subplot(2, n_samples, n_samples + col + 1)
        ax2.imshow(np.clip(img, 0, 1))
        heatmap = ax2.imshow(amap_norm, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        ax2.set_title(f'Anomaly Heatmap', fontsize=9)
        ax2.axis('off')

    plt.colorbar(heatmap, ax=fig.axes, fraction=0.02, pad=0.02)
    fig.suptitle(f'{method_name} - {category} | Anomaly Detection Results', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"visualization_{category}_{method_name}.png"), dpi=150)
    plt.close(fig)


def visualize_comparison(category, dataset, results_dict, save_dir):
    """
    对比三个方法在重点样本上的表现
    results_dict: {method_name: {'scores': [...], 'maps': [...]}}
    """
    # 找异常样本
    anomaly_indices = [i for i, l in enumerate(dataset.labels) if l == 1]
    if len(anomaly_indices) < 2:
        return

    # 选2个异常样本 + 1个正常样本
    selected = anomaly_indices[:2]
    normal_idx = [i for i, l in enumerate(dataset.labels) if l == 0][0]
    selected.insert(0, normal_idx)

    methods = list(results_dict.keys())
    n_methods = len(methods)
    n_samples = len(selected)

    fig, axes = plt.subplots(n_samples, n_methods + 1, figsize=((n_methods + 1) * 4, n_samples * 4))

    if n_samples == 1:
        axes = axes.reshape(1, -1)
    if n_methods == 1:
        axes = axes.reshape(-1, 2)

    for row, idx in enumerate(selected):
        item = dataset[idx]
        img = denorm(item['image'])
        mask = item['mask'].numpy()
        label = item['label']

        # 原图
        axes[row, 0].imshow(np.clip(img, 0, 1))
        axes[row, 0].set_title(f'Input\n(GT: {"Anomaly" if label else "Normal"})', fontsize=10)
        axes[row, 0].axis('off')

        # 如果mask存在，显示轮廓
        if mask.max() > 0:
            axes[row, 0].contour(mask, levels=[0.5], colors='lime', linewidths=1)

        for col, method in enumerate(methods):
            amap = results_dict[method]['maps'][idx]
            amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
            score = results_dict[method]['scores'][idx]

            ax = axes[row, col + 1]
            ax.imshow(np.clip(img, 0, 1))
            ax.imshow(amap_norm, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            if mask.max() > 0:
                ax.contour(mask, levels=[0.5], colors='lime', linewidths=1)
            ax.set_title(f'{method}\nScore={score:.4f}', fontsize=10)
            ax.axis('off')

    fig.suptitle(f'Method Comparison - {category}', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"comparison_{category}.png"), dpi=150)
    plt.close(fig)


def plot_summary_table(all_results, save_dir):
    """绘制所有类别×所有方法的汇总表格图"""
    categories = sorted(all_results.keys())
    methods = list(all_results[categories[0]].keys())

    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(categories) * 0.9), 10))

    metrics = ['img_auc', 'px_auc']
    titles = ['Image-Level AUROC', 'Pixel-Level AUROC']
    target_lines = [0.95, 0.90]

    for ax_idx, (metric, title, target) in enumerate(zip(metrics, titles, target_lines)):
        ax = axes[ax_idx]
        x = np.arange(len(categories))
        width = 0.25
        colors = ['#2196F3', '#FF5722', '#4CAF50']

        for i, method in enumerate(methods):
            values = [all_results[cat][method].get(metric, 0) for cat in categories]
            bars = ax.bar(x + i * width, values, width, label=method, color=colors[i], alpha=0.85)
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f'{val:.3f}', ha='center', va='bottom', fontsize=6, rotation=90)

        ax.axhline(y=target, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Target ({target})')
        ax.set_xticks(x + width)
        ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(metric.upper())
        ax.set_title(title)
        ax.legend(loc='lower right', fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)

    fig.suptitle('MVTec AD - Anomaly Detection Performance Summary', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "summary_performance.png"), dpi=150)
    plt.close(fig)


# ============================================================================
# Part 8: 主流程
# ============================================================================

def evaluate_method(method_name, model_or_obj, category, dataset, is_mae=False):
    """评估单个方法"""
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    image_scores = []
    image_labels = []
    anomaly_maps = []
    masks = []

    if is_mae:
        # MAE: 直接使用重建误差
        for batch in tqdm(test_loader, desc=f"评估 {method_name} [{category}]"):
            img = batch['image'].to(cfg.DEVICE)
            amap = model_or_obj.compute_anomaly_map(img)
            score = amap.mean(dim=(1, 2, 3)).cpu().numpy()[0]
            image_scores.append(score)
            image_labels.append(batch['label'].item())
            anomaly_maps.append(amap.cpu().numpy()[0, 0])
            masks.append(batch['mask'].numpy()[0])
    else:
        # PatchCore / SimpleNet
        for batch in tqdm(test_loader, desc=f"评估 {method_name} [{category}]"):
            img = batch['image'].to(cfg.DEVICE)
            scores, amaps = model_or_obj.predict(img)
            image_scores.append(scores[0])
            image_labels.append(batch['label'].item())
            anomaly_maps.append(amaps[0])
            masks.append(batch['mask'].numpy()[0])

    img_auc = compute_auroc(image_scores, image_labels)
    px_auc = compute_pixel_auroc(anomaly_maps, masks, image_labels)
    pro = compute_pro(anomaly_maps, masks, image_labels)

    return {
        'img_auc': img_auc,
        'px_auc': px_auc,
        'pro': pro,
        'image_scores': image_scores,
        'image_labels': image_labels,
        'anomaly_maps': anomaly_maps,
        'masks': masks,
    }


def run_pipeline(categories=None):
    """运行完整流水线"""
    if categories is None:
        categories = cfg.CATEGORIES

    print(f"\n{'#'*60}")
    print(f"# 基于MAE自监督重建的精密零部件表面缺陷检测")
    print(f"# 对比方法: MAE Reconstruction | PatchCore | SimpleNet")
    print(f"# 类别: {categories}")
    print(f"# 设备: {cfg.DEVICE}")
    print(f"{'#'*60}\n")

    # Step 1: 解压数据集
    print("\n[Step 1] 解压数据集...")
    extract_dataset()

    all_results = {}

    for category in categories:
        print(f"\n{'='*60}")
        print(f"处理类别: {category}")
        print(f"{'='*60}")

        # Step 2: 训练MAE
        print(f"\n  [Step 2] MAE预训练...")
        mae_model = train_mae_category(category)
        if mae_model is None:
            continue

        # 准备测试数据
        test_dataset = MVTecDataset(category, mode='test', img_size=cfg.IMG_SIZE)
        if len(test_dataset) == 0:
            print(f"  [{category}] 无测试数据，跳过")
            continue

        # Step 3: MAE重建评估
        print(f"\n  [Step 3] MAE重建异常检测评估...")
        mae_results = evaluate_method("MAE", mae_model, category, test_dataset, is_mae=True)

        # Step 4: PatchCore评估
        print(f"\n  [Step 4] PatchCore评估...")
        patchcore = PatchCore(mae_model, coreset_ratio=cfg.CORESET_RATIO)
        patchcore.build_memory_bank(category)
        pc_results = evaluate_method("PatchCore", patchcore, category, test_dataset, is_mae=False)

        # Step 5: SimpleNet评估
        print(f"\n  [Step 5] SimpleNet评估...")
        simplenet = SimpleNet(mae_model, noise_std=cfg.NOISE_STD)
        simplenet.train(category)
        sn_results = evaluate_method("SimpleNet", simplenet, category, test_dataset, is_mae=False)

        # 汇总结果
        all_results[category] = {
            'MAE': mae_results,
            'PatchCore': pc_results,
            'SimpleNet': sn_results,
        }

        # 打印结果
        print(f"\n  {'='*50}")
        print(f"  [{category}] 结果汇总:")
        print(f"  {'方法':<15} {'Image AUROC':<14} {'Pixel AUROC':<14} {'PRO':<14}")
        print(f"  {'-'*55}")
        for method, res in [('MAE', mae_results), ('PatchCore', pc_results), ('SimpleNet', sn_results)]:
            print(f"  {method:<15} {res['img_auc']:<14.4f} {res['px_auc']:<14.4f} {res['pro']:<14.4f}")

        # 保存结果
        cat_save_dir = os.path.join(cfg.RESULT_DIR, category)
        os.makedirs(cat_save_dir, exist_ok=True)

        # ROC曲线
        plot_roc_curve(
            mae_results['image_scores'], mae_results['image_labels'],
            None, None,
            mae_results['anomaly_maps'], mae_results['masks'], mae_results['image_labels'],
            category, cat_save_dir
        )

        # 单独为每个method画ROC
        for method, res in [('MAE', mae_results), ('PatchCore', pc_results), ('SimpleNet', sn_results)]:
            _ = plot_roc_curve(
                res['image_scores'], res['image_labels'],
                None, None,
                res['anomaly_maps'], res['masks'], res['image_labels'],
                f"{category}_{method}", cat_save_dir
            )

        # 可视化
        for method, res in [('MAE', mae_results), ('PatchCore', pc_results), ('SimpleNet', sn_results)]:
            visualize_results(category, test_dataset, res['image_scores'],
                            res['anomaly_maps'], method, cat_save_dir)

        # 三方法对比可视化
        visualize_comparison(category, test_dataset, {
            'MAE': {'scores': mae_results['image_scores'], 'maps': mae_results['anomaly_maps']},
            'PatchCore': {'scores': pc_results['image_scores'], 'maps': pc_results['anomaly_maps']},
            'SimpleNet': {'scores': sn_results['image_scores'], 'maps': sn_results['anomaly_maps']},
        }, cat_save_dir)

    # Step 6: 汇总图
    if all_results:
        print(f"\n[Step 6] 生成汇总图表...")
        plot_summary_table(all_results, cfg.RESULT_DIR)

    # 最终结果表
    print(f"\n{'='*80}")
    print("最终结果汇总")
    print(f"{'='*80}")
    print(f"{'类别':<15} {'方法':<15} {'Image AUROC':<14} {'Pixel AUROC':<14} {'PRO':<14}")
    print(f"{'-'*70}")
    for cat in sorted(all_results.keys()):
        for method in ['MAE', 'PatchCore', 'SimpleNet']:
            r = all_results[cat][method]
            print(f"{cat:<15} {method:<15} {r['img_auc']:<14.4f} {r['px_auc']:<14.4f} {r['pro']:<14.4f}")
    print(f"{'='*80}")

    return all_results


if __name__ == "__main__":
    cfg.setup()
    results = run_pipeline()
    print("\n完成！所有结果保存在:", cfg.RESULT_DIR)
