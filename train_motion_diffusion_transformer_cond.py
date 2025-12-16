import os
import glob
import math
import argparse
import copy
from typing import Tuple, List, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda import amp
from tqdm import tqdm


# =========================
# Dataset with conditional labels + mask
# =========================

class MotionConditionalDataset(Dataset):
    """
    从 data_root/condition_name/*.npy 结构中加载数据。

    - 子文件夹名作为条件标签，比如: walk, run, turn_left, turn_right
    - 每个 .npy: (T, D)
    - 支持:
        * dog / robot 模式
        * pose_only: 只用前 82/49 维
        * 随机裁剪或零填充到固定 seq_len
        * 可选全局 mean/std 标准化
        * 返回 mask: 哪些帧是有效的（非 padding）
    """

    def __init__(
        self,
        data_root: str,
        mode: str = "dog",
        seq_len: int = 64,
        pose_only: bool = False,
        normalize: bool = True,
    ):
        super().__init__()
        assert mode in ["dog", "robot"]
        self.mode = mode
        self.seq_len = seq_len
        self.pose_only = pose_only
        self.normalize = normalize

        # 扫描子目录: 每个子目录是一个条件类
        self.samples = []  # list of (path, class_name)
        class_names = []
        for cond_dir in sorted(os.listdir(data_root)):
            full_dir = os.path.join(data_root, cond_dir)
            if not os.path.isdir(full_dir):
                continue
            npy_paths = sorted(glob.glob(os.path.join(full_dir, "*.npy")))
            if len(npy_paths) == 0:
                continue
            class_names.append(cond_dir)
            for p in npy_paths:
                self.samples.append((p, cond_dir))

        if len(self.samples) == 0:
            raise ValueError(f"No .npy files found under {data_root}/*/*.npy")

        # 建立 class_name -> id 的映射
        self.class_names: List[str] = sorted(list(set(class_names)))
        self.class_to_id: Dict[str, int] = {
            name: i for i, name in enumerate(self.class_names)
        }
        self.num_classes = len(self.class_names)
        print(f"[Dataset] Found classes: {self.class_names}")

        # 看第一个文件的维度
        test_arr = np.load(self.samples[0][0])
        if test_arr.ndim != 2:
            raise ValueError("Expected each .npy to have shape (T, D)")
        _, D0 = test_arr.shape

        # 决定用多少维
        if pose_only:
            if mode == "dog":
                self.input_dim = min(D0, 82)  # 前 82 维
            else:
                self.input_dim = min(D0, 49)  # 前 49 维
        else:
            self.input_dim = D0

        print(f"[Dataset] Using input_dim={self.input_dim} (pose_only={pose_only}, mode={mode})")

        # 计算全局标准化统计
        if self.normalize:
            self.mean, self.std = self._compute_normalization_stats()
        else:
            self.mean = np.zeros(self.input_dim, dtype=np.float32)
            self.std = np.ones(self.input_dim, dtype=np.float32)

    def _compute_normalization_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        print("[Dataset] Computing normalization statistics over all data ...")
        mean = None
        m2 = None
        count = 0

        for path, _ in tqdm(self.samples):
            x = np.load(path)  # (T, D_total)
            x = x[:, :self.input_dim]
            T, D = x.shape
            x = x.reshape(-1, D)

            if mean is None:
                mean = np.zeros(D, dtype=np.float64)
                m2 = np.zeros(D, dtype=np.float64)

            for i in range(x.shape[0]):
                count += 1
                delta = x[i] - mean
                mean += delta / count
                m2 += delta * (x[i] - mean)

        var = m2 / max(count - 1, 1)
        std = np.sqrt(var + 1e-8)
        mean = mean.astype(np.float32)
        std = std.astype(np.float32)
        print("[Dataset] Done. mean[:5] =", mean[:5], "std[:5] =", std[:5])
        return mean, std

    def __len__(self):
        return len(self.samples)

    def _load_and_preprocess(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        返回:
          x: (T_out, C)
          mask: (T_out,)
        """
        path, _ = self.samples[idx]
        data = np.load(path).astype(np.float32)  # (T, D_total)
        data = data[:, :self.input_dim]
        T, D = data.shape

        # 标准化
        if self.normalize:
            data = (data - self.mean) / self.std

        # 随机裁剪或零填充到固定 seq_len
        if T >= self.seq_len:
            # 随机选一段
            start = np.random.randint(0, T - self.seq_len + 1)
            x = data[start:start + self.seq_len]  # (seq_len, D)
            mask = np.ones(self.seq_len, dtype=np.float32)
        else:
            # 零填充
            x = np.zeros((self.seq_len, D), dtype=np.float32)
            x[:T] = data
            mask = np.zeros(self.seq_len, dtype=np.float32)
            mask[:T] = 1.0

        return x.astype(np.float32), mask

    def __getitem__(self, idx):
        path, class_name = self.samples[idx]
        class_id = self.class_to_id[class_name]
        x, mask = self._load_and_preprocess(idx)  # x: (T, C), mask: (T,)
        x = x.T  # (C, T)
        return (
            torch.from_numpy(x),
            torch.tensor(class_id, dtype=torch.long),
            torch.from_numpy(mask),
        )


# =========================
# AnyTop-style training enhancements: balanced sampler + EMA + monitor sampling
# =========================

def _build_balanced_dataloader(dataset, batch_size: int, num_workers: int = 4):
    """
    类似 AnyTop 的 --balanced：
    用 WeightedRandomSampler 让每个类别被采样的概率接近均匀，
    避免某个类别样本太多导致模型只学会一个动作。
    需要 dataset 提供 .samples, .class_to_id, .class_names
    """
    if getattr(dataset, "class_names", None) is None or getattr(dataset, "class_to_id", None) is None:
        raise ValueError("Dataset must expose .class_names and .class_to_id for balanced sampling.")

    # dataset.samples: List[(path, cond_name)]
    labels = [dataset.class_to_id[cond_name] for _, cond_name in dataset.samples]

    class_counts: Dict[int, int] = {}
    for l in labels:
        class_counts[l] = class_counts.get(l, 0) + 1

    # 频率越低，权重越大
    weights = [1.0 / class_counts[l] for l in labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        drop_last=True,
    )
    return loader


class EMA:
    """
    标准的 Exponential Moving Average：

        ema_param = decay * ema_param + (1 - decay) * param

    推断时用 ema_model 比直接用当前 model 的效果通常更稳定。
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        ema_state = self.ema_model.state_dict()
        model_state = model.state_dict()
        d = self.decay
        for k, v in ema_state.items():
            v.copy_(v * d + (1.0 - d) * model_state[k].detach())


@torch.no_grad()
def _generate_monitor_samples(
    model: nn.Module,
    diffusion: "GaussianDiffusion1D",
    dataset: "MotionConditionalDataset",
    seq_len: int,
    device: torch.device,
    out_dir: str,
    epoch: int,
    num_samples_per_class: int,
    guidance_scale: float,
    uncond_id: int,
):
    """
    每个保存 ckpt 的 epoch，给每个类别生成少量样本，保存为 .npy，
    方便用 vis.py 等工具做可视化检查。
    """
    os.makedirs(out_dir, exist_ok=True)

    in_channels = dataset.input_dim
    class_names = dataset.class_names

    mean = torch.from_numpy(dataset.mean).to(device).view(1, in_channels, 1)
    std = torch.from_numpy(dataset.std).to(device).view(1, in_channels, 1)

    model.eval()
    for class_idx, class_name in enumerate(class_names):
        B = num_samples_per_class
        # 从高斯噪声开始
        x_t = torch.randn(B, in_channels, seq_len, device=device)

        for t_step in reversed(range(diffusion.timesteps)):
            t = torch.full((B,), t_step, dtype=torch.long, device=device)

            y_cond = torch.full((B,), class_idx, dtype=torch.long, device=device)
            y_uncond = torch.full((B,), uncond_id, dtype=torch.long, device=device)

            # CFG
            eps_cond = model(x_t, t, y_cond)
            eps_uncond = model(x_t, t, y_uncond)
            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

            x_t = diffusion.p_sample_with_eps(x_t, t, eps)

        # 反标准化回原始特征空间
        x0 = x_t * std + mean      # (B,C,T)
        x0_np = x0.permute(0, 2, 1).cpu().numpy()  # (B,T,C)

        for i in range(B):
            np.save(
                os.path.join(out_dir, f"epoch{epoch:04d}_{class_name}_{i}.npy"),
                x0_np[i],
            )


# =========================
# 1D Gaussian Diffusion (DDPM) on sequences (C, T)
# =========================

class GaussianDiffusion1D:
    """
    标准 DDPM，在 R^{C x T} 上做高斯扩散。
    模型预测 eps_theta(x_t, t, y)。
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ):
        self.timesteps = timesteps
        self.device = device

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = alphas_cumprod.to(device)
        self.alphas_cumprod_prev = alphas_cumprod_prev.to(device)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance = torch.log(self.posterior_variance.clamp(min=1e-20))
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * torch.sqrt(self.alphas)
            / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        """
        前向过程 q(x_t | x_0)。

        x0 : (B, C, T)
        t  : (B,) Long
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_ac_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_om_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        x_t = sqrt_ac_t * x0 + sqrt_om_t * noise
        return x_t, noise

    def p_sample_with_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps_theta: torch.Tensor) -> torch.Tensor:
        """
        使用给定的 eps_theta (可以是 guidance 后的混合噪声) 做单步采样。

        x_t : (B, C, T)
        t   : (B,) Long
        eps_theta : (B, C, T)
        """
        beta_t = self.betas[t].view(-1, 1, 1)
        sqrt_one_minus_ac_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_ac_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)

        # x0 估计
        x0_pred = (x_t - sqrt_one_minus_ac_t * eps_theta) / (sqrt_ac_t + 1e-8)

        # posterior 均值
        mean = (
            self.posterior_mean_coef1[t].view(-1, 1, 1) * x0_pred
            + self.posterior_mean_coef2[t].view(-1, 1, 1) * x_t
        )

        noise = torch.randn_like(x_t)
        # t=0 时直接返回均值
        mask = (t > 0).float().view(-1, 1, 1)
        var = self.posterior_variance[t].view(-1, 1, 1)
        sample = mean + mask * torch.sqrt(var) * noise
        return sample


# =========================
# Quaternion helpers + RIC->3D (torch 版)
# =========================

def qinv_torch(q: torch.Tensor) -> torch.Tensor:
    """
    q: (..., 4), scalar-first (w, x, y, z)
    """
    mask = torch.ones_like(q)
    mask[..., 1:] = -mask[..., 1:]
    return q * mask


def qrot_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Rotate vector(s) v about the rotation described by quaternion(s) q.

    q: (..., 4)
    v: (..., 3)
    """
    orig_shape = v.shape
    q_flat = q.reshape(-1, 4)
    v_flat = v.reshape(-1, 3)

    qvec = q_flat[:, 1:]
    uv = torch.cross(qvec, v_flat, dim=1)
    uuv = torch.cross(qvec, uv, dim=1)
    return (v_flat + 2 * (q_flat[:, :1] * uv + uuv)).reshape(orig_shape)


def recover_from_ric_torch(motion: torch.Tensor, joints_num: int) -> torch.Tensor:
    """
    将 RIC 表示恢复到世界坐标系关节位置（简化版，只考虑根关节+相对位置）。

    motion: (B, T, C) 特征
      dog 模式参考 Motion from Anytop:
        [0] yaw_rot_velocity
        [1] root_x_vel
        [2] root_z_vel
        [3] root_y
        [4:4+ (J-1)*3] 其他 J-1 个关节的相对位置 (X,Y,Z)，以 root 为参考
    joints_num: J, 包含 root

    返回:
      positions: (B, T, J, 3)
    """
    B, T, C = motion.shape

    # root 高度
    root_y = motion[..., 3:4]  # (B,T,1)

    # root 在 XZ 平面的速度
    root_vel_xz = motion[..., 1:3]  # (B,T,2)
    # 积分得到位移 (这里只是简单累加，dt=1)
    root_pos_xz = torch.cumsum(root_vel_xz, dim=1)  # (B,T,2)

    # root 的位置 (X, Y, Z)
    r_pos = torch.zeros(B, T, 3, device=motion.device, dtype=motion.dtype)
    r_pos[..., 0] = root_pos_xz[..., 0]
    r_pos[..., 2] = root_pos_xz[..., 1]
    r_pos[..., 1] = root_y[..., 0]

    # 其他 J-1 个关节的相对位置
    feat_joints = motion[..., 4:4 + (joints_num - 1) * 3]  # (B,T,(J-1)*3)
    feat_joints = feat_joints.view(B, T, joints_num - 1, 3)

    # yaw 角速度积分成 yaw 角（只做一个简单版本）
    yaw_vel = motion[..., 0]  # (B,T)
    yaw = torch.cumsum(yaw_vel, dim=1)
    # 构造 quaternion: 只绕 Y 轴旋转
    half = yaw / 2.0
    qw = torch.cos(half)
    qy = torch.sin(half)
    qx = torch.zeros_like(qy)
    qz = torch.zeros_like(qy)
    q = torch.stack([qw, qx, qy, qz], dim=-1)  # (B,T,4)

    # 把相对位置从“朝向局部坐标系”转回世界
    positions = feat_joints  # (B,T,J-1,3)
    q_inv = qinv_torch(q)                                    # (B,T,4)
    q_inv = q_inv.unsqueeze(2)                               # (B,T,1,4)
    q_inv = q_inv.expand(-1, -1, joints_num - 1, -1)         # (B,T,J-1,4)
    positions = qrot_torch(q_inv, positions)                 # (B,T,J-1,3)

    # 加 root 的 XZ
    positions[..., 0] += r_pos[..., 0].unsqueeze(2)          # X
    positions[..., 2] += r_pos[..., 2].unsqueeze(2)          # Z

    # 拼上 root
    root = r_pos.unsqueeze(2)                                # (B,T,1,3)
    positions = torch.cat([root, positions], dim=2)          # (B,T,J,3)

    return positions


# ========
# Transformer 模型: eps_theta(x_t, t, y)
# ========

class MotionTransformer(nn.Module):
    """
    Transformer encoder + Temporal Conv，用于在 (C, T) 上做噪声预测。
    支持:
      - 时间步嵌入 t_emb
      - 条件类别嵌入 class_emb (含一个额外 uncond 类用于 CFG)
      - 显式时间卷积强化时间建模
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        num_classes: int,   # data_classes + 1 (uncond)
        model_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        time_emb_dim: int = 256,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.model_dim = model_dim

        # 输入 x: (B, C, T) -> (B, T, model_dim)
        self.input_proj = nn.Linear(in_channels, model_dim)

        # 可学习位置编码
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, model_dim))

        # 时间步嵌入
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, model_dim),
        )

        # 条件类别嵌入
        self.class_emb = nn.Embedding(num_classes, model_dim)

        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 用 1D Conv 进一步处理时间维 (可选增强)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
        )

        # 输出层: (B, T, model_dim) -> (B, T, C)
        self.output_proj = nn.Linear(model_dim, in_channels)

        self._init_parameters()

    def _init_parameters(self):
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, T)
        t: (B,)
        y: (B,) class id (包含 uncond id)
        """
        B, C, T = x.shape
        assert T <= self.seq_len

        x = x.permute(0, 2, 1)      # (B, T, C)
        h = self.input_proj(x)      # (B, T, model_dim)

        # 时间位置编码 (pad 到 seq_len)
        pos = self.pos_embedding[:, :T, :]       # (1, T, model_dim)
        h = h + pos

        # 时间步嵌入
        t_norm = (t.float() / (self.seq_len + 1)).view(B, 1)  # 简单归一化
        t_emb = self.time_mlp(t_norm.unsqueeze(-1))           # (B, 1, model_dim)
        h = h + t_emb

        # 条件类别嵌入
        y_emb = self.class_emb(y).view(B, 1, -1)  # (B,1,model_dim)
        h = h + y_emb

        # Transformer 编码
        h = self.transformer(h)  # (B, T, model_dim)

        # 时间卷积增强
        h_conv = h.permute(0, 2, 1)  # (B, model_dim, T)
        h_conv = self.temporal_conv(h_conv)  # (B, model_dim, T)
        h = h + h_conv.permute(0, 2, 1)      # 残差

        # 输出 eps 预测
        eps = self.output_proj(h)            # (B, T, C)
        eps = eps.permute(0, 2, 1)           # (B, C, T)
        return eps


# ==========
# Training
# ==========

def train(
    data_root: str,
    mode: str = "dog",
    pose_only: bool = False,
    seq_len: int = 64,
    batch_size: int = 16,
    num_epochs: int = 100,
    lr: float = 1e-4,
    diffusion_steps: int = 1000,
    device: str = None,
    save_dir: str = "./checkpoints_transformer_cfg",
    model_dim: int = 256,
    num_layers: int = 6,
    num_heads: int = 8,
    normalize: bool = True,
    p_uncond: float = 0.1,    # classifier-free guidance 概率
    lambda_vel: float = 0.05,
    lambda_var: float = 0.05,
    lambda_xyz: float = 0.1,
    lambda_vel_xyz: float = 0.1,
    # ---- 训练技巧 ----
    use_amp: bool = True,
    grad_clip: float = 1.0,
    use_ema: bool = True,
    ema_decay: float = 0.999,
    balanced: bool = False,
    gen_during_training: bool = False,
    num_eval_samples: int = 2,
    guidance_scale_eval: float = 3.0,
    ckpt_interval: int = 1,
):
    """
    主训练循环：在原始版本基础上，加入：
      - class-balanced sampler（balanced）
      - EMA 权重（use_ema）
      - AMP 混合精度（use_amp）
      - 梯度裁剪（grad_clip）
      - 训练中定期生成监控样本（gen_during_training）
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(save_dir, exist_ok=True)

    dataset = MotionConditionalDataset(
        data_root=data_root,
        mode=mode,
        seq_len=seq_len,
        pose_only=pose_only,
        normalize=normalize,
    )

    # 构建 dataloader：是否启用 balanced 采样
    if balanced:
        dataloader = _build_balanced_dataloader(dataset, batch_size=batch_size, num_workers=4)
        print("[Train] Using balanced sampler.")
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            drop_last=True,
        )

    in_channels = dataset.input_dim
    num_data_classes = dataset.num_classes
    num_model_classes = num_data_classes + 1   # 最后一个是 uncond
    uncond_id = num_data_classes

    # dog: 27 joints, robot: 16 joints（仅影响 3D loss 的链结构）
    joints_num = 27 if mode == "dog" else 16

    model = MotionTransformer(
        in_channels=in_channels,
        seq_len=seq_len,
        num_classes=num_model_classes,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        time_emb_dim=model_dim,
    ).to(device)

    diffusion = GaussianDiffusion1D(
        timesteps=diffusion_steps,
        device=device,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = amp.GradScaler(enabled=use_amp)

    ema = EMA(model, decay=ema_decay) if use_ema else None

    # 把 mean/std 也放到 device 上，用于 3D loss
    mean_t = torch.from_numpy(dataset.mean).to(device).view(1, in_channels, 1)
    std_t = torch.from_numpy(dataset.std).to(device).view(1, in_channels, 1)

    global_step = 0
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_x, batch_y, batch_mask in pbar:
            batch_x = batch_x.to(device)       # (B, C, T)
            batch_y = batch_y.to(device)       # (B,)
            batch_mask = batch_mask.to(device) # (B, T)

            B, C, T = batch_x.shape
            t = torch.randint(0, diffusion.timesteps, (B,), device=device).long()

            # classifier-free guidance: 随机把一部分 y 变成 uncond_id
            y_model = batch_y.clone()
            drop_mask = (torch.rand(B, device=device) < p_uncond)
            y_model[drop_mask] = uncond_id

            optimizer.zero_grad(set_to_none=True)

            # ===== AMP 前向 =====
            with amp.autocast(dtype=torch.float16, enabled=use_amp):
                # 前向扩散
                x_t, noise = diffusion.q_sample(batch_x, t)

                # 模型预测噪声
                noise_pred = model(x_t, t, y_model)

                # ---------- 噪声损失：只在有效帧上算，且 root 通道降权 ----------
                mask = batch_mask.view(B, 1, T)              # (B,1,T)

                w = torch.ones_like(noise)                   # (B,C,T)
                # 降低前几个 root / root-vel 通道的权重
                root_channels = min(4, C)  # 0:rot_vel,1:root_x,2:root_z,3:root_y
                w[:, :root_channels, :] *= 0.2

                mse_per = (noise - noise_pred) ** 2          # (B,C,T)
                loss_noise = (mse_per * w * mask).sum() / ((w * mask).sum() + 1e-8)

                # ---------- 还原 x0_pred（在特征空间） ----------
                ac_t = diffusion.alphas_cumprod[t].view(-1, 1, 1)
                sqrt_ac_t = torch.sqrt(ac_t)
                sqrt_om_t = diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
                x0_pred = (x_t - sqrt_om_t * noise_pred) / (sqrt_ac_t + 1e-8)  # (B,C,T)

                # ---------- feature-space velocity loss ----------
                if lambda_vel > 0.0 and T > 1:
                    vel_pred_f = x0_pred[:, :, 1:] - x0_pred[:, :, :-1]
                    vel_true_f = batch_x[:, :, 1:] - batch_x[:, :, :-1]
                    vel_mask = (batch_mask[:, 1:] * batch_mask[:, :-1]).view(B, 1, T-1)
                    l1_per = torch.abs(vel_pred_f - vel_true_f)
                    loss_vel_feat = (l1_per * vel_mask).sum() / (vel_mask.sum() * C + 1e-8)
                else:
                    loss_vel_feat = torch.tensor(0.0, device=device)

                # ---------- feature-space variance loss ----------
                if lambda_var > 0.0:
                    mask_t = batch_mask.view(B, 1, T)
                    x0_true_f = batch_x

                    mean_true = (x0_true_f * mask_t).sum(dim=2, keepdim=True) / (mask_t.sum(dim=2, keepdim=True) + 1e-8)
                    var_true = ((x0_true_f - mean_true) ** 2 * mask_t).sum(dim=2) / (mask_t.sum(dim=2) + 1e-8)  # (B,C)

                    mean_pred = (x0_pred * mask_t).sum(dim=2, keepdim=True) / (mask_t.sum(dim=2, keepdim=True) + 1e-8)
                    var_pred = ((x0_pred - mean_pred) ** 2 * mask_t).sum(dim=2) / (mask_t.sum(dim=2) + 1e-8)      # (B,C)

                    loss_var_feat = F.l1_loss(var_pred, var_true)
                else:
                    loss_var_feat = torch.tensor(0.0, device=device)

                # ---------- 3D 关节位置 & 速度 loss ----------
                # 反标准化回原始尺度
                x0_true_un = batch_x * std_t + mean_t      # (B,C,T)
                x0_pred_un = x0_pred * std_t + mean_t

                # (B,T,C)
                x0_true_bt = x0_true_un.permute(0, 2, 1)
                x0_pred_bt = x0_pred_un.permute(0, 2, 1)

                loss_xyz = torch.tensor(0.0, device=device)
                loss_vel_xyz = torch.tensor(0.0, device=device)

                if (lambda_xyz > 0.0 or lambda_vel_xyz > 0.0) and C >= 4 + (joints_num - 1) * 3:
                    # (B,T,J,3)
                    pos_true = recover_from_ric_torch(x0_true_bt, joints_num)
                    pos_pred = recover_from_ric_torch(x0_pred_bt, joints_num)

                    # 3D 位置 loss
                    if lambda_xyz > 0.0:
                        mask_bt = batch_mask.view(B, T, 1, 1)  # (B,T,1,1)
                        l_pos = ((pos_true - pos_pred) ** 2 * mask_bt).sum() / (mask_bt.sum() * joints_num * 3 + 1e-8)
                        loss_xyz = l_pos

                    # 3D 速度 loss
                    if lambda_vel_xyz > 0.0 and T > 1:
                        vel_true_xyz = pos_true[:, 1:, :, :] - pos_true[:, :-1, :, :]
                        vel_pred_xyz = pos_pred[:, 1:, :, :] - pos_pred[:, :-1, :, :]

                        vel_mask_bt = (batch_mask[:, 1:] * batch_mask[:, :-1]).view(B, T-1, 1, 1)
                        l_vel = ((vel_true_xyz - vel_pred_xyz) ** 2 * vel_mask_bt).sum() / (
                            vel_mask_bt.sum() * joints_num * 3 + 1e-8
                        )
                        loss_vel_xyz = l_vel

                # 总 loss
                loss = (
                    loss_noise
                    + lambda_vel * loss_vel_feat
                    + lambda_var * loss_var_feat
                    + lambda_xyz * loss_xyz
                    + lambda_vel_xyz * loss_vel_xyz
                )

            # ===== 反向 + 梯度裁剪 + EMA =====
            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip is not None and grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip is not None and grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            if ema is not None:
                ema.update(model)

            global_step += 1
            epoch_loss += float(loss.item())
            num_batches += 1

            pbar.set_postfix({
                "loss": float(loss.item()),
                "noise": float(loss_noise.item()),
                "vel_f": float(loss_vel_feat.item()),
                "var_f": float(loss_var_feat.item()),
                "xyz": float(loss_xyz.item()),
                "vel_xyz": float(loss_vel_xyz.item()),
            })

        avg_loss = epoch_loss / max(1, num_batches)
        print(f"[Train] Epoch {epoch+1} finished. avg_loss={avg_loss:.6f}")

        # ===== 保存 ckpt（支持间隔保存 + EMA + 可选监控采样）=====
        if (epoch + 1) % ckpt_interval == 0:
            ckpt_path = os.path.join(save_dir, f"model_epoch_{epoch+1}.pt")
            state = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "data_root": data_root,
                "mode": mode,
                "pose_only": pose_only,
                "mean": dataset.mean,
                "std": dataset.std,
                "class_names": dataset.class_names,
                "diffusion_steps": diffusion_steps,
                "model_dim": model_dim,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "normalize": normalize,
                "p_uncond": p_uncond,
                "lambda_vel": lambda_vel,
                "lambda_var": lambda_var,
                "lambda_xyz": lambda_xyz,
                "lambda_vel_xyz": lambda_vel_xyz,
                "joints_num": joints_num,
            }
            if ema is not None:
                state["ema_state_dict"] = ema.ema_model.state_dict()
                state["ema_decay"] = ema.decay

            torch.save(state, ckpt_path)
            print(f"[Train] Saved checkpoint to {ckpt_path}")

            if gen_during_training:
                try:
                    monitor_dir = os.path.join(save_dir, "monitor_samples")
                    _generate_monitor_samples(
                        model=ema.ema_model if ema is not None else model,
                        diffusion=diffusion,
                        dataset=dataset,
                        seq_len=seq_len,
                        device=device,
                        out_dir=monitor_dir,
                        epoch=epoch + 1,
                        num_samples_per_class=num_eval_samples,
                        guidance_scale=guidance_scale_eval,
                        uncond_id=uncond_id,
                    )
                    print(f"[Train] Wrote monitor samples to {monitor_dir}")
                except Exception as e:
                    print(f"[Train][WARN] Failed to generate monitor samples: {e}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a conditional motion diffusion Transformer (AnyTop-style improvements)."
    )
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Root dir with subfolders per condition, e.g., data_root/walk/*.npy"
    )
    parser.add_argument(
        "--mode", type=str, default="dog", choices=["dog", "robot"],
        help="dog or robot; only affects pose_only feature dims and joints_num."
    )
    parser.add_argument(
        "--pose_only", action="store_true",
        help="Use only first dims for pose (dog:82/robot:49) if available."
    )
    parser.add_argument(
        "--seq_len", type=int, default=64,
        help="Fixed sequence length (time dimension) for training."
    )
    parser.add_argument(
        "--batch_size", type=int, default=16,
        help="Batch size."
    )
    parser.add_argument(
        "--num_epochs", type=int, default=100,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate."
    )
    parser.add_argument(
        "--diffusion_steps", type=int, default=1000,
        help="Number of diffusion steps (DDPM timesteps)."
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device string, e.g. 'cuda:0'. If None, auto-detect."
    )
    parser.add_argument(
        "--save_dir", type=str, default="./checkpoints_transformer_cfg",
        help="Where to save checkpoints."
    )
    parser.add_argument(
        "--model_dim", type=int, default=256,
        help="Transformer hidden dimension."
    )
    parser.add_argument(
        "--num_layers", type=int, default=6,
        help="Number of Transformer encoder layers."
    )
    parser.add_argument(
        "--num_heads", type=int, default=8,
        help="Number of attention heads."
    )
    parser.add_argument(
        "--no_normalize", action="store_true",
        help="Disable global mean/std normalization."
    )
    parser.add_argument(
        "--p_uncond", type=float, default=0.1,
        help="Probability to drop condition (for classifier-free guidance)."
    )
    parser.add_argument(
        "--lambda_vel", type=float, default=0.05,
        help="Weight for feature-space velocity loss."
    )
    parser.add_argument(
        "--lambda_var", type=float, default=0.05,
        help="Weight for feature-space variance loss."
    )
    parser.add_argument(
        "--lambda_xyz", type=float, default=0.1,
        help="Weight for 3D joint position loss."
    )
    parser.add_argument(
        "--lambda_vel_xyz", type=float, default=0.1,
        help="Weight for 3D joint velocity loss."
    )

    # ---- 训练技巧相关 flag ----
    parser.add_argument(
        "--no_amp", action="store_true",
        help="Disable mixed-precision (AMP). Enabled by default."
    )
    parser.add_argument(
        "--grad_clip", type=float, default=1.0,
        help="Gradient clipping value (max global norm). Set <=0 to disable."
    )
    parser.add_argument(
        "--use_ema", action="store_true",
        help="Enable EMA of model weights."
    )
    parser.add_argument(
        "--ema_decay", type=float, default=0.999,
        help="EMA decay factor."
    )
    parser.add_argument(
        "--balanced", action="store_true",
        help="Use a class-balanced sampler over motions."
    )
    parser.add_argument(
        "--gen_during_training", action="store_true",
        help="Generate a few monitoring samples at each checkpoint."
    )
    parser.add_argument(
        "--num_eval_samples", type=int, default=2,
        help="Number of samples per class for --gen_during_training."
    )
    parser.add_argument(
        "--guidance_scale_eval", type=float, default=3.0,
        help="Classifier-free guidance scale used only for monitoring samples."
    )
    parser.add_argument(
        "--ckpt_interval", type=int, default=1,
        help="Save checkpoint every N epochs."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_root=args.data_root,
        mode=args.mode,
        pose_only=args.pose_only,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        diffusion_steps=args.diffusion_steps,
        device=args.device,
        save_dir=args.save_dir,
        model_dim=args.model_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        normalize=not args.no_normalize,  # 默认标准化
        p_uncond=args.p_uncond,
        lambda_vel=args.lambda_vel,
        lambda_var=args.lambda_var,
        lambda_xyz=args.lambda_xyz,
        lambda_vel_xyz=args.lambda_vel_xyz,
        use_amp=not args.no_amp,
        grad_clip=args.grad_clip,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        balanced=args.balanced,
        gen_during_training=args.gen_during_training,
        num_eval_samples=args.num_eval_samples,
        guidance_scale_eval=args.guidance_scale_eval,
        ckpt_interval=args.ckpt_interval,
    )

