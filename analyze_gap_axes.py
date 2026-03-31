"""
analyze_gap_axes.py

RGB-Thermal descriptor gap의 핵심 축 분석.

1. LDA        : RGB vs Thermal을 가장 잘 분리하는 방향 (분산비 최대화)
2. CCA        : 매칭된 페어에서 두 공간의 상관관계가 높은 방향들
3. Procrustes : 매칭된 페어에서 Thermal→RGB 최적 직교 변환 + 개선 상한선

전처리: PCA 256차원 (D=8448 직접 연산 불가)
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
import cv2
from scipy.io import loadmat
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cross_decomposition import CCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ImAge'))
import network

IMAGENET_MEAN_STD = {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}
PCA_DIM = 256


# ──────────────────────────────────────────────────────────────
#  모델 / descriptor 추출
# ──────────────────────────────────────────────────────────────

class _ModelArgs:
    def __init__(self, backbone_size, freeze_te, num_tokens):
        self.backbone      = 'dinov2'
        self.backbone_size = backbone_size
        self.aggregator    = None
        self.freeze_te     = freeze_te
        self.num_learnable_aggregation_tokens = num_tokens
        self.resume        = True  # skip foundation weight loading


def load_model(args, device):
    model = network.VPRmodel(_ModelArgs(args.backbone_size, args.freeze_te, args.num_tokens))
    ckpt  = torch.load(args.resume, map_location='cpu', weights_only=False)
    sd    = {k.replace('module.', ''): v for k, v in ckpt['model_state_dict'].items()}
    model.load_state_dict(sd, strict=False)
    return model.eval().to(device)


@torch.no_grad()
def extract_descriptors(model, dataset, batch_size, num_workers, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats = []
    for imgs, _ in tqdm(loader, desc='  extract', ncols=80, leave=False):
        feats.append(model(imgs.to(device)).cpu().float())
    return torch.cat(feats).numpy()


def build_pairs(f_rgb, f_thr, soft_positives_per_query):
    rgb_idx, thr_idx = [], []
    for q_i, pos_idxs in enumerate(soft_positives_per_query):
        if len(pos_idxs) == 0:
            continue
        sims = f_rgb[pos_idxs] @ f_thr[q_i]
        rgb_idx.append(pos_idxs[np.argmax(sims)])
        thr_idx.append(q_i)
    return np.array(rgb_idx), np.array(thr_idx)


# ──────────────────────────────────────────────────────────────
#  1. LDA
# ──────────────────────────────────────────────────────────────

def run_lda(f_rgb_pca, f_thr_pca):
    """
    모든 RGB/Thermal descriptor에 LDA 적용.
    - 찾는 것: 두 클래스를 가장 잘 분리하는 단일 방향
    - 출력: 각 descriptor를 그 방향에 투영한 분포
    """
    X = np.concatenate([f_rgb_pca, f_thr_pca], axis=0)
    y = np.array([0] * len(f_rgb_pca) + [1] * len(f_thr_pca))

    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(X, y)

    proj_rgb = lda.transform(f_rgb_pca).ravel()
    proj_thr = lda.transform(f_thr_pca).ravel()

    # 분리 지표: Fisher's criterion = (mean 차)^2 / (pooled std)^2
    sep = (proj_rgb.mean() - proj_thr.mean()) ** 2 / (
        (proj_rgb.std() ** 2 + proj_thr.std() ** 2) / 2 + 1e-8
    )

    print(f"\n[LDA]")
    print(f"  RGB  projection:  mean={proj_rgb.mean():.4f}  std={proj_rgb.std():.4f}")
    print(f"  Thr  projection:  mean={proj_thr.mean():.4f}  std={proj_thr.std():.4f}")
    print(f"  Separation (Fisher criterion): {sep:.4f}")

    return {'proj_rgb': proj_rgb, 'proj_thr': proj_thr, 'sep': sep, 'lda': lda}


# ──────────────────────────────────────────────────────────────
#  2. CCA
# ──────────────────────────────────────────────────────────────

def run_cca(f_rgb_paired_pca, f_thr_paired_pca, n_components=50):
    """
    매칭된 페어에 CCA 적용.
    - 찾는 것: 두 공간에서 서로 상관관계가 높은 방향 쌍 (u_i, v_i)
    - canonical correlation r_i = 높을수록 그 축에서 두 modality가 일치
    - r_i 분포로 "몇 개 축이 공유되는가" 파악
    """
    n_comp = min(n_components, PCA_DIM, len(f_rgb_paired_pca) - 1)
    cca = CCA(n_components=n_comp, max_iter=1000)
    cca.fit(f_rgb_paired_pca, f_thr_paired_pca)

    X_c, Y_c = cca.transform(f_rgb_paired_pca, f_thr_paired_pca)

    # 각 canonical component별 상관계수
    correlations = np.array([
        np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
        for i in range(n_comp)
    ])

    print(f"\n[CCA]  n_components={n_comp}")
    print(f"  Top-5  canonical correlations: {correlations[:5].round(4).tolist()}")
    print(f"  Top-10 mean correlation: {correlations[:10].mean():.4f}")
    print(f"  Top-20 mean correlation: {correlations[:20].mean():.4f}")
    print(f"  > 0.9 : {(correlations > 0.9).sum()} components")
    print(f"  > 0.7 : {(correlations > 0.7).sum()} components")
    print(f"  > 0.5 : {(correlations > 0.5).sum()} components")

    return {'correlations': correlations, 'X_c': X_c, 'Y_c': Y_c}


# ──────────────────────────────────────────────────────────────
#  3. Procrustes
# ──────────────────────────────────────────────────────────────

def run_procrustes(f_rgb_paired_pca, f_thr_paired_pca):
    """
    매칭된 페어에 Procrustes 분석.
    - 찾는 것: argmin_W ||F_rgb - F_thr W||_F  (W: 직교행렬)
    - SVD of F_thr.T @ F_rgb = U Σ V^T  →  W* = U V^T
    - Σ singular values: 각 방향별 정렬 가능성 (높을수록 잘 정렬됨)
    - 최적 W* 적용 후 matched pair cosine 개선 = 선형 정렬의 상한선
    """
    # L2 정규화 (PCA 공간에서 비교 가능하도록)
    R = f_rgb_paired_pca / (np.linalg.norm(f_rgb_paired_pca, axis=1, keepdims=True) + 1e-8)
    T = f_thr_paired_pca / (np.linalg.norm(f_thr_paired_pca, axis=1, keepdims=True) + 1e-8)

    # Before alignment
    cos_before = (R * T).sum(axis=1)

    # Cross-covariance: [PCA_DIM, PCA_DIM]
    M = T.T @ R                        # F_thr^T F_rgb
    U, sigma, Vt = np.linalg.svd(M, full_matrices=False)
    W_star = U @ Vt                    # 최적 직교 변환

    # After full alignment
    T_aligned = T @ W_star
    cos_after_full = (R * T_aligned).sum(axis=1)

    # Partial alignment: top-k singular directions만 사용
    partial_cosines = {}
    for k in [1, 5, 10, 20, 50, 100, PCA_DIM]:
        if k > PCA_DIM:
            k = PCA_DIM
        W_k = U[:, :k] @ Vt[:k, :]    # rank-k approximation of W*
        T_k = T @ W_k
        # partial alignment + 나머지는 원본 유지
        # (직교 변환의 rank-k 근사 — 근사적이므로 정규화)
        T_k_norm = T_k / (np.linalg.norm(T_k, axis=1, keepdims=True) + 1e-8)
        partial_cosines[k] = (R * T_k_norm).sum(axis=1).mean()

    print(f"\n[Procrustes]")
    print(f"  Before alignment:  cosine mean={cos_before.mean():.4f}  std={cos_before.std():.4f}")
    print(f"  After full W*:     cosine mean={cos_after_full.mean():.4f}  std={cos_after_full.std():.4f}")
    print(f"  Improvement (full): +{cos_after_full.mean() - cos_before.mean():.4f}")
    print(f"\n  Singular values (top-20): {sigma[:20].round(3).tolist()}")
    print(f"  Singular value sum (top-10 / total): "
          f"{sigma[:10].sum():.1f} / {sigma.sum():.1f} = {sigma[:10].sum()/sigma.sum()*100:.1f}%")
    print(f"\n  Partial alignment cosine mean:")
    for k, v in partial_cosines.items():
        print(f"    top-{k:>3d} directions: {v:.4f}  (+{v - cos_before.mean():.4f})")

    return {
        'cos_before': cos_before,
        'cos_after_full': cos_after_full,
        'sigma': sigma,
        'W_star': W_star,
        'partial_cosines': partial_cosines,
    }


# ──────────────────────────────────────────────────────────────
#  시각화 (3행)
# ──────────────────────────────────────────────────────────────

def plot_all(lda_res, cca_res, proc_res, out_path, title):
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(title, fontsize=13)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Row 0: LDA ──────────────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    bins = np.linspace(
        min(lda_res['proj_rgb'].min(), lda_res['proj_thr'].min()),
        max(lda_res['proj_rgb'].max(), lda_res['proj_thr'].max()),
        80
    )
    ax.hist(lda_res['proj_rgb'], bins=bins, alpha=0.6, color='royalblue',
            label=f"RGB  μ={lda_res['proj_rgb'].mean():.3f}")
    ax.hist(lda_res['proj_thr'], bins=bins, alpha=0.6, color='tomato',
            label=f"Thr  μ={lda_res['proj_thr'].mean():.3f}")
    ax.axvline(lda_res['proj_rgb'].mean(), color='royalblue', linestyle='--', lw=1.5)
    ax.axvline(lda_res['proj_thr'].mean(), color='tomato',    linestyle='--', lw=1.5)
    ax.set_title(f'LDA — discriminant axis projection\n'
                 f'Fisher separation = {lda_res["sep"]:.4f}')
    ax.set_xlabel('projection onto LDA axis'); ax.set_ylabel('count')
    ax.legend(fontsize=9)

    ax2 = fig.add_subplot(gs[0, 2])
    overlap_bins = np.linspace(
        min(lda_res['proj_rgb'].min(), lda_res['proj_thr'].min()),
        max(lda_res['proj_rgb'].max(), lda_res['proj_thr'].max()),
        50
    )
    hr, _ = np.histogram(lda_res['proj_rgb'], bins=overlap_bins, density=True)
    ht, _ = np.histogram(lda_res['proj_thr'], bins=overlap_bins, density=True)
    overlap = np.minimum(hr, ht).sum() / hr.sum()
    ax2.bar(overlap_bins[:-1], np.minimum(hr, ht), width=np.diff(overlap_bins),
            color='purple', alpha=0.7, label=f'overlap={overlap:.3f}')
    ax2.set_title(f'LDA overlap region\n(overlap={overlap:.3f}, lower=better)')
    ax2.set_xlabel('LDA projection'); ax2.legend(fontsize=8)

    # ── Row 1: CCA ──────────────────────────────────────────
    corr = cca_res['correlations']
    n_c  = len(corr)

    ax = fig.add_subplot(gs[1, :2])
    ax.bar(range(1, n_c + 1), corr, color='seagreen', alpha=0.8)
    ax.axhline(0.9, color='red',    linestyle='--', lw=1, label='r=0.9')
    ax.axhline(0.7, color='orange', linestyle='--', lw=1, label='r=0.7')
    ax.axhline(0.5, color='gray',   linestyle='--', lw=1, label='r=0.5')
    ax.set_title(f'CCA — canonical correlations\n'
                 f'r>0.9: {(corr>0.9).sum()}  r>0.7: {(corr>0.7).sum()}  r>0.5: {(corr>0.5).sum()}')
    ax.set_xlabel('canonical component index')
    ax.set_ylabel('canonical correlation r')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(range(1, n_c + 1), np.cumsum(corr) / n_c, 'seagreen', lw=2)
    ax.set_title('CCA — cumulative mean correlation')
    ax.set_xlabel('top-k components'); ax.set_ylabel('cumulative mean r')
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)

    # ── Row 2: Procrustes ───────────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    sigma = proc_res['sigma']
    ax.plot(range(1, len(sigma) + 1), sigma, 'mediumpurple', lw=1.5)
    ax.fill_between(range(1, len(sigma) + 1), sigma, alpha=0.3, color='mediumpurple')
    ax.set_title('Procrustes — singular values\n(높을수록 그 방향이 잘 정렬됨)')
    ax.set_xlabel('singular value index'); ax.set_ylabel('σ')
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 1])
    bins = np.linspace(0, 1, 60)
    ax.hist(proc_res['cos_before'],     bins=bins, alpha=0.6, color='tomato',
            label=f'Before  μ={proc_res["cos_before"].mean():.3f}')
    ax.hist(proc_res['cos_after_full'], bins=bins, alpha=0.6, color='seagreen',
            label=f'After W* μ={proc_res["cos_after_full"].mean():.3f}')
    ax.set_title('Procrustes — matched pair cosine\nbefore vs after optimal alignment')
    ax.set_xlabel('cosine similarity'); ax.set_ylabel('count')
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[2, 2])
    ks = sorted(proc_res['partial_cosines'].keys())
    vs = [proc_res['partial_cosines'][k] for k in ks]
    base = proc_res['cos_before'].mean()
    ax.semilogx(ks, vs, 'o-', color='mediumpurple', lw=2)
    ax.axhline(base, color='tomato', linestyle='--', lw=1.5,
               label=f'before={base:.3f}')
    ax.axhline(proc_res['cos_after_full'].mean(), color='seagreen',
               linestyle='--', lw=1.5,
               label=f'full={proc_res["cos_after_full"].mean():.3f}')
    ax.set_title('Procrustes — partial alignment\n(top-k 방향만 사용)')
    ax.set_xlabel('k (# directions used, log scale)')
    ax.set_ylabel('matched pair cosine')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  → Plot saved: {out_path}")
    plt.close()


# ──────────────────────────────────────────────────────────────
#  MS2 dataset  (DB=RGB, Query=Thermal, independent dataloaders)
# ──────────────────────────────────────────────────────────────

base_tf = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN_STD['mean'], std=IMAGENET_MEAN_STD['std']),
])

TIME_CONDS = {
    'allday':    ['morning', 'clearsky', 'rainy', 'nighttime'],
    'daytime':   ['morning', 'clearsky', 'rainy'],
    'nighttime': ['nighttime'],
    'latetime':  ['nighttime'],
}


def _load_ms2_mat(datasets_folder, seq, split):
    mat_path = os.path.join(datasets_folder, 'save_mat', split, seq, 'ms2_test.mat')
    return loadmat(mat_path)['dbStruct']


class RGBDataset(Dataset):
    def __init__(self, paths, resize):
        self.paths  = [str(p).strip("[]'") for p in paths]
        self.resize = resize

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.paths[idx], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = T.functional.resize(base_tf(Image.fromarray(img)), [self.resize, self.resize])
        return img, idx


class ThermalDataset(Dataset):
    def __init__(self, paths, resize):
        self.paths  = [str(p).strip("[]'") for p in paths]
        self.resize = resize

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        raw = cv2.imread(self.paths[idx], cv2.IMREAD_ANYDEPTH)
        raw = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        img = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB))
        img = T.functional.resize(base_tf(img), [self.resize, self.resize])
        return img, idx


def load_ms2_seq(datasets_folder, seq, split, img_time, positives_dist, resize):
    mat = _load_ms2_mat(datasets_folder, seq, split)

    db_utms  = mat['db_pose'][0, 0]
    db_paths = mat['db_rgb'][0, 0]

    q_utms_list, q_paths_list = [], []
    for cond in TIME_CONDS[img_time]:
        q_utms_list.append(mat[f'q_pose_{cond}'][0, 0])
        q_paths_list.append(mat[f'q_t_{cond}'][0, 0])

    q_utms  = np.concatenate(q_utms_list,  axis=0)
    q_paths = np.concatenate(q_paths_list, axis=0)

    knn = NearestNeighbors(n_jobs=-1)
    knn.fit(db_utms)
    soft_positives = knn.radius_neighbors(q_utms, radius=positives_dist,
                                          return_distance=False)

    return (RGBDataset(db_paths, resize),
            ThermalDataset(q_paths, resize),
            soft_positives)


# ──────────────────────────────────────────────────────────────
#  Args
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--resume',          required=True,
                   help='Path to ImAge checkpoint (.pth)')
    p.add_argument('--backbone_size',   default='b', choices=['s', 'b', 'l'])
    p.add_argument('--freeze_te',       type=int, default=8)
    p.add_argument('--num_tokens',      type=int, default=8)
    p.add_argument('--datasets_folder', type=str,
                   default='/home/jwkim/workspace/benchmark_THR2RGB/Datasets')
    p.add_argument('--sequences',       nargs='+',
                   default=['Campus', 'Residential', 'Urban'],
                   choices=['Campus', 'Residential', 'Urban'])
    p.add_argument('--split',           type=str, default='test')
    p.add_argument('--img_time',        type=str, default='allday',
                   choices=['allday', 'daytime', 'nighttime', 'latetime'])
    p.add_argument('--resize',          type=int, default=224)
    p.add_argument('--batch_size',      type=int, default=64)
    p.add_argument('--num_workers',     type=int, default=8)
    p.add_argument('--positives_dist',  type=float, default=10.0)
    p.add_argument('--cca_components',  type=int, default=50)
    p.add_argument('--out_dir',         type=str, default='gap_analysis/axes')
    return p.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = load_model(args, device)

    for seq in args.sequences:
        print(f"\n{'='*60}\nSequence: {seq}\n{'='*60}")

        db_ds, q_ds, soft_positives = load_ms2_seq(
            args.datasets_folder, seq, args.split,
            args.img_time, args.positives_dist, args.resize,
        )
        n_db = len(db_ds)
        n_q  = len(q_ds)
        print(f"  DB(RGB)={n_db}, Query(Thermal)={n_q}")

        # descriptor 추출
        print("  Extracting DB (RGB) features...")
        f_rgb = extract_descriptors(model, db_ds, args.batch_size, args.num_workers, device)
        print("  Extracting Query (Thermal) features...")
        f_thr = extract_descriptors(model, q_ds,  args.batch_size, args.num_workers, device)

        # matched pairs
        print("  Building pairs...")
        rgb_idx, thr_idx = build_pairs(f_rgb, f_thr, soft_positives)
        print(f"  Pairs: {len(rgb_idx)}")

        # PCA 전처리 (combined)
        print(f"  PCA preprocessing → {PCA_DIM} dims...")
        pca = PCA(n_components=PCA_DIM, random_state=42)
        pca.fit(np.concatenate([f_rgb, f_thr], axis=0))
        print(f"  PCA explained var (top-{PCA_DIM}): "
              f"{pca.explained_variance_ratio_.sum()*100:.1f}%")

        f_rgb_pca = pca.transform(f_rgb)
        f_thr_pca = pca.transform(f_thr)
        f_rgb_paired_pca = f_rgb_pca[rgb_idx]
        f_thr_paired_pca = f_thr_pca[thr_idx]

        # 분석
        lda_res  = run_lda(f_rgb_pca, f_thr_pca)
        cca_res  = run_cca(f_rgb_paired_pca, f_thr_paired_pca, args.cca_components)
        proc_res = run_procrustes(f_rgb_paired_pca, f_thr_paired_pca)

        # 저장
        ckpt_tag = os.path.splitext(os.path.basename(args.resume))[0]
        tag = f'{seq}_{ckpt_tag}'
        plot_all(lda_res, cca_res, proc_res,
                 out_path=os.path.join(args.out_dir, f'{tag}.png'),
                 title=f'Gap Axes Analysis  |  {seq}  |  {ckpt_tag}  '
                       f'(PCA-{PCA_DIM} preprocessed)')
