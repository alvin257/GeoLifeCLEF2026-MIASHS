# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 - v12 PIPELINE COMPLET
Stage 1 : Train PA only
Stage 2 : Pseudo-label PO + fine-tune
Stage 3 : Re-fine-tune PA + post-processing voisinage

Usage:
    CUDA_VISIBLE_DEVICES=1 python model_final.py --all --epochs 30 --epochs-ft 10 --epochs-refit 5
    CUDA_VISIBLE_DEVICES=1 python model_final.py --predict
"""

import argparse, os, time, tempfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
from scipy.spatial import cKDTree
import tifffile
from tqdm import tqdm
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# Fix /tmp plein
os.environ['TMPDIR'] = '/home/grp2/berline/tmp'
os.makedirs('/home/grp2/berline/tmp', exist_ok=True)
tempfile.tempdir = '/home/grp2/berline/tmp'

# ============================================================================
# CONFIG
# ============================================================================
DATA    = '/home/barrage/grp2/data'
ENV     = f'{DATA}/EnvironmentalValues'
TS_DIR  = f'{DATA}/SateliteTimeSeries-Landsat/values'
IMG_DIR = f'{DATA}/SatelitePatches'
OUTPUT  = '/home/grp2/berline'

LABELS_CSV = f'{DATA}/GLC25_PA_metadata_train.csv'
TEST_META  = f'{DATA}/GLC25_PA_metadata_test.csv'
PO_CSV     = f'{DATA}/GLC25_P0_metadata_train.csv'

CHECKPOINTS_DIR = f'{OUTPUT}/checkpoints_v12'

PO_WEIGHT       = 0.3
PW_MAX          = 3.0
PSEUDO_THRESHOLD = 0.7   # seuil haut pour pseudo-labels fiables
MAX_PO_SAMPLES  = 200000 # cap total PO pour le fine-tune
KD_RADIUS_POST  = 0.2    # ~20km pour post-processing
K_NEIGHBORS     = 5
MIN_NEIGHBOR_COUNT = 3   # espece doit apparaitre dans >=3 voisins

# ============================================================================
# CHARGEMENT
# ============================================================================
def load_env(split):
    bio   = pd.read_csv(f'{ENV}/ClimateAverage_1981-2010/GLC25-PA-{split}-bioclimatic.csv')
    elev  = pd.read_csv(f'{ENV}/Elevation/GLC25-PA-{split}-elevation.csv')
    human = pd.read_csv(f'{ENV}/HumanFootprint/GLC25-PA-{split}-human_footprint.csv')
    land  = pd.read_csv(f'{ENV}/LandCover/GLC25-PA-{split}-landcover.csv')
    soil  = pd.read_csv(f'{ENV}/SoilGrids/GLC25-PA-{split}-soilgrids.csv')
    merged = bio
    for df in [elev, human, land, soil]:
        merged = merged.merge(df, on='surveyId', how='left')
    return merged.drop(columns=["Unnamed: 0"], errors="ignore")


def load_landsat_dict(split):
    bandes = ['red', 'green', 'blue', 'nir', 'swir1', 'swir2']
    arrays, sids = [], None
    for bande in bandes:
        path = f'{TS_DIR}/PA-{split}/GLC25-PA-{split}-landsat_time_series-{bande}.csv'
        df   = pd.read_csv(path)
        if sids is None:
            sids = df.iloc[:, 0].values.astype(int)
        vals = df.iloc[:, 1:].values.astype(np.float32)
        col_med = np.nanmedian(vals, axis=0)
        for j in range(vals.shape[1]):
            vals[np.isnan(vals[:, j]), j] = col_med[j]
        arrays.append(vals)
    ts = np.stack(arrays, axis=1)
    print(f"  Landsat {split} : {ts.shape}")
    return {int(sids[i]): ts[i] for i in range(len(sids))}


def get_sentinel_path(survey_id, split):
    sid = str(int(survey_id))
    if len(sid) >= 4:   f1, f2 = sid[-2:], sid[-4:-2]
    elif len(sid) >= 2: f1, f2 = sid[-2:], sid[:-2] if len(sid) > 2 else sid
    else:               f1, f2 = sid, sid
    return f'{IMG_DIR}/PA-{split}/{f1}/{f2}/{sid}.tiff'


def load_sentinel(survey_id, split):
    path = get_sentinel_path(survey_id, split)
    if not os.path.exists(path):
        return np.zeros((4, 64, 64), dtype=np.float32)
    try:
        img = tifffile.imread(path).astype(np.float32)
        if img.ndim == 2:   img = img[np.newaxis]
        elif img.ndim == 3 and img.shape[2] <= 6: img = img.transpose(2, 0, 1)
        img = np.nan_to_num(img, nan=0.0) / 10000.0
        if img.shape != (4, 64, 64): img = np.zeros((4, 64, 64), dtype=np.float32)
        return img
    except Exception:
        return np.zeros((4, 64, 64), dtype=np.float32)


def load_labels(labels_csv):
    df = pd.read_csv(labels_csv)
    df['speciesId'] = df['speciesId'].astype(int)
    df['surveyId']  = df['surveyId'].astype(int)
    labels_dict  = df.groupby('surveyId')['speciesId'].apply(set).to_dict()
    species_list = sorted(df['speciesId'].unique().tolist())
    return labels_dict, species_list


def impute_soil(env_train, env_test, test_meta_df):
    env_train = env_train.copy()
    for sfx, div in [('', 2), ('4', 4)]:
        env_train[f'lat_block{sfx}'] = (env_train['lat'] // div).astype(str)
        env_train[f'lon_block{sfx}'] = (env_train['lon'] // div).astype(str)
        env_train[f'geo_block{sfx}'] = (env_train[f'lat_block{sfx}'] + '_' +
                                         env_train[f'lon_block{sfx}'])
    soil_cols          = [c for c in env_train.columns if 'Soilgrid' in c]
    train_geo_medians  = env_train.groupby('geo_block')[soil_cols].median()
    train_geo_medians4 = env_train.groupby('geo_block4')[soil_cols].median()
    for col in soil_cols:
        g1 = env_train.groupby('geo_block')[col].transform('median')
        g4 = env_train.groupby('geo_block4')[col].transform('median')
        gm = env_train[col].median()
        env_train[col] = env_train[col].fillna(g1).fillna(g4).fillna(gm)
    env_train['Elevation'] = env_train['Elevation'].fillna(env_train['Elevation'].median())
    env_test_geo = env_test.merge(
        test_meta_df[['surveyId','lat','lon']].drop_duplicates('surveyId'),
        on='surveyId', how='left')
    for sfx, div in [('', 2), ('4', 4)]:
        env_test_geo[f'lat_block{sfx}'] = (env_test_geo['lat'] // div).astype(str)
        env_test_geo[f'lon_block{sfx}'] = (env_test_geo['lon'] // div).astype(str)
        env_test_geo[f'geo_block{sfx}'] = (env_test_geo[f'lat_block{sfx}'] + '_' +
                                            env_test_geo[f'lon_block{sfx}'])
    for col in soil_cols:
        t1 = env_test_geo['geo_block'].map(train_geo_medians[col])
        t4 = env_test_geo['geo_block4'].map(train_geo_medians4[col])
        env_test_geo[col] = env_test_geo[col].fillna(t1).fillna(t4).fillna(env_train[col].median())
    env_test_geo['Elevation'] = env_test_geo['Elevation'].fillna(env_train['Elevation'].median())
    drop_cols = ['lat','lon','lat_block','lon_block','geo_block',
                 'lat_block4','lon_block4','geo_block4']
    return env_train, env_test_geo.drop(columns=drop_cols, errors='ignore')


def make_spatial_split(labels_dict, train_meta_df, val_ratio=0.20, min_val_blocks=10):
    meta = (train_meta_df[['surveyId','lon','lat']]
            .drop_duplicates('surveyId').set_index('surveyId'))
    meta['lat_block'] = (meta['lat'] // 2).astype(int).astype(str)
    meta['lon_block'] = (meta['lon'] // 2).astype(int).astype(str)
    meta['geo_block'] = meta['lat_block'] + '_' + meta['lon_block']
    all_ids    = [s for s in labels_dict if s in meta.index]
    geo_groups = {s: meta.loc[s, 'geo_block'] for s in all_ids}
    all_blocks = sorted(set(geo_groups.values()))
    n_val      = max(min_val_blocks, int(val_ratio * len(all_blocks)))
    by_lon     = sorted(all_blocks, key=lambda b: float(b.split('_')[1]))
    mid        = len(by_lon) // 2
    val_set    = set(by_lon[mid - n_val//2: mid + n_val//2])
    train_ids  = [s for s in all_ids if geo_groups[s] not in val_set]
    val_ids    = [s for s in all_ids if geo_groups[s] in val_set]
    print(f"  Blocs total      : {len(all_blocks)}")
    print(f"  Blocs validation : {len(val_set)}")
    print(f"  Train surveys    : {len(train_ids)}")
    print(f"  Val surveys      : {len(val_ids)}")
    overlap = set(geo_groups[s] for s in train_ids) & set(geo_groups[s] for s in val_ids)
    print(f"  Overlap blocs    : {len(overlap)} (doit etre 0)")
    return train_ids, val_ids


# ============================================================================
# DATASETS
# ============================================================================
class PADataset(Dataset):
    """Dataset PA standard."""
    def __init__(self, survey_ids, tabular_df, landsat_dict,
                 labels_dict, species_list, split='train',
                 tab_mean=None, tab_std=None):
        self.landsat_dict   = landsat_dict
        self.labels_dict    = labels_dict or {}
        self.species_list   = species_list
        self.split          = split
        self.n_species      = len(species_list)
        self.species_to_idx = {sp: i for i, sp in enumerate(species_list)}
        self.survey_ids     = list(survey_ids)

        valid_ids  = [s for s in survey_ids if s in tabular_df.index]
        tab_values = tabular_df.loc[valid_ids].values.astype(np.float32)
        if tab_mean is None:
            self.tab_mean = tab_values.mean(axis=0)
            self.tab_std  = tab_values.std(axis=0) + 1e-8
        else:
            self.tab_mean, self.tab_std = tab_mean, tab_std

        all_tab = tabular_df.reindex(survey_ids).fillna(0).values.astype(np.float32)
        self.tab_precomputed = (all_tab - self.tab_mean) / self.tab_std

    def __len__(self): return len(self.survey_ids)

    def __getitem__(self, idx):
        sid = self.survey_ids[idx]
        tab = torch.tensor(self.tab_precomputed[idx], dtype=torch.float32)
        ls  = torch.tensor(self.landsat_dict[sid], dtype=torch.float32) \
              if sid in self.landsat_dict else torch.zeros(6, 84)
        img = torch.tensor(load_sentinel(sid, self.split), dtype=torch.float32)
        sp  = self.labels_dict.get(sid, set())
        y   = torch.zeros(self.n_species)
        for s in sp:
            if s in self.species_to_idx:
                y[self.species_to_idx[s]] = 1.0
        return {'tab': tab, 'landsat': ls, 'img': img, 'y': y,
                'weight': torch.tensor(1.0), 'survey_id': str(sid)}


class POPseudoDataset(Dataset):
    """
    Dataset PO avec pseudo-labels generes par model_stage1.
    Chaque observation PO recoit des labels multi-especes
    predits par le modele avec seuil haut (PSEUDO_THRESHOLD).
    """
    def __init__(self, po_items, tab_mean, tab_std, n_species):
        self.po_items  = po_items
        self.tab_mean  = tab_mean
        self.tab_std   = tab_std
        self.n_species = n_species

    def __len__(self): return len(self.po_items)

    def __getitem__(self, idx):
        po  = self.po_items[idx]
        tab = torch.tensor(
            ((po['tab'] - self.tab_mean) / self.tab_std).astype(np.float32))
        return {
            'tab'      : tab,
            'landsat'  : torch.zeros(6, 84),
            'img'      : torch.zeros(4, 64, 64),
            'y'        : torch.tensor(po['pseudo_labels'], dtype=torch.float32),
            'weight'   : torch.tensor(PO_WEIGHT),
            'survey_id': f"PO_{idx}",
        }


class MixedDataset(Dataset):
    """Concatenation PA + PO pseudo-labelled."""
    def __init__(self, pa_ds, po_ds):
        self.pa_ds = pa_ds
        self.po_ds = po_ds
        self.n_pa  = len(pa_ds)
        print(f"  Dataset mixte : {self.n_pa} PA + {len(po_ds)} PO = {self.n_pa+len(po_ds)}")

    def __len__(self): return self.n_pa + len(self.po_ds)

    def __getitem__(self, idx):
        if idx < self.n_pa:
            return self.pa_ds[idx]
        return self.po_ds[idx - self.n_pa]


# ============================================================================
# MODELE
# ============================================================================
class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, dilation=1):
        super().__init__()
        pad        = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=pad, dilation=dilation)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.skip  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.drop  = nn.Dropout(0.2)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)[..., :x.shape[-1]]))
        out = self.drop(out)
        out = F.relu(self.bn2(self.conv2(out)[..., :x.shape[-1]]))
        return F.relu(out + self.skip(x))


class TabEncoder(nn.Module):
    def __init__(self, in_dim, embed=128, feat_drop=0.15):
        super().__init__()
        self.feat_drop = feat_drop
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, embed),  nn.ReLU(),
        )
    def forward(self, x):
        if self.training and self.feat_drop > 0:
            mask = torch.bernoulli(torch.ones_like(x) * (1 - self.feat_drop))
            x = x * mask
        return self.net(x)


class LandsatEncoder(nn.Module):
    def __init__(self, embed=128):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(6,  32,  3, 1),
            TCNBlock(32, 64,  3, 2),
            TCNBlock(64, 128, 3, 4),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc   = nn.Linear(128, embed)
    def forward(self, x):
        return F.relu(self.fc(self.pool(self.tcn(x)).squeeze(-1)))


class SentinelEncoder(nn.Module):
    def __init__(self, embed=128):
        super().__init__()
        self.adapter  = nn.Sequential(
            nn.Conv2d(4, 3, 1, bias=False), nn.BatchNorm2d(3), nn.ReLU())
        backbone      = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.backbone = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.proj     = nn.Sequential(nn.Linear(1280, embed), nn.ReLU())
    def freeze(self):
        for p in self.backbone.parameters(): p.requires_grad = False
    def unfreeze(self):
        for p in self.backbone.parameters(): p.requires_grad = True
    def forward(self, x):
        x = self.adapter(x)
        x = self.pool(self.backbone(x)).view(x.size(0), -1)
        return self.proj(x)


class ModelV12(nn.Module):
    def __init__(self, tab_dim, n_classes, embed=128):
        super().__init__()
        self.tab_enc  = TabEncoder(tab_dim, embed, feat_drop=0.15)
        self.land_enc = LandsatEncoder(embed)
        self.sent_enc = SentinelEncoder(embed)
        self.head = nn.Sequential(
            nn.Linear(3 * embed, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),       nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )
    def forward(self, tab, landsat, img):
        return self.head(torch.cat([
            self.tab_enc(tab),
            self.land_enc(landsat),
            self.sent_enc(img),
        ], dim=1))


# ============================================================================
# METRICS
# ============================================================================
def compute_f1(logits, targets, t=0.5):
    p = torch.sigmoid(logits).cpu().numpy()
    y = targets.cpu().numpy().astype(int)
    return f1_score(y, (p >= t).astype(int), average='samples', zero_division=0)

def find_best_threshold(logits, targets, verbose=True):
    best_t, best_f1 = 0.15, 0.0
    for t in np.arange(0.05, 0.65, 0.05):
        f1 = compute_f1(logits, targets, t)
        if verbose: print(f"  threshold={t:.2f} -> F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def make_optimizer(model, lr, freeze_backbone=True):
    if freeze_backbone:
        model.sent_enc.freeze()
    else:
        model.sent_enc.unfreeze()
    backbone_params = list(model.sent_enc.backbone.parameters())
    other_params    = [p for p in model.parameters()
                       if not any(p is bp for bp in backbone_params)]
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': lr * 0.1},
        {'params': other_params,    'lr': lr},
    ], weight_decay=1e-4)


def compute_pos_weight(train_ids, labels_dict, species_to_idx, n_classes, device):
    counts = np.zeros(n_classes, dtype=np.float32)
    for sid in train_ids:
        for sp in labels_dict.get(sid, set()):
            if sp in species_to_idx:
                counts[species_to_idx[sp]] += 1
    pw = np.log1p(len(train_ids) / (counts + 1.0))
    pw = np.clip(pw, 1.0, PW_MAX)
    print(f"  pos_weight min={pw.min():.2f} max={pw.max():.2f} mean={pw.mean():.2f}")
    return torch.FloatTensor(pw).to(device)


# ============================================================================
# BOUCLE D'ENTRAINEMENT GENERIQUE
# ============================================================================
def run_epoch_train(model, loader, optimizer, criterion, device, desc):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc=desc, leave=False):
        tab = batch['tab'].to(device,     non_blocking=True)
        ls  = batch['landsat'].to(device, non_blocking=True)
        img = batch['img'].to(device,     non_blocking=True)
        y   = batch['y'].to(device,       non_blocking=True)
        w   = batch['weight'].to(device,  non_blocking=True)
        optimizer.zero_grad()
        logits = model(tab, ls, img)
        loss   = (criterion(logits, y).mean(dim=1) * w).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def run_epoch_val(model, loader, device):
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            tab = batch['tab'].to(device, non_blocking=True)
            ls  = batch['landsat'].to(device, non_blocking=True)
            img = batch['img'].to(device, non_blocking=True)
            all_logits.append(model(tab, ls, img).cpu())
            all_targets.append(batch['y'])
    return torch.cat(all_logits), torch.cat(all_targets)


# ============================================================================
# STAGE 1 — TRAIN PA ONLY
# ============================================================================
def stage1_train(args, data):
    print("\n" + "="*60)
    print("STAGE 1 — Train PA only")
    print("="*60)
    device = data['device']

    train_ds = PADataset(
        data['train_ids'], data['tab_train'], data['landsat_train'],
        data['labels_dict'], data['species_list'], split='train')

    val_ds = PADataset(
        data['val_ids'], data['tab_train'], data['landsat_train'],
        data['labels_dict'], data['species_list'], split='train',
        tab_mean=train_ds.tab_mean, tab_std=train_ds.tab_std)

    data['tab_mean'] = train_ds.tab_mean
    data['tab_std']  = train_ds.tab_std

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True,
                              persistent_workers=True)

    model = ModelV12(data['n_features'], data['n_classes']).to(device)
    print(f"Params total={sum(p.numel() for p in model.parameters()):,} "
          f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    pw        = compute_pos_weight(data['train_ids'], data['labels_dict'],
                                    train_ds.species_to_idx, data['n_classes'], device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')
    optimizer = make_optimizer(model, args.lr, freeze_backbone=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1, best_t = 0.0, 0.35
    ckpt_path = os.path.join(CHECKPOINTS_DIR, 'model_stage1.pt')
    FREEZE_EP = 10

    for epoch in range(1, args.epochs + 1):
        if epoch == FREEZE_EP + 1:
            optimizer = make_optimizer(model, args.lr * 0.1, freeze_backbone=False)
            print(f"==> Backbone degele epoch {epoch}")

        t0       = time.time()
        avg_loss = run_epoch_train(model, train_loader, optimizer, criterion,
                                   device, f"S1 Ep{epoch}/{args.epochs}")
        scheduler.step()

        logits, targets = run_epoch_val(model, val_loader, device)
        best_t, val_f1  = find_best_threshold(logits, targets)
        phase = 'freeze' if epoch <= FREEZE_EP else 'finetune'
        print(f"[S1] Epoch {epoch:03d}/{args.epochs} [{phase}] | "
              f"Loss={avg_loss:.4f} | F1={val_f1:.4f} | Seuil={best_t:.2f} | {time.time()-t0:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'model_state' : model.state_dict(),
                'val_f1'      : val_f1,
                'threshold'   : best_t,
                'species_list': data['species_list'],
                'tab_mean'    : train_ds.tab_mean,
                'tab_std'     : train_ds.tab_std,
                'feature_cols': data['feature_cols'],
                'n_classes'   : data['n_classes'],
            }, ckpt_path)
            print(f"  --> Meilleur S1 (F1={val_f1:.4f})")

    print(f"\nStage 1 termine. Meilleur F1 : {best_f1:.4f}")
    data['stage1_threshold'] = best_t
    data['val_loader']       = val_loader
    return model, best_f1, best_t


# ============================================================================
# STAGE 2 — PSEUDO-LABEL PO + FINE-TUNE
# ============================================================================
def generate_pseudo_labels(model, tab_train, landsat_train, train_meta_df,
                            tab_mean, tab_std, species_list, device, args):
    """
    Utilise model_stage1 pour predire des pseudo-labels multi-especes
    sur les observations PO. Seuil haut = 0.7 pour ne garder que
    les predictions tres fiables.
    """
    print(f"\nGeneration pseudo-labels PO (seuil={PSEUDO_THRESHOLD})...")
    t0 = time.time()

    po = pd.read_csv(PO_CSV)
    po['speciesId'] = po['speciesId'].astype(float).astype(int)

    # Limiter le nombre total de PO
    if len(po) > MAX_PO_SAMPLES:
        po = po.sample(MAX_PO_SAMPLES, random_state=42).reset_index(drop=True)
    print(f"  PO samples : {len(po):,}")

    # Interpoler les features tabulaires pour chaque point PO
    pa_coords = (pd.read_csv(LABELS_CSV)[['surveyId','lat','lon']]
                 .drop_duplicates('surveyId'))
    pa_coords = pa_coords[pa_coords['surveyId'].isin(tab_train.index)].copy()
    tree = cKDTree(pa_coords[['lat','lon']].values)

    po_coords          = po[['lat','lon']].values
    distances, indices = tree.query(po_coords, k=3, workers=-1)
    weights = 1.0 / (distances + 1e-6)
    weights = weights / weights.sum(axis=1, keepdims=True)

    pa_sids_arr = pa_coords['surveyId'].values
    tab_numpy   = tab_train.values.astype(np.float32)
    sid_to_row  = {int(sid): i for i, sid in enumerate(tab_train.index)}

    rows_k = np.array(
        [[sid_to_row.get(int(pa_sids_arr[j]), 0) for j in indices[i]]
         for i in range(len(po))], dtype=np.int32)
    tab_po = np.einsum('ni,nif->nf', weights, tab_numpy[rows_k])
    tab_po_norm = ((tab_po - tab_mean) / tab_std).astype(np.float32)

    # Predire par batch
    model.eval()
    n_species  = len(species_list)
    batch_size = 512
    all_probs  = []

    with torch.no_grad():
        for start in tqdm(range(0, len(po), batch_size),
                          desc="Prediction PO", leave=False):
            end   = min(start + batch_size, len(po))
            tab_b = torch.tensor(tab_po_norm[start:end]).to(device)
            ls_b  = torch.zeros(end - start, 6, 84).to(device)
            img_b = torch.zeros(end - start, 4, 64, 64).to(device)
            probs = torch.sigmoid(model(tab_b, ls_b, img_b)).cpu().numpy()
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)

    # Creer les pseudo-labels avec seuil haut
    po_items = []
    n_labeled = 0
    for i in range(len(po)):
        pseudo = (all_probs[i] >= PSEUDO_THRESHOLD).astype(np.float32)
        # Toujours inclure l'espece observee dans le PO
        sp_id = int(po.iloc[i]['speciesId'])
        sp_idx_map = {sp: idx for idx, sp in enumerate(species_list)}
        if sp_id in sp_idx_map:
            pseudo[sp_idx_map[sp_id]] = 1.0
        if pseudo.sum() > 0:
            po_items.append({
                'tab'          : tab_po[i],
                'pseudo_labels': pseudo,
            })
            n_labeled += 1

    print(f"  PO avec pseudo-labels : {n_labeled:,} | "
          f"Especes/sample moy : {sum(p['pseudo_labels'].sum() for p in po_items)/max(n_labeled,1):.1f} | "
          f"Temps : {time.time()-t0:.0f}s")
    return po_items


def stage2_finetune(args, data, model_s1):
    print("\n" + "="*60)
    print("STAGE 2 — Fine-tune PA + PO pseudo-labels")
    print("="*60)
    device = data['device']

    # Charger le meilleur checkpoint stage1
    ckpt = torch.load(os.path.join(CHECKPOINTS_DIR, 'model_stage1.pt'),
                      map_location=device, weights_only=False)
    model = ModelV12(data['n_features'], data['n_classes']).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"Stage1 charge (F1={ckpt['val_f1']:.4f})")

    # Generer pseudo-labels
    po_items = generate_pseudo_labels(
        model, data['tab_train'], data['landsat_train'],
        data['train_meta_df'], data['tab_mean'], data['tab_std'],
        data['species_list'], device, args)

    # Dataset PA
    pa_ds = PADataset(
        data['train_ids'], data['tab_train'], data['landsat_train'],
        data['labels_dict'], data['species_list'], split='train',
        tab_mean=data['tab_mean'], tab_std=data['tab_std'])

    val_ds = PADataset(
        data['val_ids'], data['tab_train'], data['landsat_train'],
        data['labels_dict'], data['species_list'], split='train',
        tab_mean=data['tab_mean'], tab_std=data['tab_std'])

    # Dataset PO pseudo-labelle
    po_ds = POPseudoDataset(
        po_items, data['tab_mean'], data['tab_std'], data['n_classes'])

    mixed_ds = MixedDataset(pa_ds, po_ds)

    mixed_loader = DataLoader(mixed_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds,    batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True,
                              persistent_workers=True)

    pw        = compute_pos_weight(data['train_ids'], data['labels_dict'],
                                    pa_ds.species_to_idx, data['n_classes'], device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')

    # LR reduit pour le fine-tune
    optimizer = make_optimizer(model, args.lr * 0.1, freeze_backbone=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs_ft)

    best_f1   = ckpt['val_f1']
    best_t    = ckpt['threshold']
    ckpt_path = os.path.join(CHECKPOINTS_DIR, 'model_stage2.pt')

    for epoch in range(1, args.epochs_ft + 1):
        t0       = time.time()
        avg_loss = run_epoch_train(model, mixed_loader, optimizer, criterion,
                                   device, f"S2 Ep{epoch}/{args.epochs_ft}")
        scheduler.step()

        logits, targets = run_epoch_val(model, val_loader, device)
        best_t_e, val_f1 = find_best_threshold(logits, targets)
        print(f"[S2] Epoch {epoch:03d}/{args.epochs_ft} | "
              f"Loss={avg_loss:.4f} | F1={val_f1:.4f} | "
              f"Seuil={best_t_e:.2f} | {time.time()-t0:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_t  = best_t_e
            torch.save({
                'model_state' : model.state_dict(),
                'val_f1'      : val_f1,
                'threshold'   : best_t,
                'species_list': data['species_list'],
                'tab_mean'    : data['tab_mean'],
                'tab_std'     : data['tab_std'],
                'feature_cols': data['feature_cols'],
                'n_classes'   : data['n_classes'],
            }, ckpt_path)
            print(f"  --> Meilleur S2 (F1={val_f1:.4f})")

    # Si pas d'amelioration, conserver stage1
    if not os.path.exists(ckpt_path):
        import shutil
        shutil.copy(os.path.join(CHECKPOINTS_DIR, 'model_stage1.pt'), ckpt_path)
        print("  Stage2 n'a pas ameliore stage1 — on garde stage1")

    print(f"\nStage 2 termine. Meilleur F1 : {best_f1:.4f}")
    return model, best_f1, best_t


# ============================================================================
# STAGE 3 — RE-FINE-TUNE PA ONLY
# ============================================================================
def stage3_refinetune(args, data):
    print("\n" + "="*60)
    print("STAGE 3 — Re-fine-tune PA only (anti-drift PO)")
    print("="*60)
    device = data['device']

    ckpt = torch.load(os.path.join(CHECKPOINTS_DIR, 'model_stage2.pt'),
                      map_location=device, weights_only=False)
    model = ModelV12(data['n_features'], data['n_classes']).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"Stage2 charge (F1={ckpt['val_f1']:.4f})")

    pa_ds = PADataset(
        data['train_ids'], data['tab_train'], data['landsat_train'],
        data['labels_dict'], data['species_list'], split='train',
        tab_mean=data['tab_mean'], tab_std=data['tab_std'])

    val_ds = PADataset(
        data['val_ids'], data['tab_train'], data['landsat_train'],
        data['labels_dict'], data['species_list'], split='train',
        tab_mean=data['tab_mean'], tab_std=data['tab_std'])

    train_loader = DataLoader(pa_ds,  batch_size=args.batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True,
                              persistent_workers=True)

    pw        = compute_pos_weight(data['train_ids'], data['labels_dict'],
                                    pa_ds.species_to_idx, data['n_classes'], device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')
    optimizer = make_optimizer(model, args.lr * 0.01, freeze_backbone=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs_refit)

    best_f1   = ckpt['val_f1']
    best_t    = ckpt['threshold']
    ckpt_path = os.path.join(CHECKPOINTS_DIR, 'model_stage3.pt')

    # Copier stage2 comme point de depart pour stage3
    import shutil
    shutil.copy(os.path.join(CHECKPOINTS_DIR, 'model_stage2.pt'), ckpt_path)

    for epoch in range(1, args.epochs_refit + 1):
        t0       = time.time()
        avg_loss = run_epoch_train(model, train_loader, optimizer, criterion,
                                   device, f"S3 Ep{epoch}/{args.epochs_refit}")
        scheduler.step()

        logits, targets = run_epoch_val(model, val_loader, device)
        best_t_e, val_f1 = find_best_threshold(logits, targets)
        print(f"[S3] Epoch {epoch:03d}/{args.epochs_refit} | "
              f"Loss={avg_loss:.4f} | F1={val_f1:.4f} | "
              f"Seuil={best_t_e:.2f} | {time.time()-t0:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_t  = best_t_e
            torch.save({
                'model_state' : model.state_dict(),
                'val_f1'      : val_f1,
                'threshold'   : best_t,
                'species_list': data['species_list'],
                'tab_mean'    : data['tab_mean'],
                'tab_std'     : data['tab_std'],
                'feature_cols': data['feature_cols'],
                'n_classes'   : data['n_classes'],
            }, ckpt_path)
            print(f"  --> Meilleur S3 (F1={val_f1:.4f})")

    print(f"\nStage 3 termine. Meilleur F1 : {best_f1:.4f}")
    return model, best_f1, best_t


# ============================================================================
# POST-PROCESSING — ENRICHISSEMENT PAR VOISINAGE
# ============================================================================
def postprocess_neighbors(sub_path, train_meta_df, labels_dict, out_path):
    """
    Pour chaque site test, enrichit les predictions avec les especes
    presentes dans les sites PA voisins (rayon KD_RADIUS_POST, k=K_NEIGHBORS).
    Une espece est ajoutee seulement si elle apparait dans >= MIN_NEIGHBOR_COUNT voisins.
    Source : Miss Qiu 2024 (3e place GeoLifeCLEF 2024).
    """
    print(f"\nPost-processing voisinage (r={KD_RADIUS_POST}°, k={K_NEIGHBORS}, "
          f"min_count={MIN_NEIGHBOR_COUNT})...")
    t0 = time.time()

    sub      = pd.read_csv(sub_path)
    test_meta = pd.read_csv(TEST_META)
    test_coords = (test_meta[['surveyId','lat','lon']]
                   .drop_duplicates('surveyId').set_index('surveyId'))

    pa_coords = (train_meta_df[['surveyId','lat','lon']]
                 .drop_duplicates('surveyId'))
    tree = cKDTree(pa_coords[['lat','lon']].values)

    test_sids  = test_coords.index.tolist()
    test_pts   = test_coords[['lat','lon']].values
    distances, indices = tree.query(test_pts, k=K_NEIGHBORS)

    sid_to_pred = {}
    for _, row in sub.iterrows():
        pred_str = str(row['predictions'])
        if pred_str and pred_str != 'nan':
            sid_to_pred[int(row['surveyId'])] = set(map(int, pred_str.split()))
        else:
            sid_to_pred[int(row['surveyId'])] = set()

    new_rows = []
    n_enriched = 0
    for i, sid in enumerate(test_sids):
        model_sp = sid_to_pred.get(int(sid), set())

        freq = {}
        for j, dist in zip(indices[i], distances[i]):
            if dist <= KD_RADIUS_POST:
                neighbor_sid = int(pa_coords.iloc[j]['surveyId'])
                for sp in labels_dict.get(neighbor_sid, set()):
                    freq[sp] = freq.get(sp, 0) + 1

        consensus = {sp for sp, cnt in freq.items()
                     if cnt >= MIN_NEIGHBOR_COUNT}

        final_sp = model_sp | consensus
        if len(consensus - model_sp) > 0:
            n_enriched += 1

        new_rows.append({
            'surveyId'   : sid,
            'predictions': ' '.join(map(str, sorted(final_sp))) if final_sp else ''
        })

    sub_out = pd.DataFrame(new_rows)
    sub_out.to_csv(out_path, index=False)
    print(f"  Sites enrichis : {n_enriched}/{len(test_sids)} ({100*n_enriched/len(test_sids):.1f}%)")
    print(f"  Soumission enrichie : {out_path} | Temps : {time.time()-t0:.1f}s")


# ============================================================================
# PREDICT
# ============================================================================
def predict(args, data=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_path = os.path.join(CHECKPOINTS_DIR, 'model_stage3.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(CHECKPOINTS_DIR, 'model_stage2.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(CHECKPOINTS_DIR, 'model_stage1.pt')
    print(f"Chargement : {ckpt_path}")

    ckpt         = torch.load(ckpt_path, map_location=device, weights_only=False)
    species_list = ckpt['species_list']
    tab_mean     = ckpt['tab_mean']
    tab_std      = ckpt['tab_std']
    feature_cols = ckpt['feature_cols']
    n_classes    = ckpt['n_classes']
    threshold    = ckpt['threshold']

    model = ModelV12(len(feature_cols), n_classes).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Modele charge. Seuil={threshold:.2f} | F1 val={ckpt['val_f1']:.4f}")

    if data is None:
        train_meta_df = pd.read_csv(LABELS_CSV)
        test_meta_df  = pd.read_csv(TEST_META)
        env_train_raw = load_env('train')
        env_test_raw  = load_env('test')
        coords        = train_meta_df[['surveyId','lat','lon']].drop_duplicates('surveyId')
        env_train_raw = env_train_raw.merge(coords, on='surveyId', how='left')
        _, env_test_imp = impute_soil(env_train_raw, env_test_raw, test_meta_df)
        tab_test = env_test_imp[['surveyId']+feature_cols].set_index('surveyId')
        landsat_test = load_landsat_dict('test')
        labels_dict, _ = load_labels(LABELS_CSV)
    else:
        tab_test      = data['tab_test']
        landsat_test  = data['landsat_test']
        train_meta_df = data['train_meta_df']
        labels_dict   = data['labels_dict']

    test_ids = pd.read_csv(TEST_META)['surveyId'].astype(int).tolist()
    print(f"{len(test_ids)} surveys test")

    test_ds = PADataset(test_ids, tab_test, landsat_test,
                        labels_dict=None, species_list=species_list,
                        split='test', tab_mean=tab_mean, tab_std=tab_std)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    raw_path = os.path.join(CHECKPOINTS_DIR, 'submission_v12_raw.csv')

    with open(raw_path, 'w') as f:
        f.write('surveyId,predictions\n')
        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Prediction'):
                sids  = batch['survey_id']
                tab   = batch['tab'].to(device,     non_blocking=True)
                ls    = batch['landsat'].to(device, non_blocking=True)
                img   = batch['img'].to(device,     non_blocking=True)
                probs = torch.sigmoid(model(tab, ls, img)).cpu().numpy()
                for i, sid in enumerate(sids):
                    sp_ids = sorted([species_list[j]
                                     for j in np.where(probs[i] >= threshold)[0]])
                    if not sp_ids:
                        sp_ids = [species_list[np.argmax(probs[i])]]
                    f.write(f"{sid},{' '.join(map(str, sp_ids))}\n")

    print(f"Predictions brutes : {raw_path}")

    # Post-processing voisinage
    final_path = os.path.join(CHECKPOINTS_DIR, 'submission_v12_final.csv')
    postprocess_neighbors(raw_path, train_meta_df, labels_dict, final_path)

    # Verification
    sample  = pd.read_csv(f'{DATA}/GLC25_SAMPLE_SUBMISSION.csv')
    sub     = pd.read_csv(final_path)
    missing = set(sample['surveyId']) - set(sub['surveyId'])
    print(f"\nSoumission finale : {final_path}")
    print(f"Lignes : {len(sub)} | IDs manquants : {len(missing)}")


# ============================================================================
# CHARGEMENT DES DONNEES COMMUN
# ============================================================================
def load_all_data(args):
    print("Chargement donnees...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")

    labels_dict, species_list = load_labels(LABELS_CSV)
    n_classes = len(species_list)
    print(f"  {len(labels_dict)} surveys, {n_classes} especes")

    env_train_raw = load_env('train')
    env_test_raw  = load_env('test')
    train_meta_df = pd.read_csv(LABELS_CSV)
    test_meta_df  = pd.read_csv(TEST_META)
    coords        = train_meta_df[['surveyId','lat','lon']].drop_duplicates('surveyId')
    env_train_raw = env_train_raw.merge(coords, on='surveyId', how='left')
    env_train_imp, env_test_imp = impute_soil(env_train_raw, env_test_raw, test_meta_df)

    feature_cols = [c for c in env_train_imp.columns
                    if c not in ['surveyId','lat','lon',
                                 'lat_block','lon_block','geo_block',
                                 'lat_block4','lon_block4','geo_block4']]
    tab_train = env_train_imp[['surveyId']+feature_cols].set_index('surveyId')
    tab_test  = env_test_imp[['surveyId']+feature_cols].set_index('surveyId')
    print(f"  Features : {len(feature_cols)} | NaN={tab_train.isnull().sum().sum()}")

    landsat_train = load_landsat_dict('train')
    landsat_test  = load_landsat_dict('test')

    print("Split spatial...")
    train_ids, val_ids = make_spatial_split(
        labels_dict, train_meta_df, val_ratio=0.20, min_val_blocks=10)

    return {
        'device'       : device,
        'labels_dict'  : labels_dict,
        'species_list' : species_list,
        'n_classes'    : n_classes,
        'tab_train'    : tab_train,
        'tab_test'     : tab_test,
        'landsat_train': landsat_train,
        'landsat_test' : landsat_test,
        'train_ids'    : train_ids,
        'val_ids'      : val_ids,
        'feature_cols' : feature_cols,
        'n_features'   : len(feature_cols),
        'train_meta_df': train_meta_df,
        'test_meta_df' : test_meta_df,
    }


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',         action='store_true',
                        help='Lance les 3 stages + predict')
    parser.add_argument('--predict',     action='store_true')
    parser.add_argument('--epochs',      type=int,   default=30,
                        help='Epochs stage 1 PA only')
    parser.add_argument('--epochs-ft',   type=int,   default=10,
                        help='Epochs stage 2 fine-tune PO')
    parser.add_argument('--epochs-refit',type=int,   default=5,
                        help='Epochs stage 3 re-fine-tune PA')
    parser.add_argument('--batch-size',  type=int,   default=32)
    parser.add_argument('--lr',          type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    if args.all:
        data = load_all_data(args)
        stage1_train(args, data)
        stage2_finetune(args, data, None)
        stage3_refinetune(args, data)
        predict(args, data)

    elif args.predict:
        predict(args)

    else:
        parser.print_help()

if __name__ == '__main__':
    main()