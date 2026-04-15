# -*- coding: utf-8 -*-
"""
EXPLICABILITÉ MULTIMODALE COMPLÈTE POUR SOUTENANCE
Version finale avec les 3 parties bien séparées
"""

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from model_final import ModelV12, PADataset, load_all_data

import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore")

CHECKPOINTS = 'checkpoints_v12'
EXPLAIN_DF_PATH = f'{CHECKPOINTS}/val_explainability_full_permimp_gradcam.parquet'

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
print(f"Device : {device}")


def load_model_and_data():
    ckpt = torch.load(f'{CHECKPOINTS}/model_stage1.pt', map_location=device, weights_only=False)
    model = ModelV12(len(ckpt['feature_cols']), ckpt['n_classes']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    args_dummy = type('obj', (object,), {'batch_size': 32})()
    data = load_all_data(args_dummy)

    train_ds = PADataset(data['train_ids'], data['tab_train'], data['landsat_train'],
                         data['labels_dict'], data['species_list'], split='train')

    data['tab_mean'] = train_ds.tab_mean
    data['tab_std'] = train_ds.tab_std
    data['feature_names'] = ckpt.get('feature_cols', [])

    return model, data, ckpt['threshold'], ckpt['species_list']


# =====================================================
# 3. Importance par canal Sentinel (R, G, B, NIR)
#    via Input × Gradient sur l'encodeur Sentinel
# =====================================================
SENTINEL_BANDS = ['Red', 'Green', 'Blue', 'NIR']

def grad_cam_sentinel(model, img_tensor):
    """Retourne l'importance relative de chaque canal Sentinel (R, G, B, NIR).

    Méthode : Input × Gradient sur sent_enc.
      - Forward de img à travers adapter → backbone → pool → proj
      - Backprop depuis ||embedding||_1 (scalaire)
      - channel_score[c] = mean_{h,w}( |grad[c,h,w]| × |img[c,h,w]| )
      - Normalisation : les 4 scores somment à 1.0

    Retourne : liste [r, g, b, nir] de floats normalisés (somme = 1.0)
               + scalaire gradcam_total (saliency totale avant normalisation)
    """
    try:
        model.eval()
        # Détache du graphe de calcul courant, crée une nouvelle feuille avec grad
        img = img_tensor.unsqueeze(0).detach().clone().float().to(device)
        img.requires_grad_(True)

        # Forward uniquement via sent_enc (adapter Conv4→3, backbone EfficientNet-B0,
        # pool AdaptiveAvgPool2d(1), proj Linear(1280→128))
        feat = model.sent_enc(img)          # [1, 128]

        # Scalaire de backprop = norme L1 de l'embedding
        model.zero_grad()
        feat.abs().sum().backward()

        # img.grad : [1, 4, H, W]
        grad = img.grad[0].detach()         # [4, 64, 64]

        # Input × Gradient : importance locale de chaque pixel × canal
        saliency = grad.abs() * img[0].detach().abs()   # [4, 64, 64]

        # Score par canal = moyenne spatiale
        channel_scores = saliency.mean(dim=[1, 2])      # [4]

        total = float(channel_scores.sum().item())

        # Normalisation → pourcentages (somme à 1.0)
        if total > 0:
            norm_scores = (channel_scores / total).cpu().numpy().tolist()
        else:
            norm_scores = [0.25, 0.25, 0.25, 0.25]

        return norm_scores, total           # ([r, g, b, nir], saliency_totale)
    except Exception:
        return [0.25, 0.25, 0.25, 0.25], 0.0


def precompute_explainability(sample_size=3500):
    print(f"Calcul COMPLET : Ablation + Permutation Importance + Grad-CAM ({sample_size} samples)")
    global model
    model, data, threshold, species_list = load_model_and_data()

    val_ds = PADataset(data['val_ids'], data['tab_train'], data['landsat_train'],
                       data['labels_dict'], species_list, split='train',
                       tab_mean=data['tab_mean'], tab_std=data['tab_std'])

    indices = np.random.choice(len(val_ds), min(sample_size, len(val_ds)), replace=False)
    subset = torch.utils.data.Subset(val_ds, indices)
    loader = torch.utils.data.DataLoader(subset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    records = []
    global_perm_acc = []   # accumule les matrices (batch_size, n_features) pour agrégation globale

    for batch in tqdm(loader, desc="Calcul explicabilité"):
        tab = batch['tab'].to(device)
        ls = batch['landsat'].to(device)
        img = batch['img'].to(device)

        with torch.no_grad():
            full_prob = torch.sigmoid(model(tab, ls, img)).cpu().numpy()

            # ====================== 1. ABLATION ======================
            p_no_tab = torch.sigmoid(model(torch.zeros_like(tab), ls, img)).cpu().numpy()
            p_no_ls  = torch.sigmoid(model(tab, torch.zeros_like(ls), img)).cpu().numpy()
            p_no_img = torch.sigmoid(model(tab, ls, torch.zeros_like(img))).cpu().numpy()

            # ====================== 2. PERMUTATION IMPORTANCE ======================
            # Pour chaque feature j : on mélange ses valeurs dans le batch,
            # on mesure la chute de probabilité UNIQUEMENT sur les espèces prédites
            # (prob >= threshold), cohérent avec le calcul d'ablation.
            n_features = tab.shape[1]
            perm_imp = np.zeros((tab.shape[0], n_features))
            for j in range(n_features):
                tab_perm = tab.clone()
                perm_idx = torch.randperm(tab.shape[0], device=device)
                tab_perm[:, j] = tab[perm_idx, j]
                prob_perm = torch.sigmoid(model(tab_perm, ls, img)).cpu().numpy()
                # chute mesurée seulement sur les espèces prédites par ce survey
                for i_s in range(tab.shape[0]):
                    mask = full_prob[i_s] >= threshold
                    if mask.any():
                        perm_imp[i_s, j] = np.mean(
                            full_prob[i_s][mask] - prob_perm[i_s][mask]
                        )
                    # sinon reste 0.0

        # Accumulation pour agrégation globale (moyenne sur tous les surveys)
        global_perm_acc.append(perm_imp)  # (batch_size, n_features)

        def imp(full, ablated):
            mask = full >= threshold
            return np.mean(full[mask] - ablated[mask]) if np.any(mask) else 0.0

        for i in range(len(batch['survey_id'])):
            sid = int(batch['survey_id'][i])
            true_sp = list(data['labels_dict'].get(sid, []))
            top_pred = [species_list[j] for j in np.argsort(full_prob[i])[-8:][::-1]
                        if full_prob[i][j] >= threshold]

            # Top-5 features pour ce survey
            top_idx = np.argsort(perm_imp[i])[-5:][::-1]
            top_features = [(data['feature_names'][idx], float(perm_imp[i][idx]))
                           for idx in top_idx if idx < len(data['feature_names'])]

            # ====================== 3. Input × Gradient Sentinel ======================
            gc_channels, gc_total = grad_cam_sentinel(model, img[i])

            records.append({
                'surveyId': sid,
                'true_species': true_sp,
                'top_predicted': top_pred,
                'confidence': float(full_prob[i].max()),
                # 1. Ablation - Importance des 3 modalités
                'tab_imp':      imp(full_prob[i], p_no_tab[i]),
                'landsat_imp':  imp(full_prob[i], p_no_ls[i]),
                'sentinel_imp': imp(full_prob[i], p_no_img[i]),
                # 2. Permutation Importance - Top-5 features tabulaires
                'perm_top_features': [f[0] for f in top_features],
                'perm_top_values':   [f[1] for f in top_features],
                # 3. Importance par canal Sentinel (R, G, B, NIR) - normalisée
                'gradcam_channels': gc_channels,   # [r, g, b, nir] somme=1.0
                'gradcam_score':    gc_total,       # saliency totale (scalaire)
            })

    df = pd.DataFrame(records)

    # lat/lon/region/country viennent du CSV metadata
    # (ces colonnes sont droppées de tab_train lors du chargement dans model_final.py)
    from model_final import DATA
    meta = pd.read_csv(
        f'{DATA}/GLC25_PA_metadata_train.csv',
        usecols=['surveyId', 'lat', 'lon', 'region', 'country'],
    ).drop_duplicates('surveyId')
    df = df.merge(meta, on='surveyId', how='left')

    os.makedirs(CHECKPOINTS, exist_ok=True)
    df.to_parquet(EXPLAIN_DF_PATH, index=False)
    print(f"✅ Calcul terminé ({len(df)} échantillons)")

    # ── Agrégation globale de la Permutation Importance ───────────────────
    # Moyenne sur tous les surveys : quelle feature tabulaire est globalement
    # la plus importante pour les prédictions du modèle ?
    all_perm = np.vstack(global_perm_acc)          # (n_surveys, n_features)
    global_mean = all_perm.mean(axis=0)             # (n_features,)
    feature_names = data['feature_names']

    global_imp_df = pd.DataFrame({
        'feature':    feature_names,
        'perm_imp':   global_mean,
    }).sort_values('perm_imp', ascending=False).reset_index(drop=True)

    global_imp_path = f'{CHECKPOINTS}/global_feature_importance.parquet'
    global_imp_df.to_parquet(global_imp_path, index=False)

    print("\n=== RÉSULTATS GLOBAUX ===")
    print(df[['tab_imp', 'landsat_imp', 'sentinel_imp', 'gradcam_score']].mean().round(4))
    # Importance moyenne par canal Sentinel (R, G, B, NIR)
    gc_arr = np.vstack(df['gradcam_channels'].values)  # (n, 4)
    gc_mean = gc_arr.mean(axis=0)
    print("\n=== IMPORTANCE CANAUX SENTINEL (moyenne normalisée) ===")
    for band, score in zip(SENTINEL_BANDS, gc_mean):
        print(f"  {band:6s}: {score:.4f} ({score*100:.1f}%)")
    print("\n=== TOP-10 FEATURES TABULAIRES (Permutation Importance globale) ===")
    print(global_imp_df.head(10).to_string(index=False))
    print(f"\nAgrégation sauvegardée : {global_imp_path}")

    return df


if __name__ == "__main__":
    if not os.path.exists(EXPLAIN_DF_PATH) or 'gradcam_channels' not in pd.read_parquet(EXPLAIN_DF_PATH, columns=[]).columns:
        if os.path.exists(EXPLAIN_DF_PATH):
            print("Fichier existant mais format ancien (sans gradcam_channels) — recalcul.")
            os.remove(EXPLAIN_DF_PATH)
        precompute_explainability(sample_size=3500)
    else:
        print("Fichier déjà existant.")
        df = pd.read_parquet(EXPLAIN_DF_PATH)
        print(df[['tab_imp', 'landsat_imp', 'sentinel_imp', 'gradcam_score']].mean().round(4))
        gc_arr = np.vstack(df['gradcam_channels'].values)
        gc_mean = gc_arr.mean(axis=0)
        print("\n=== IMPORTANCE CANAUX SENTINEL ===")
        for band, score in zip(SENTINEL_BANDS, gc_mean):
            print(f"  {band:6s}: {score:.4f} ({score*100:.1f}%)")
        perm_vals = np.vstack(df['perm_top_values'].values)
        print(f"\nPermutation importance moyenne (top-5) : {perm_vals.mean(axis=0).round(4)}")
