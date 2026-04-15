# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Précalcul val set
=====================================
Ce script :
  1. Charge le meilleur checkpoint v4 (stage3 > stage2 > stage1)
  2. Reconstruit le val set (même split stratifié seed=42)
  3. Fait l'inférence sur tous les surveys val
  4. Sauvegarde predictions_val.parquet

Colonnes du parquet :
  surveyId, lat, lon, region, y_true (list), y_pred_prob (list),
  y_pred_bin (list), sample_f1, n_predicted, n_true

Lancement :
    TMPDIR=/dev/shm CUDA_VISIBLE_DEVICES=1 \
    /home/barrage/grp2/miniconda3/envs/challenge/bin/python \
    /home/grp2/alvin/precalcul.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

# Importer les utilitaires de model_final.py (Berline — HiServer-XLR10)
sys.path.insert(0, '/home/grp2/challenge_grp2')
from model_final import (
    ModelV12, PADataset,
    load_env, load_landsat_dict, load_labels,
    impute_soil, make_spatial_split,
    LABELS_CSV, TEST_META,
)
CHECKPOINTS_DIR = '/home/grp2/challenge_grp2/checkpoints_v12'

# ============================================================================
# CONFIG
# ============================================================================
DATA         = '/data/challenge2026MIASHS'
OUTPUT_DIR   = '/home/barrage/grp2'
PARQUET_PATH = os.path.join(OUTPUT_DIR, 'predictions_val.parquet')
BATCH_SIZE   = 128
NUM_WORKERS  = 3


# ============================================================================
# CHARGEMENT DU MEILLEUR CHECKPOINT
# ============================================================================
def load_best_checkpoint(device):
    for stage in ['model_stage3.pt', 'model_stage2.pt', 'model_stage1.pt']:
        path = os.path.join(CHECKPOINTS_DIR, stage)
        if os.path.exists(path):
            print(f"Checkpoint trouvé : {path}")
            ckpt = torch.load(path, map_location=device, weights_only=False)
            return ckpt, path
    raise FileNotFoundError(
        f"Aucun checkpoint trouvé dans {CHECKPOINTS_DIR}. "
        "Lancer v4.py --all d'abord."
    )


# ============================================================================
# RECONSTRUCTION DU VAL SET
# ============================================================================
def build_val_dataset(ckpt, device):
    print("\nChargement des données...")
    t0 = time.time()

    labels_dict, species_list = load_labels(LABELS_CSV)
    train_meta_df = pd.read_csv(LABELS_CSV)
    test_meta_df  = pd.read_csv(TEST_META)

    env_train_raw = load_env('train')
    env_test_raw  = load_env('test')
    coords        = train_meta_df[['surveyId', 'lat', 'lon']].drop_duplicates('surveyId')
    env_train_raw = env_train_raw.merge(coords, on='surveyId', how='left')

    env_train_imp, env_test_imp = impute_soil(env_train_raw, env_test_raw, test_meta_df)

    feature_cols = ckpt['feature_cols']
    tab_train    = env_train_imp[['surveyId'] + [c for c in feature_cols
                                                 if c in env_train_imp.columns]].set_index('surveyId')

    # Réordonner les colonnes selon l'ordre du checkpoint (model_final : 64 features env, pas de CHELSA)
    tab_train = tab_train.reindex(columns=feature_cols, fill_value=0)

    landsat_dict = load_landsat_dict('train')

    print("Split spatial (identique à l'entraînement model_final.py)...")
    _, val_ids = make_spatial_split(labels_dict, train_meta_df)

    # Table surveyId → region : pas dans model_final (blocs géo), on laisse vide
    region_map = {}

    val_ds = PADataset(
        val_ids, tab_train, landsat_dict,
        labels_dict, species_list, split='train',
        tab_mean=ckpt['tab_mean'], tab_std=ckpt['tab_std'],
    )
    print(f"  Val dataset : {len(val_ds)} surveys | {time.time() - t0:.1f}s")
    return val_ds, val_ids, species_list, region_map


# ============================================================================
# INFÉRENCE
# ============================================================================
def run_inference(model, val_ds, val_ids, species_list, region_map, threshold, device):
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    model.eval()
    records    = []
    all_logits = []
    all_y      = []
    t0         = time.time()

    print("\nInférence sur le val set...")
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Val inference"):
            tab = batch['tab'].to(device, non_blocking=True)
            ls  = batch['landsat'].to(device, non_blocking=True)
            img = batch['img'].to(device, non_blocking=True)

            logits = model(tab, ls, img)  # ModelV12 : 3 entrées (pas de geo)
            probs  = torch.sigmoid(logits).cpu().numpy()
            y_true = batch['y'].numpy()

            all_logits.append(logits.cpu())
            all_y.append(batch['y'])

            for i, sid_str in enumerate(batch['survey_id']):
                sid    = int(sid_str)
                prob   = probs[i]
                y_b    = (prob >= threshold).astype(np.int8)
                y_t    = y_true[i].astype(np.int8)
                # reshape en (1, n_classes) — average='samples' requiert du 2D
                sf1    = float(f1_score(y_t.reshape(1, -1), y_b.reshape(1, -1),
                                        average='samples', zero_division=0))

                records.append({
                    'surveyId'    : sid,
                    'region'      : region_map.get(sid, 'Unknown'),
                    'y_true'      : y_t.tolist(),
                    'y_pred_prob' : prob.tolist(),
                    'y_pred_bin'  : y_b.tolist(),
                    'sample_f1'   : sf1,
                    'n_predicted' : int(y_b.sum()),
                    'n_true'      : int(y_t.sum()),
                })

    elapsed = time.time() - t0

    # F1 global sample-averaged
    all_logits_cat = torch.cat(all_logits)
    all_y_cat      = torch.cat(all_y)
    probs_all      = torch.sigmoid(all_logits_cat).numpy()
    y_all          = all_y_cat.numpy().astype(int)
    global_f1      = f1_score(y_all, (probs_all >= threshold).astype(int),
                               average='samples', zero_division=0)

    print(f"\nInférence terminée en {elapsed:.1f}s")
    print(f"  val F1 (seuil={threshold:.2f}) = {global_f1:.4f}")
    print(f"  N prédictions/site moy : {np.mean([r['n_predicted'] for r in records]):.1f}")
    return records


# ============================================================================
# SAUVEGARDE
# ============================================================================
def save_parquet(records):
    df = pd.DataFrame(records)
    # lat / lon manquent dans les records (le DataLoader ne les retourne pas directement)
    # on les ajoute depuis le CSV
    meta = pd.read_csv(LABELS_CSV)[['surveyId', 'lat', 'lon']].drop_duplicates('surveyId')
    df   = df.merge(meta, on='surveyId', how='left')

    df.to_parquet(PARQUET_PATH, index=False)
    print(f"\nSauvegardé : {PARQUET_PATH}")
    print(f"  {len(df)} surveys | colonnes : {list(df.columns)}")
    print(f"  F1 moyen   : {df['sample_f1'].mean():.4f}")
    print(f"  F1 médiane : {df['sample_f1'].median():.4f}")
    return df


# ============================================================================
# MAIN
# ============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")

    ckpt, ckpt_path = load_best_checkpoint(device)
    print(f"Checkpoint : val_f1={ckpt['val_f1']:.4f} | seuil={ckpt['threshold']:.2f} | "
          f"n_classes={ckpt['n_classes']} | n_features={len(ckpt['feature_cols'])}")

    model = ModelV12(len(ckpt['feature_cols']), ckpt['n_classes']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    val_ds, val_ids, species_list, region_map = build_val_dataset(ckpt, device)
    records = run_inference(
        model, val_ds, val_ids, species_list, region_map,
        threshold=ckpt['threshold'], device=device,
    )
    save_parquet(records)

    # Sauvegarder aussi la liste des espèces et des features pour les autres scripts
    np.save(os.path.join(OUTPUT_DIR, 'species_list.npy'), np.array(ckpt['species_list']))
    np.save(os.path.join(OUTPUT_DIR, 'feature_cols.npy'), np.array(ckpt['feature_cols']))
    print(f"\nAuxiliaires sauvegardés : species_list.npy, feature_cols.npy")


if __name__ == '__main__':
    main()
