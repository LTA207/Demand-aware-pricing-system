"""
Script to train and save the product price optimization model
REVIEW PENALTY VERSION with Trust Score and Discount Range

This model:
- Uses SBERT embeddings for product name similarity
- Includes weighted KNN features with market/discount range penalties
- Trust score mechanism for review reliability
- Supports outlier detection and discount range optimization
- Uses only TRAIN set for all artifacts (no data leakage)

Input: name, category, store, price (giá gốc/giá nhập)
Optional: comment_count, rating (for existing products)
Output: probability of sold > 100 at given price
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
import math
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")

print("=" * 80)
print("TRAINING PRODUCT PRICE OPTIMIZATION MODEL - REVIEW PENALTY VERSION")
print("With SBERT + Trust Score + Weighted KNN + No Data Leakage")
print("=" * 80)


# ============================================================
# CONFIG
# ============================================================
DATA_PATH = "./category_group_price_tier_review.csv"
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
NN_SIMILAR_K = 20
TOP_STORES = 50
RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_SAVE_PATH = './models'

# ============================================================
# LOAD DATA
# ============================================================
print("\n--- Loading data ---")
df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded {len(df)} products")

# Check required columns
required_cols = ['name', 'sold', 'category_group', 'store_name', 'price', 'original_price']
for c in required_cols:
    if c not in df.columns:
        raise ValueError(f"Thiếu cột bắt buộc trong dataset: {c}")

# ============================================================
# PREPROCESSING
# ============================================================
print("\n--- Preprocessing ---")

# Compute discount_percent (SAFE - NO LEAK)
if 'discount_percent' not in df.columns:
    eps = 1e-9
    df['discount_percent'] = (
        (df['original_price'].fillna(df['price']) - df['price'])
        / (df['original_price'].fillna(df['price']) + eps)
    ).clip(lower=0, upper=1.5)
else:
    df['discount_percent'] = df['discount_percent'].astype(float)
    wrong = df['discount_percent'] > 3
    df.loc[wrong, 'discount_percent'] = df.loc[wrong, 'discount_percent'] / 100.0
    df['discount_percent'] = df['discount_percent'].clip(0, 1.5)

# Fill optional columns
df['comment_count'] = df.get('comment_count', 0)
df['rating'] = df.get('rating', 4.8)

# Basic cleaning
df = df.dropna(subset=['name', 'sold', 'category_group']).copy()
df['price'] = df['price'].fillna(0).astype(float)
df['original_price'] = df['original_price'].fillna(df['price']).astype(float)
df['sold'] = df['sold'].astype(float)
df['is_sold_well'] = (df['sold'] > 100).astype(int)

# Create processed category/store
min_samples = 50
cat_counts = df['category_group'].value_counts()
major_categories = cat_counts[cat_counts >= min_samples].index.tolist()
df['category_group_processed'] = df['category_group'].apply(
    lambda x: x if x in major_categories else 'Other'
)

top_stores = df['store_name'].value_counts().nlargest(TOP_STORES).index.tolist()
df['store_processed'] = df['store_name'].apply(
    lambda x: x if x in top_stores else 'OtherStore'
)

print(f"✅ After preprocessing: {len(df)} samples")
print(f"✅ Category groups (processed): {df['category_group_processed'].nunique()}")
print(f"✅ Top stores: {len(top_stores)}")
print(f"✅ Sold well distribution: {df['is_sold_well'].value_counts().to_dict()}")


# ============================================================
# TRAIN/TEST SPLIT (80/20)
# ============================================================
print("\n--- Train/Test Split ---")
df_train_full, df_test_holdout = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df['is_sold_well']
)

print(f"✅ Train size: {len(df_train_full)}")
print(f"✅ Holdout test size: {len(df_test_holdout)}")


# ============================================================
# SBERT EMBEDDING
# ============================================================
print("\n--- Computing SBERT Embeddings ---")
print(f"Loading SBERT model: {SBERT_MODEL_NAME}")
embed_model = SentenceTransformer(SBERT_MODEL_NAME)

print("Computing embeddings for entire dataset (train+test) ...")
names_all = df['name'].fillna("").astype(str).tolist()
embs_all = embed_model.encode(names_all, show_progress_bar=True, convert_to_numpy=True)
emb_dim = embs_all.shape[1]

train_orig_idx = df_train_full.index.to_numpy()
test_orig_idx = df_test_holdout.index.to_numpy()

embs_train = embs_all[train_orig_idx]
embs_test = embs_all[test_orig_idx]

df_train_full = df_train_full.reset_index(drop=True)
df_test_holdout = df_test_holdout.reset_index(drop=True)

print(f"✅ Embeddings computed: {emb_dim} dimensions")
print(f"✅ Train embeddings: {embs_train.shape}")
print(f"✅ Test embeddings: {embs_test.shape}")


# ============================================================
# HELPER FUNCTION: Compute weight for neighbor based on price/discount deviation
# ============================================================
def compute_weight_for_neighbor(price, discount, market_low, market_high, disc_low, disc_high):
    # weight for price deviation
    if price < market_low:
        dev_p = (market_low - price) / market_low
    elif price > market_high:
        dev_p = (price - market_high) / market_high
    else:
        dev_p = 0

    # convert to weight 1 → 0.3
    w_price = max(0.3, 1.0 - dev_p * 1.8)

    # weight for discount deviation
    if discount < disc_low:
        dev_d = (disc_low - discount)
    elif discount > disc_high:
        dev_d = (discount - disc_high)
    else:
        dev_d = 0

    # discount deviations usually more severe
    w_disc = max(0.3, 1.0 - dev_d * 4.0)

    # final weight = combined
    return max(0.15, min(1.0, (w_price + w_disc) / 2))


# ============================================================
# TRAINING WITH PROPER CV (NO LEAKAGE) on df_train_full
# ============================================================
print("\n" + "=" * 80)
print("TRAINING WITH CROSS-VALIDATION ON TRAIN SET")
print("=" * 80)

numeric_base_cols = ['price', 'comment_count', 'rating']
df_train_full[numeric_base_cols] = df_train_full[numeric_base_cols].astype(float)

y_train = df_train_full['is_sold_well'].values
oof_probs = np.full(len(df_train_full), np.nan)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

fold_models = []
fold_scalers = []
fold_encoders = []
fold_nn_models = []
fold_cat_mean_maps = []

print("\nTraining with proper cross-validation on TRAIN (no leakage from HOLDOUT)...")

for fold, (train_idx, val_idx) in enumerate(skf.split(df_train_full, y_train)):
    print(f"\n=== FOLD {fold+1} ===")

    df_tr = df_train_full.iloc[train_idx].copy()
    df_val = df_train_full.iloc[val_idx].copy()

    # 1. FIT NEAREST NEIGHBORS on TRAIN FOLD only
    train_embs_fold = embs_train[train_idx]
    nn_fold = NearestNeighbors(n_neighbors=NN_SIMILAR_K+1, metric='cosine', n_jobs=-1)
    nn_fold.fit(train_embs_fold)

    # 2. SIMILARITY FEATURES WITH WEIGHTED AVERAGING
    # For train: kneighbors of train_embs_fold against itself
    _, train_indices = nn_fold.kneighbors(train_embs_fold, n_neighbors=NN_SIMILAR_K+1)

    s_price_tr = np.zeros(len(train_embs_fold))
    s_orig_tr = np.zeros(len(train_embs_fold))
    s_sold_tr = np.zeros(len(train_embs_fold))
    s_pct_tr = np.zeros(len(train_embs_fold))
    s_comment_tr = np.zeros(len(train_embs_fold))
    s_rating_tr = np.zeros(len(train_embs_fold))
    s_disc_tr = np.zeros(len(train_embs_fold))

    for i in range(len(train_embs_fold)):
        neigh_idx = train_indices[i, 1:NN_SIMILAR_K+1]
        if len(neigh_idx) == 0:
            continue
        neigh = df_tr.iloc[neigh_idx]
        
        # compute market reference from neighbors
        market_low = neigh['price'].quantile(0.25)
        market_high = neigh['price'].quantile(0.75)
        disc_low = neigh['discount_percent'].quantile(0.25)
        disc_high = neigh['discount_percent'].quantile(0.75)
        
        # compute weights for each neighbor
        weights = []
        for _, r in neigh.iterrows():
            w = compute_weight_for_neighbor(
                price=r['price'],
                discount=r['discount_percent'],
                market_low=market_low,
                market_high=market_high,
                disc_low=disc_low,
                disc_high=disc_high
            )
            weights.append(w)
        weights = np.array(weights)
        
        # weighted averages
        s_price_tr[i] = np.average(neigh['price'], weights=weights)
        s_orig_tr[i] = np.average(neigh['original_price'], weights=weights)
        s_sold_tr[i] = np.average(neigh['sold'], weights=weights)
        s_pct_tr[i] = np.average(neigh['is_sold_well'], weights=weights)
        s_comment_tr[i] = np.average(neigh['comment_count'], weights=weights)
        s_rating_tr[i] = np.average(neigh['rating'], weights=weights)
        s_disc_tr[i] = np.average(neigh['discount_percent'], weights=weights)

    df_tr['sim_avg_price'] = s_price_tr
    df_tr['sim_avg_original'] = s_orig_tr
    df_tr['sim_avg_sold'] = s_sold_tr
    df_tr['sim_pct_sold_gt100'] = s_pct_tr
    df_tr['sim_comment_avg'] = s_comment_tr
    df_tr['sim_rating_avg'] = s_rating_tr
    df_tr['sim_avg_discount'] = s_disc_tr

    # For validation: kneighbors of val_embs against train_embs_fold
    val_embs_fold = embs_train[val_idx]
    _, val_indices = nn_fold.kneighbors(val_embs_fold, n_neighbors=NN_SIMILAR_K+1)

    s_price_val = np.zeros(len(val_embs_fold))
    s_orig_val = np.zeros(len(val_embs_fold))
    s_sold_val = np.zeros(len(val_embs_fold))
    s_pct_val = np.zeros(len(val_embs_fold))
    s_comment_val = np.zeros(len(val_embs_fold))
    s_rating_val = np.zeros(len(val_embs_fold))
    s_disc_val = np.zeros(len(val_embs_fold))

    for i in range(len(val_embs_fold)):
        neigh_idx = val_indices[i, 1:NN_SIMILAR_K+1]
        if len(neigh_idx) == 0:
            continue
        neigh = df_tr.iloc[neigh_idx]
        
        # compute market reference from neighbors (train only)
        market_low = neigh['price'].quantile(0.25)
        market_high = neigh['price'].quantile(0.75)
        disc_low = neigh['discount_percent'].quantile(0.25)
        disc_high = neigh['discount_percent'].quantile(0.75)
        
        # compute weights
        weights = []
        for _, r in neigh.iterrows():
            w = compute_weight_for_neighbor(
                price=r['price'],
                discount=r['discount_percent'],
                market_low=market_low,
                market_high=market_high,
                disc_low=disc_low,
                disc_high=disc_high
            )
            weights.append(w)
        weights = np.array(weights)
        
        # weighted averages
        s_price_val[i] = np.average(neigh['price'], weights=weights)
        s_orig_val[i] = np.average(neigh['original_price'], weights=weights)
        s_sold_val[i] = np.average(neigh['sold'], weights=weights)
        s_pct_val[i] = np.average(neigh['is_sold_well'], weights=weights)
        s_comment_val[i] = np.average(neigh['comment_count'], weights=weights)
        s_rating_val[i] = np.average(neigh['rating'], weights=weights)
        s_disc_val[i] = np.average(neigh['discount_percent'], weights=weights)

    df_val['sim_avg_price'] = s_price_val
    df_val['sim_avg_original'] = s_orig_val
    df_val['sim_avg_sold'] = s_sold_val
    df_val['sim_pct_sold_gt100'] = s_pct_val
    df_val['sim_comment_avg'] = s_comment_val
    df_val['sim_rating_avg'] = s_rating_val
    df_val['sim_avg_discount'] = s_disc_val

    # 3. CATEGORY MEAN ENCODING (using df_tr only)
    cat_mean_price_map = df_tr.groupby('category_group_processed')['price'].mean().to_dict()
    cat_mean_orig_map = df_tr.groupby('category_group_processed')['original_price'].mean().to_dict()
    global_mean_price = df_tr['price'].mean()
    global_mean_orig = df_tr['original_price'].mean()

    df_tr['cat_mean_price'] = df_tr['category_group_processed'].map(cat_mean_price_map).fillna(global_mean_price)
    df_tr['cat_mean_original'] = df_tr['category_group_processed'].map(cat_mean_orig_map).fillna(global_mean_orig)

    df_val['cat_mean_price'] = df_val['category_group_processed'].map(cat_mean_price_map).fillna(global_mean_price)
    df_val['cat_mean_original'] = df_val['category_group_processed'].map(cat_mean_orig_map).fillna(global_mean_orig)

    # 4. ADD INDICATOR FEATURES
    df_tr['has_comment_data'] = (df_tr['comment_count'] > 0).astype(float)
    df_tr['has_rating_data'] = (df_tr['rating'] > 0).astype(float)
    df_val['has_comment_data'] = (df_val['comment_count'] > 0).astype(float)
    df_val['has_rating_data'] = (df_val['rating'] > 0).astype(float)

    # 5. BUILD FEATURES (include sim_avg_discount)
    numeric_cols = [
        'price', 'cat_mean_price', 'cat_mean_original',
        'sim_avg_price', 'sim_avg_original', 'sim_avg_sold', 'sim_pct_sold_gt100',
        'comment_count', 'rating', 'has_comment_data', 'has_rating_data', 'sim_avg_discount'
    ]

    # FIT ONEHOT ENCODER on TRAIN only
    ohe_fold = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    cat_ohe_train = ohe_fold.fit_transform(df_tr[['store_processed', 'category_group_processed']])
    cat_ohe_cols = ohe_fold.get_feature_names_out(['store_processed', 'category_group_processed']).tolist()

    X_cat_train = pd.DataFrame(cat_ohe_train, columns=cat_ohe_cols, index=df_tr.index)
    X_num_train = df_tr[numeric_cols].reset_index(drop=True)
    X_train = pd.concat([X_num_train, X_cat_train.reset_index(drop=True)], axis=1).fillna(0)

    # TRANSFORM validation
    cat_ohe_val = ohe_fold.transform(df_val[['store_processed', 'category_group_processed']])
    X_cat_val = pd.DataFrame(cat_ohe_val, columns=cat_ohe_cols, index=df_val.index)
    X_num_val = df_val[numeric_cols].reset_index(drop=True)
    X_val = pd.concat([X_num_val, X_cat_val.reset_index(drop=True)], axis=1).fillna(0)

    # FIT SCALER on TRAIN only
    scaler_fold = StandardScaler()
    X_train[numeric_cols] = scaler_fold.fit_transform(X_train[numeric_cols])
    X_val[numeric_cols] = scaler_fold.transform(X_val[numeric_cols])

    # TRAIN MODEL
    y_tr = df_tr['is_sold_well'].values
    clf_fold = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight='balanced')
    clf_fold.fit(X_train, y_tr)

    # PREDICT on validation
    val_probs = clf_fold.predict_proba(X_val)[:, 1]
    oof_probs[val_idx] = val_probs

    fold_auc = roc_auc_score(df_val['is_sold_well'], val_probs) if len(np.unique(df_val['is_sold_well']))>1 else float('nan')
    print(f"Fold {fold+1} AUC: {fold_auc:.4f}")

    # Store fold artifacts
    fold_models.append(clf_fold)
    fold_scalers.append(scaler_fold)
    fold_encoders.append(ohe_fold)
    fold_nn_models.append(nn_fold)
    fold_cat_mean_maps.append((cat_mean_price_map, cat_mean_orig_map))

# Overall OOF AUC on TRAIN
valid_mask = ~np.isnan(oof_probs)
if valid_mask.sum() > 0 and len(np.unique(y_train)) > 1:
    overall_auc = roc_auc_score(y_train[valid_mask], oof_probs[valid_mask])
else:
    overall_auc = float('nan')
print(f"\n=== OVERALL OOF AUC on TRAIN: {overall_auc:.4f} ===")


# ============================================================
# TRAIN FINAL MODEL on df_train_full (for production)
# ============================================================
print("\n" + "=" * 80)
print("TRAINING FINAL MODEL ON FULL TRAIN SET (FOR PRODUCTION)")
print("=" * 80)

# Fit NN on full train embeddings
nn_final = NearestNeighbors(n_neighbors=NN_SIMILAR_K+1, metric='cosine', n_jobs=-1)
nn_final.fit(embs_train)

# Similarity features for full train WITH WEIGHTED AVERAGING
_, train_indices_final = nn_final.kneighbors(embs_train, n_neighbors=NN_SIMILAR_K+1)

s_price_final = np.zeros(len(embs_train))
s_orig_final = np.zeros(len(embs_train))
s_sold_final = np.zeros(len(embs_train))
s_pct_final = np.zeros(len(embs_train))
s_comment_final = np.zeros(len(embs_train))
s_rating_final = np.zeros(len(embs_train))
s_disc_final = np.zeros(len(embs_train))

for i in range(len(embs_train)):
    neigh_idx = train_indices_final[i, 1:NN_SIMILAR_K+1]
    if len(neigh_idx) == 0:
        continue
    neigh = df_train_full.iloc[neigh_idx]
    
    # compute market reference from neighbors
    market_low = neigh['price'].quantile(0.25)
    market_high = neigh['price'].quantile(0.75)
    disc_low = neigh['discount_percent'].quantile(0.25)
    disc_high = neigh['discount_percent'].quantile(0.75)
    
    # compute weights for each neighbor
    weights = []
    for _, r in neigh.iterrows():
        w = compute_weight_for_neighbor(
            price=r['price'],
            discount=r['discount_percent'],
            market_low=market_low,
            market_high=market_high,
            disc_low=disc_low,
            disc_high=disc_high
        )
        weights.append(w)
    weights = np.array(weights)
    
    # weighted averages
    s_price_final[i] = np.average(neigh['price'], weights=weights)
    s_orig_final[i] = np.average(neigh['original_price'], weights=weights)
    s_sold_final[i] = np.average(neigh['sold'], weights=weights)
    s_pct_final[i] = np.average(neigh['is_sold_well'], weights=weights)
    s_comment_final[i] = np.average(neigh['comment_count'], weights=weights)
    s_rating_final[i] = np.average(neigh['rating'], weights=weights)
    s_disc_final[i] = np.average(neigh['discount_percent'], weights=weights)

df_train_full['sim_avg_price'] = s_price_final
df_train_full['sim_avg_original'] = s_orig_final
df_train_full['sim_avg_sold'] = s_sold_final
df_train_full['sim_pct_sold_gt100'] = s_pct_final
df_train_full['sim_comment_avg'] = s_comment_final
df_train_full['sim_rating_avg'] = s_rating_final
df_train_full['sim_avg_discount'] = s_disc_final

# Category mean encoding
cat_mean_price_map_final = df_train_full.groupby('category_group_processed')['price'].mean().to_dict()
cat_mean_orig_map_final = df_train_full.groupby('category_group_processed')['original_price'].mean().to_dict()
global_mean_price_final = df_train_full['price'].mean()
global_mean_orig_final = df_train_full['original_price'].mean()

df_train_full['cat_mean_price'] = df_train_full['category_group_processed'].map(cat_mean_price_map_final).fillna(global_mean_price_final)
df_train_full['cat_mean_original'] = df_train_full['category_group_processed'].map(cat_mean_orig_map_final).fillna(global_mean_orig_final)

# Indicator features
df_train_full['has_comment_data'] = (df_train_full['comment_count'] > 0).astype(float)
df_train_full['has_rating_data'] = (df_train_full['rating'] > 0).astype(float)

# Build features (include sim_avg_discount)
numeric_cols = [
    'price', 'cat_mean_price', 'cat_mean_original',
    'sim_avg_price', 'sim_avg_original', 'sim_avg_sold', 'sim_pct_sold_gt100',
    'comment_count', 'rating', 'has_comment_data', 'has_rating_data', 'sim_avg_discount'
]

# Fit OHE
ohe_final = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
cat_ohe_final = ohe_final.fit_transform(df_train_full[['store_processed', 'category_group_processed']])
cat_ohe_cols = ohe_final.get_feature_names_out(['store_processed', 'category_group_processed']).tolist()

X_cat_final = pd.DataFrame(cat_ohe_final, columns=cat_ohe_cols)
X_num_final = df_train_full[numeric_cols].reset_index(drop=True)
X_final = pd.concat([X_num_final, X_cat_final.reset_index(drop=True)], axis=1).fillna(0)

# Fit Scaler
scaler_final = StandardScaler()
X_final[numeric_cols] = scaler_final.fit_transform(X_final[numeric_cols])

# Train final classifier
y_final = df_train_full['is_sold_well'].values
clf_final = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight='balanced')
clf_final.fit(X_final, y_final)

print("✅ Final model trained on TRAIN set. Artifacts ready:")
print("   - nn_final")
print("   - ohe_final")
print("   - scaler_final")
print("   - clf_final")
print("   - cat_mean_price_map_final")
print("   - cat_mean_orig_map_final")


# ============================================================
# SAVE MODEL ARTIFACTS
# ============================================================
print("\n" + "=" * 80)
print("SAVING MODEL ARTIFACTS")
print("=" * 80)

os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

artifacts = {
    'clf_final': clf_final,
    'nn_final': nn_final,
    'ohe_final': ohe_final,
    'scaler_final': scaler_final,
    'cat_mean_price_map_final': cat_mean_price_map_final,
    'cat_mean_orig_map_final': cat_mean_orig_map_final,
    'df_train_full': df_train_full,
    'embed_model_name': SBERT_MODEL_NAME,  # Save model name, not the model itself
    'top_stores': top_stores,
    'major_categories': major_categories,
    'numeric_cols': numeric_cols,
    'cat_ohe_cols': cat_ohe_cols,
    'X_final_columns': X_final.columns.tolist(),
    'NN_SIMILAR_K': NN_SIMILAR_K,
    'embs_train': embs_train,  # Save training embeddings for similarity search
    'config': {
        'SBERT_MODEL_NAME': SBERT_MODEL_NAME,
        'NN_SIMILAR_K': NN_SIMILAR_K,
        'TOP_STORES': TOP_STORES,
        'RANDOM_STATE': RANDOM_STATE,
        'TEST_SIZE': TEST_SIZE
    }
}

# Save main artifacts
artifact_path = os.path.join(MODEL_SAVE_PATH, 'model_artifacts.pkl')
joblib.dump(artifacts, artifact_path)
print(f"💾 Model artifacts saved to: {artifact_path}")

# Save SBERT model separately (optional - can be reloaded from HuggingFace)
print(f"ℹ️  SBERT model '{SBERT_MODEL_NAME}' will be reloaded from HuggingFace during inference")

# Save metadata
metadata = {
    'train_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'train_size': len(df_train_full),
    'test_size': len(df_test_holdout),
    'oof_auc': overall_auc,
    'n_features': len(X_final.columns),
    'n_categories': len(major_categories),
    'n_stores': len(top_stores)
}

metadata_path = os.path.join(MODEL_SAVE_PATH, 'model_metadata.pkl')
joblib.dump(metadata, metadata_path)
print(f"💾 Model metadata saved to: {metadata_path}")


# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("✅ TRAINING COMPLETE!")
print("=" * 80)
print(f"\n📊 Training Summary:")
print(f"   - Train size: {len(df_train_full)}")
print(f"   - Test size: {len(df_test_holdout)}")
print(f"   - OOF AUC: {overall_auc:.4f}")
print(f"   - Features: {len(X_final.columns)}")
print(f"   - Categories: {len(major_categories)}")
print(f"   - Top stores: {len(top_stores)}")

print(f"\n💾 Models saved to:")
print(f"   - {artifact_path}")
print(f"   - {metadata_path}")

print(f"\n🚀 Next steps:")
print(f"   1. Test inference with: python test_inference.py")
print(f"   2. Update Flask API to use these artifacts")
print(f"   3. Run: cd api && python predict_api.py")
print(f"   4. Run: cd web && npm start")
print(f"   5. Open: http://localhost:3000")
print("=" * 80)


