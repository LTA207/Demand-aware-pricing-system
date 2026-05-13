from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
import math
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
CORS(app)  # Enable CORS for Express.js to call this API

# Global variables for models and artifacts
artifacts = None
embed_model = None
clf_final = None
nn_final = None
ohe_final = None
scaler_final = None
cat_mean_price_map_final = None
cat_mean_orig_map_final = None
df_train_full = None
top_stores = None
major_categories = None
numeric_cols = None
cat_ohe_cols = None
X_final_columns = None
NN_SIMILAR_K = 20
embs_train = None

def load_models():
    """Load trained models and artifacts from disk"""
    global artifacts, embed_model, clf_final, nn_final, ohe_final, scaler_final
    global cat_mean_price_map_final, cat_mean_orig_map_final, df_train_full
    global top_stores, major_categories, numeric_cols, cat_ohe_cols, X_final_columns, NN_SIMILAR_K, embs_train

    try:
        # Load model artifacts
        artifacts_path = './models/model_artifacts.pkl'
        if os.path.exists(artifacts_path):
            print("📦 Loading model artifacts...")
            artifacts = joblib.load(artifacts_path)

            # Extract artifacts
            clf_final = artifacts['clf_final']
            nn_final = artifacts['nn_final']
            ohe_final = artifacts['ohe_final']
            scaler_final = artifacts['scaler_final']
            cat_mean_price_map_final = artifacts['cat_mean_price_map_final']
            cat_mean_orig_map_final = artifacts['cat_mean_orig_map_final']
            df_train_full = artifacts['df_train_full']
            top_stores = artifacts['top_stores']
            major_categories = artifacts['major_categories']
            numeric_cols = artifacts['numeric_cols']
            cat_ohe_cols = artifacts['cat_ohe_cols']
            X_final_columns = artifacts['X_final_columns']
            NN_SIMILAR_K = artifacts['NN_SIMILAR_K']
            embs_train = artifacts.get('embs_train')

            print("✅ Model artifacts loaded successfully")
            print(f"   Categories: {len(major_categories)}")
            print(f"   Top stores: {len(top_stores)}")
            print(f"   Train samples: {len(df_train_full)}")

            # Load SBERT model
            print(f"📥 Loading SBERT model: {artifacts['embed_model_name']}")
            embed_model = SentenceTransformer(artifacts['embed_model_name'])
            print("✅ SBERT model loaded successfully")

        else:
            print(f"⚠️ Model artifacts not found at {artifacts_path}")
            print("   Please run: python train_and_save_model.py")

    except Exception as e:
        print(f"❌ Error loading models: {e}")
        import traceback
        traceback.print_exc()

def get_similar_stats_for_name(name, top_k=10):
    """Get average comment_count, rating, and discount from similar products in TRAIN set"""
    if embed_model is None or nn_final is None or df_train_full is None:
        return 0.0, 4.8, 0.0
    
    try:
        emb_q = embed_model.encode([name], convert_to_numpy=True)
        dists, idxs = nn_final.kneighbors(emb_q, n_neighbors=top_k+1, return_distance=True)
        neigh_idx = idxs[0, 1:top_k+1]
        neigh = df_train_full.iloc[neigh_idx]
        return (
            float(neigh['comment_count'].mean()), 
            float(neigh['rating'].mean()),
            float(neigh.get('discount_percent', pd.Series([0.0])).mean())
        )
    except Exception as e:
        print(f"Error in get_similar_stats_for_name: {e}")
        return 0.0, 4.8, 0.0

def prepare_input_features(name, store_name, category_group, price_input,
                           comment_count=None, rating=None, use_sim_fill_for_missing=True):
    """
    Prepare a single-row feature vector with weighted KNN features.
    - Includes sim_avg_discount feature from TRAIN similars
    - Uses indicator features (has_comment_data, has_rating_data)
    """
    has_comment = 1.0 if comment_count is not None else 0.0
    has_rating = 1.0 if rating is not None else 0.0
    
    # Fill missing comment_count / rating from similar TRAIN products
    if (comment_count is None or rating is None) and use_sim_fill_for_missing:
        c_avg, r_avg, sim_disc = get_similar_stats_for_name(name)
        if comment_count is None:
            comment_count = c_avg if not np.isnan(c_avg) else 0.0
        if rating is None:
            rating = r_avg if not np.isnan(r_avg) else 4.8

    store = store_name if store_name in top_stores else 'OtherStore'
    cat = category_group if category_group in major_categories else 'Other'

    # Get weighted KNN similarity features from TRAIN
    emb_q = embed_model.encode([name], convert_to_numpy=True)
    dists, idxs = nn_final.kneighbors(emb_q, n_neighbors=NN_SIMILAR_K+1, return_distance=True)
    neigh_idx = idxs[0, 1:NN_SIMILAR_K+1]
    neigh = df_train_full.iloc[neigh_idx]
    
    # Compute weighted averages (using same logic as training)
    market_low = neigh['price'].quantile(0.25)
    market_high = neigh['price'].quantile(0.75)
    disc_low = neigh.get('discount_percent', pd.Series([0.0])).quantile(0.25)
    disc_high = neigh.get('discount_percent', pd.Series([0.0])).quantile(0.75)
    
    weights = []
    for _, r in neigh.iterrows():
        w = compute_weight_for_neighbor(
            price=r['price'],
            discount=r.get('discount_percent', 0.0),
            market_low=market_low,
            market_high=market_high,
            disc_low=disc_low,
            disc_high=disc_high
        )
        weights.append(w)
    weights = np.array(weights)
    
    sim_avg_price_q = float(np.average(neigh['price'], weights=weights))
    sim_avg_orig_q = float(np.average(neigh['original_price'], weights=weights))
    sim_avg_sold_q = float(np.average(neigh['sold'], weights=weights))
    sim_pct_sold_q = float(np.average(neigh['is_sold_well'], weights=weights))
    sim_comment_avg_q = float(np.average(neigh['comment_count'], weights=weights))
    sim_rating_avg_q = float(np.average(neigh['rating'], weights=weights))
    sim_avg_disc_q = float(np.average(neigh.get('discount_percent', pd.Series([0.0]*len(neigh))), weights=weights))

    cat_mean_price_q = float(cat_mean_price_map_final.get(cat, df_train_full['price'].mean()))
    cat_mean_orig_q = float(cat_mean_orig_map_final.get(cat, df_train_full['original_price'].mean()))

    num_series = pd.Series({
        'price': float(price_input),
        'cat_mean_price': cat_mean_price_q,
        'cat_mean_original': cat_mean_orig_q,
        'sim_avg_price': sim_avg_price_q,
        'sim_avg_original': sim_avg_orig_q,
        'sim_avg_sold': sim_avg_sold_q,
        'sim_pct_sold_gt100': sim_pct_sold_q,
        'comment_count': float(comment_count),
        'rating': float(rating),
        'has_comment_data': has_comment,
        'has_rating_data': has_rating,
        'sim_avg_discount': sim_avg_disc_q
    })


    cat_row = pd.DataFrame([[store, cat]], columns=['store_processed','category_group_processed'])
    cat_ohe_row = ohe_final.transform(cat_row)
    cat_ohe_row_df = pd.DataFrame(cat_ohe_row, columns=cat_ohe_cols)
    
    row = pd.concat([num_series, cat_ohe_row_df.iloc[0]])
    row_df = row.to_frame().T
    
    # scale numeric with scaler_final fitted on TRAIN
    row_df[numeric_cols] = scaler_final.transform(row_df[numeric_cols])
    row_df = row_df.reindex(columns=X_final_columns, fill_value=0)
    return row_df

def compute_weight_for_neighbor(price, discount, market_low, market_high, disc_low, disc_high):
    """Compute weight for neighbor based on price and discount deviation"""
    if price < market_low:
        dev_p = (market_low - price) / market_low
    elif price > market_high:
        dev_p = (price - market_high) / market_high
    else:
        dev_p = 0
    
    w_price = max(0.3, 1.0 - dev_p * 1.8)
    
    if discount < disc_low:
        dev_d = (disc_low - discount)
    elif discount > disc_high:
        dev_d = (discount - disc_high)
    else:
        dev_d = 0
    
    w_disc = max(0.3, 1.0 - dev_d * 4.0)
    return max(0.15, min(1.0, (w_price + w_disc) / 2))

def predict_prob_sold_gt100(row_df):
    """Predict probability of sold > 100"""
    return float(clf_final.predict_proba(row_df)[:,1][0])

def get_market_price_range_from_similars(name, category_group, top_k=20,
                                         iqr_mult=1.5, lower_q=0.10, upper_q=0.90):
    """Get market price range from similar products in same category"""
    if nn_final is None or df_train_full is None or embed_model is None:
        return None, None, None
    
    try:
        emb_q = embed_model.encode([name], convert_to_numpy=True)
        _, idxs = nn_final.kneighbors(emb_q, n_neighbors=top_k+1, return_distance=True)
        neigh_idx = idxs[0, 1:top_k+1]
        
        sim_df = df_train_full.iloc[neigh_idx].copy()
        sim_df = sim_df[sim_df["category_group_processed"] == category_group]
        
        if len(sim_df) == 0:
            return None, None, sim_df
        
        prices = sim_df['price'].astype(float)
        
        if len(prices) < 3:
            med = float(prices.median()) if len(prices)>0 else None
            return (med*0.8 if med else 10000,
                    med*1.2 if med else 15000,
                    sim_df)
        
        q1 = prices.quantile(0.25)
        q3 = prices.quantile(0.75)
        iqr = q3 - q1
        upper_cut = q3 + iqr_mult * iqr
        lower_cut = max(q1 - iqr_mult * iqr, 0)
        
        filtered = sim_df[(sim_df['price'] >= lower_cut) & (sim_df['price'] <= upper_cut)].copy()
        if len(filtered) == 0:
            filtered = sim_df.copy()
        
        market_low = float(filtered['price'].quantile(lower_q))
        market_high = float(filtered['price'].quantile(upper_q))
        
        if np.isclose(market_low, market_high):
            median = float(filtered['price'].median())
            market_low = max(10000, median * 0.9)
            market_high = median * 1.1
        
        return market_low, market_high, filtered.reset_index(drop=True)
    except Exception as e:
        print(f"Error in get_market_price_range_from_similars: {e}")
        return None, None, None

def get_market_discount_range_from_similars(filtered_sim_df, lower_q=0.10, upper_q=0.90, iqr_mult=1.5):
    """Get market discount range from similar products"""
    if filtered_sim_df is None or len(filtered_sim_df)==0:
        return 0.0, 0.0, filtered_sim_df

    discs = filtered_sim_df.get('discount_percent', pd.Series([0.0])).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(discs) < 3:
        med = float(discs.median()) if len(discs)>0 else 0.0
        return max(0.0, med*0.5), med*1.5 if med>0 else 0.3, filtered_sim_df

    q1 = discs.quantile(0.25)
    q3 = discs.quantile(0.75)
    iqr = q3 - q1
    lower_cut = max(q1 - iqr_mult * iqr, 0)
    upper_cut = q3 + iqr_mult * iqr
    filtered = discs[(discs >= lower_cut) & (discs <= upper_cut)]
    if len(filtered)==0:
        filtered = discs

    disc_low = float(filtered.quantile(lower_q))
    disc_high = float(filtered.quantile(upper_q))
    disc_low = max(0.0, disc_low)
    disc_high = max(disc_low, disc_high)
    return disc_low, disc_high, filtered_sim_df

def get_market_original_price_range_from_similars(filtered_sim_df, lower_q=0.10, upper_q=0.90, iqr_mult=1.5):
    """
    Tính khoảng giá gốc (original_price) thị trường từ sản phẩm tương tự
    Dùng để so sánh với original_price của user để xác định outlier
    """
    if filtered_sim_df is None or len(filtered_sim_df) == 0:
        return None, None, None
    
    orig_prices = filtered_sim_df['original_price'].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(orig_prices) < 3:
        med = float(orig_prices.median()) if len(orig_prices) > 0 else None
        if med is None:
            return None, None, None
        return med * 0.8, med * 1.2, med
    
    # Lọc outlier bằng IQR
    q1 = orig_prices.quantile(0.25)
    q3 = orig_prices.quantile(0.75)
    iqr = q3 - q1
    lower_cut = max(q1 - iqr_mult * iqr, 0)
    upper_cut = q3 + iqr_mult * iqr
    filtered = orig_prices[(orig_prices >= lower_cut) & (orig_prices <= upper_cut)]
    if len(filtered) == 0:
        filtered = orig_prices
    
    market_orig_low = float(filtered.quantile(lower_q))
    market_orig_high = float(filtered.quantile(upper_q))
    market_orig_median = float(filtered.median())
    
    if np.isclose(market_orig_low, market_orig_high):
        market_orig_low = max(10000, market_orig_median * 0.9)
        market_orig_high = market_orig_median * 1.1
    
    return market_orig_low, market_orig_high, market_orig_median

# ============================================================
# TRUST SCORE HELPERS (from Price_opt_with_review_penalty.py)
# ============================================================
def compute_comment_factor(comment_count):
    """Log scaled; saturates around ~100 comments"""
    return float(min(1.0, math.log1p(max(0.0, comment_count)) / 4.5))

def compute_rating_factor(rating, comment_count):
    """Rating factor - Chỉ chuẩn hóa, KHÔNG phạt ở đây
    Logic phạt được xử lý tập trung trong compute_review_trust để tránh phạt 2 lần"""
    r = float(max(0.0, min(5.0, rating))) / 5.0
    return r

def compute_review_trust(comment_count, rating, sim_comment_avg, sim_rating_avg, is_from_sim=False):
    """
    CẤU TRÚC MỚI: Bắt đầu từ 1.0, PHẠT trước theo rule, THƯỞNG lại
    
    RATING - Quyết định mức độ phạt/thưởng:
    - Rating cao (≥4.5): THƯỞNG
    - Rating trung bình (3.5-4.4): GIỮ NGUYÊN hoặc phạt nhẹ
    - Rating thấp (<3.5): PHẠT NẶNG
    
    COMMENT - Quyết định độ mạnh của phạt/thưởng:
    - Rating CAO: Comment nhiều → Thưởng mạnh (nhiều người xác nhận tốt)
    - Rating THẤP: Comment nhiều → Phạt NẶNG (nhiều người xác nhận tệ)
    - Rating TB: Comment ít → Phạt (không đủ tin cậy)
    """
    # Xác định giá trị comment và rating để dùng
    if is_from_sim or (comment_count is None and rating is None):
        cc = sim_comment_avg
        rt = sim_rating_avg
        is_using_sim = True
    else:
        cc = comment_count if comment_count is not None else 0
        rt = rating if rating is not None else 0.0
        is_using_sim = False
    
    # BẮT ĐẦU TỪ 1.0
    trust_review = 1.0
    
    # Phân loại rating
    is_high_rating = rt >= 4.5
    is_medium_rating = 3.5 <= rt < 4.5
    is_low_rating = rt < 3.5
    
    # Phân loại comment
    is_high_comment = cc >= 50
    is_medium_comment = 20 <= cc < 50
    is_low_comment = cc < 20
    
    # BƯỚC 1: PHẠT/THƯỞNG theo ma trận
    if is_high_rating:
        # Rating cao → THƯỞNG
        penalty = 0.0
        if is_high_comment:
            reward = 0.15  # Thưởng 15%
        elif is_medium_comment:
            reward = 0.10  # Thưởng 10%
        else:  # low comment
            reward = 0.05  # Thưởng 5%
            
    elif is_medium_rating:
        # Rating TB → Phạt nhẹ hoặc giữ nguyên
        reward = 0.0
        if is_high_comment:
            penalty = 0.0  # Giữ nguyên
        elif is_medium_comment:
            penalty = 0.05  # Phạt 5%
        else:  # low comment
            penalty = 0.10  # Phạt 10%
            
    else:  # low rating
        # Rating thấp → PHẠT NẶNG
        reward = 0.0
        if is_high_comment:
            penalty = 0.50  # Phạt 50% - NẶNG NHẤT (nhiều người xác nhận tệ)
        elif is_medium_comment:
            penalty = 0.40  # Phạt 40%
        else:  # low comment
            penalty = 0.30  # Phạt 30% - NHẸ HƠN (ít người đánh giá)
    
    # BƯỚC 2: Áp dụng phạt/thưởng
    if is_high_rating:
        trust_review = trust_review * (1.0 + reward)
    else:
        trust_review = trust_review * (1.0 - penalty)
    
    # BƯỚC 3: Phạt thêm nếu dùng sim data (không chắc chắn)
    if is_using_sim:
        trust_review = trust_review * 0.85  # Phạt 15% vì dùng ước lượng
    
    # Đảm bảo trong khoảng hợp lý
    trust_review = max(0.1, min(1.2, trust_review))
    return float(trust_review)

def compute_price_trust(user_price, market_median):
    """
    CẤU TRÚC MỚI: Bắt đầu từ 1.0, phạt nếu giá lệch khỏi market median
    """
    if user_price is None or user_price <= 0:
        return 0.3
    
    # BẮT ĐẦU TỪ 1.0
    trust_price = 1.0
    
    # Tính độ lệch (log-space để xử lý tỷ lệ)
    dev = abs(math.log((user_price + 1e-9) / (market_median + 1e-9)))
    
    # PHẠT dựa trên độ lệch
    penalty = 1.0 - math.exp(-dev)  # penalty ∈ [0, 1)
    trust_price = trust_price * (1.0 - penalty * 0.9)  # Phạt tối đa 90%
    
    return float(max(0.1, min(1.0, trust_price)))

def compute_discount_trust(discount_user, disc_low, disc_high):
    """
    CẤU TRÚC MỚI: Bắt đầu từ 1.0, phạt nếu discount lệch khỏi market range
    """
    if discount_user is None:
        return 0.6
    
    # BẮT ĐẦU TỪ 1.0
    trust_discount = 1.0
    
    # Kiểm tra trong range hay không
    if discount_user >= disc_low and discount_user <= disc_high:
        # Trong range → KHÔNG PHẠT, có thể thưởng nhẹ nếu gần median
        median_disc = (disc_low + disc_high) / 2.0
        closeness = 1.0 - abs(discount_user - median_disc) / ((disc_high - disc_low) / 2.0 + 1e-9)
        reward = closeness * 0.05  # Thưởng tối đa 5% nếu đúng median
        trust_discount = trust_discount * (1.0 + reward)
    else:
        # Ngoài range → PHẠT dựa trên khoảng cách
        if discount_user < disc_low:
            dist = disc_low - discount_user
        else:
            dist = discount_user - disc_high
        
        # Phạt theo khoảng cách
        penalty = min(0.9, dist * 3.0)  # Phạt tối đa 90%
        trust_discount = trust_discount * (1.0 - penalty)
    
    return float(max(0.1, min(1.05, trust_discount)))

def compute_store_trust(store_name):
    """
    CẤU TRÚC MỚI: Bắt đầu từ 1.0, phạt nếu không phải top store
    """
    # BẮT ĐẦU TỪ 1.0
    trust_store = 1.0
    
    if store_name in top_stores:
        # Top store → KHÔNG PHẠT, có thể thưởng nhẹ
        reward = 0.05  # Thưởng 5%
        trust_store = trust_store * (1.0 + reward)
    else:
        # Smaller store → PHẠT nhẹ
        penalty = 0.25  # Phạt 25%
        trust_store = trust_store * (1.0 - penalty)
    
    return float(max(0.5, min(1.1, trust_store)))

def compute_neighbor_consistency(neigh_prices):
    """
    CẤU TRÚC MỚI: Bắt đầu từ 1.0, phạt nếu giá không nhất quán (IQR lớn)
    """
    if len(neigh_prices) < 3:
        return 0.7  # Ít data → phạt nhẹ
    
    # BẮT ĐẦU TỪ 1.0
    trust_consistency = 1.0
    
    # Tính IQR để đo độ phân tán
    q1 = np.quantile(neigh_prices, 0.25)
    q3 = np.quantile(neigh_prices, 0.75)
    iqr = max(1e-9, q3 - q1)
    median = np.median(neigh_prices)
    
    # Tính tỷ lệ phân tán
    dispersion_ratio = iqr / (median + 1e-9)
    
    # PHẠT nếu phân tán cao
    penalty = min(0.8, dispersion_ratio)  # Phạt tối đa 80%
    trust_consistency = trust_consistency * (1.0 - penalty)
    
    return float(max(0.2, min(1.0, trust_consistency)))

def aggregate_trust(tr_review, price_tr, disc_tr, store_tr, neigh_consistency, weights=None):
    """Aggregate trust scores with balanced weights"""
    if weights is None:
        weights = {
            'review': 0.35,
            'price': 0.25,
            'discount': 0.15,
            'store': 0.15,
            'neigh': 0.10
        }
    TRUST = (weights['review'] * tr_review +
             weights['price'] * price_tr +
             weights['discount'] * disc_tr +
             weights['store'] * store_tr +
             weights['neigh'] * neigh_consistency)
    TRUST = float(max(0.05, min(1.25, TRUST)))
    return TRUST

def intersect_intervals(a_low, a_high, b_low, b_high):
    """Helper function to intersect two intervals"""
    lo = max(a_low, b_low)
    hi = min(a_high, b_high)
    if lo > hi:
        return None, None
    return lo, hi

# ============================================================
# RECOMMEND PRICE FUNCTION (from Price_opt_with_review_penalty.py)
# ============================================================
def recommend_price(original_price, name, store_name, category_group, price_to_test,
                    user_comment_count=None, user_rating=None,
                    price_grid_steps=40, market_top_k=20,
                    outlier_ratio_threshold=3.0, margin_discount=0.1,
                    min_trust_factor=0.20, strategy='balanced'):
    """
    Full price optimization with Trust Score Balanced
    Returns comprehensive recommendation with market ranges and trust scores
    """
    # 1) Get market info from TRAIN similars
    market_low, market_high, filtered_sim = get_market_price_range_from_similars(
        name=name, category_group=category_group, top_k=market_top_k
    )
    
    if filtered_sim is None or len(filtered_sim) == 0:
        emb_q = embed_model.encode([name], convert_to_numpy=True)
        _, idxs = nn_final.kneighbors(emb_q, n_neighbors=market_top_k+1, return_distance=True)
        neigh_idx = idxs[0, 1:market_top_k+1]
        filtered_sim = df_train_full.iloc[neigh_idx].copy()

    disc_low, disc_high, _ = get_market_discount_range_from_similars(filtered_sim)
    
    # Get market original price range for outlier detection
    market_orig_low, market_orig_high, market_orig_median = get_market_original_price_range_from_similars(filtered_sim)

    # Safe defaults
    if market_low is None or market_high is None:
        market_low = max(10000.0, original_price * 0.6)
        market_high = original_price

    market_median = (market_low + market_high) / 2.0
    
    # Safe defaults for original price range
    if market_orig_median is None:
        market_orig_median = original_price
        market_orig_low = original_price * 0.7
        market_orig_high = original_price * 1.3

    # 2) Xử lý user price từ price_to_test
    if price_to_test is not None and price_to_test > 0:
        user_discount_percent = (original_price - price_to_test) / original_price
        user_price = price_to_test
    else:
        user_discount_percent = 0.0
        user_price = original_price

    # 3) KIỂM TRA OUTLIER - Dùng ORIGINAL PRICE so với MARKET ORIGINAL PRICE MEDIAN
    outlier_flag = False
    outlier_severity = 'none'  # 'none', 'light', 'heavy'
    
    ratio_orig = original_price / (market_orig_median + 1e-9)
    ratio_orig_inv = (market_orig_median + 1e-9) / original_price
    
    if ratio_orig > 3.0 or ratio_orig_inv > 3.0:
        # OUTLIER NẶNG: Gấp >3 lần
        outlier_flag = True
        outlier_severity = 'heavy'
    elif ratio_orig > 1.5 or ratio_orig_inv > 1.5:
        # OUTLIER NHẸ: Gấp 1.5-3 lần
        outlier_flag = True
        outlier_severity = 'light'

    # 4) Compute discount-driven range
    disc_price_low = original_price * max(0.0, (1.0 - disc_high))
    disc_price_high = original_price * max(0.0, (1.0 - disc_low))
    if disc_price_low > disc_price_high:
        disc_price_low, disc_price_high = disc_price_high, disc_price_low

    # 5) XÂY DỰNG CANDIDATE PRICE RANGE dựa trên outlier severity VÀ strategy
    print(f"\n🎯 BASE RANGE CALCULATION (outlier_severity={outlier_severity}):")
    
    if outlier_severity == 'heavy':
        # OUTLIER NẶNG → Không tin market price range, ưu tiên discount range
        print(f"   Using DISCOUNT RANGE (market price not trusted)")
        base_low = max(1000.0, disc_price_low * 0.8)
        base_high = max(base_low + 1.0, disc_price_high * 1.2)
        print(f"   Base = discount_range * (0.8 - 1.2)")
        
    elif outlier_severity == 'light':
        # OUTLIER NHẸ → Kết hợp market và discount range với ưu tiên discount
        print(f"   Combining MARKET and DISCOUNT ranges (expanded market by 30%)")
        expanded_market_low = market_low * 0.7
        expanded_market_high = market_high * 1.3
        print(f"   Expanded market: {expanded_market_low:,.0f} - {expanded_market_high:,.0f}")
        print(f"   Discount-based: {disc_price_low:,.0f} - {disc_price_high:,.0f}")
        base_low, base_high = intersect_intervals(expanded_market_low, expanded_market_high, 
                                                   disc_price_low, disc_price_high)
        if base_low is None:
            print(f"   No intersection → using DISCOUNT range")
            base_low = max(1000.0, disc_price_low)
            base_high = max(base_low + 1.0, disc_price_high)
        else:
            print(f"   Using INTERSECTION")
            base_low = max(1000.0, base_low)
            base_high = max(base_low + 1.0, base_high)
            
    else:
        # KHÔNG OUTLIER → Dùng giao của market và discount range
        print(f"   Using INTERSECTION of market and discount ranges")
        print(f"   Market: {market_low:,.0f} - {market_high:,.0f}")
        print(f"   Discount-based: {disc_price_low:,.0f} - {disc_price_high:,.0f}")
        base_low, base_high = intersect_intervals(market_low, market_high, disc_price_low, disc_price_high)
        if base_low is None:
            print(f"   No intersection → softening by 10%")
            softened_low = max(1000.0, disc_price_low * 0.9)
            softened_high = disc_price_high * 1.1
            base_low, base_high = intersect_intervals(market_low, market_high, softened_low, softened_high)
            if base_low is None:
                print(f"   Still no intersection → using MARKET range")
                base_low, base_high = market_low, market_high
            else:
                print(f"   Using SOFTENED intersection")

    base_low = max(1000.0, base_low)
    base_high = max(base_low + 1.0, base_high)
    print(f"   Base range: {base_low:,.0f} - {base_high:,.0f} VNĐ")
    
    # MỞ RỘNG RANGE THEO STRATEGY - ÁP DỤNG CHO TẤT CẢ TRƯỜNG HỢP
    print(f"\n🎯 STRATEGY EXPANSION ({strategy.upper()}):")
    if strategy == 'aggressive':
        # AGGRESSIVE: Mở rộng NHIỀU về phía LOW (giá thấp để tăng tỷ lệ bán)
        print(f"   Expanding toward LOW: -30% low / -20% high")
        cand_low = max(1000.0, base_low * 0.70)
        cand_high = max(cand_low + 1.0, base_high * 0.80)
    elif strategy == 'conservative':
        # CONSERVATIVE: Mở rộng NHIỀU về phía HIGH (giá cao để tăng doanh thu)
        print(f"   Expanding toward HIGH: +20% low / +30% high")
        cand_low = max(1000.0, base_low * 1.20)
        cand_high = max(cand_low + 1.0, base_high * 1.30)
    else:
        # BALANCED: Mở rộng CÂN ĐỐI cả 2 phía
        print(f"   Balanced expansion: -25% low / +25% high")
        cand_low = max(1000.0, base_low * 0.75)
        cand_high = max(cand_low + 1.0, base_high * 1.25)
    print(f"   Final candidate range: {cand_low:,.0f} - {cand_high:,.0f} VNĐ")

    # Duyệt tất cả giá trị với bước nhảy 5,000 VNĐ như notebook
    candidate_prices = np.arange(cand_low, cand_high + 5000, 5000)
    print(f"\n   📊 Candidate price range ({strategy.upper()}):")
    print(f"      From: {cand_low:,.0f} VNĐ")
    print(f"      To: {cand_high:,.0f} VNĐ")
    print(f"      Total candidates: {len(candidate_prices):,} giá trị")

    # 5) Baseline prob for user input price
    fv_input = prepare_input_features(name, store_name, category_group, user_price,
                                      comment_count=user_comment_count, rating=user_rating,
                                      use_sim_fill_for_missing=True)
    prob_input = predict_prob_sold_gt100(fv_input)

    # 6) Compute user-level trust
    emb_q = embed_model.encode([name], convert_to_numpy=True)
    _, idxs = nn_final.kneighbors(emb_q, n_neighbors=NN_SIMILAR_K+1, return_distance=True)
    neigh_idx = idxs[0, 1:NN_SIMILAR_K+1]
    neigh = df_train_full.iloc[neigh_idx]
    neigh_prices = neigh['price'].values if len(neigh) > 0 else np.array([market_median])
    sim_comment_avg = float(neigh['comment_count'].mean()) if len(neigh)>0 else 0.0
    sim_rating_avg = float(neigh['rating'].mean()) if len(neigh)>0 else 4.8

    is_from_sim = (user_comment_count is None and user_rating is None)
    tr_review = compute_review_trust(user_comment_count, user_rating,
                                     sim_comment_avg, sim_rating_avg, is_from_sim=is_from_sim)

    price_tr = compute_price_trust(user_price, market_median) if user_price is not None else 0.4

    discount_user = None
    if user_price is not None and user_price > 0:
        discount_user = max(0.0, (original_price - user_price) / (original_price + 1e-9))
    disc_tr = compute_discount_trust(discount_user, disc_low, disc_high)

    store_tr = compute_store_trust(store_name)
    neigh_cons = compute_neighbor_consistency(neigh_prices)

    trust_user = aggregate_trust(tr_review, price_tr, disc_tr, store_tr, neigh_cons)

    prob_input_trusted = prob_input * (0.5 + 0.5 * trust_user)
    
    # ÁP DỤNG OUTLIER PENALTY CHO PRICE_TO_TEST - PHẠT THEO DISCOUNT DEVIATION
    if user_price is not None and user_price > 0:
        user_discount = (original_price - user_price) / original_price
        median_discount = (disc_low + disc_high) / 2.0
        
        # PHÂN BIỆT: Trong range vs Ngoài range
        if user_discount < disc_low:
            # NGOÀI RANGE (Thấp hơn disc_low) → PHẠT NẶNG HƠN
            deviation = disc_low - user_discount
            
            if outlier_severity == 'heavy':
                if deviation <= 0.10:
                    outlier_penalty = max(0.70, 1.0 - deviation * 3.0)
                elif deviation <= 0.20:
                    outlier_penalty = max(0.50, 0.70 - (deviation - 0.10) * 2.0)
                else:
                    outlier_penalty = max(0.10, 0.50 * math.exp(-(deviation - 0.20) * 4.5))
            elif outlier_severity == 'light':
                if deviation <= 0.15:
                    outlier_penalty = max(0.85, 1.0 - deviation * 1.0)
                elif deviation <= 0.30:
                    outlier_penalty = max(0.70, 0.85 - (deviation - 0.15) * 1.0)
                else:
                    outlier_penalty = max(0.40, 0.70 * math.exp(-(deviation - 0.30) * 2.5))
            else:
                outlier_penalty = 1.0
        
        elif user_discount > disc_high:
            # NGOÀI RANGE (Cao hơn disc_high) → PHẠT NẶNG HƠN
            deviation = user_discount - disc_high
            
            if outlier_severity == 'heavy':
                if deviation <= 0.10:
                    outlier_penalty = max(0.70, 1.0 - deviation * 3.0)
                elif deviation <= 0.20:
                    outlier_penalty = max(0.50, 0.70 - (deviation - 0.10) * 2.0)
                else:
                    outlier_penalty = max(0.10, 0.50 * math.exp(-(deviation - 0.20) * 4.5))
            elif outlier_severity == 'light':
                if deviation <= 0.15:
                    outlier_penalty = max(0.85, 1.0 - deviation * 1.0)
                elif deviation <= 0.30:
                    outlier_penalty = max(0.70, 0.85 - (deviation - 0.15) * 1.0)
                else:
                    outlier_penalty = max(0.40, 0.70 * math.exp(-(deviation - 0.30) * 2.5))
            else:
                outlier_penalty = 1.0
        
        else:
            # TRONG RANGE [disc_low, disc_high] → PHẠT NHẸ theo median
            discount_deviation = abs(user_discount - median_discount)
            
            if outlier_severity == 'heavy':
                if discount_deviation <= 0.10:
                    outlier_penalty = max(0.95, 1.0 - discount_deviation * 0.5)
                elif discount_deviation <= 0.20:
                    outlier_penalty = max(0.85, 1.0 - (discount_deviation - 0.10) * 1.5 - 0.05)
                elif discount_deviation <= 0.30:
                    outlier_penalty = max(0.75, 1.0 - (discount_deviation - 0.20) * 0.5 - 0.15)
                else:
                    excess = discount_deviation - 0.30
                    outlier_penalty = max(0.10, 0.75 * math.exp(-excess * 4.5))
            elif outlier_severity == 'light':
                if discount_deviation <= 0.15:
                    outlier_penalty = max(0.97, 1.0 - discount_deviation * 0.2)
                elif discount_deviation <= 0.30:
                    outlier_penalty = max(0.90, 0.97 - (discount_deviation - 0.15) * 0.5)
                elif discount_deviation <= 0.50:
                    outlier_penalty = max(0.80, 0.90 - (discount_deviation - 0.30) * 0.5)
                else:
                    excess = discount_deviation - 0.50
                    outlier_penalty = max(0.50, 0.80 * math.exp(-excess * 2.0))
            else:
                outlier_penalty = 1.0
    else:
        # Fallback
        if outlier_severity == 'heavy':
            outlier_penalty = 0.7
        elif outlier_severity == 'light':
            outlier_penalty = 0.85
        else:
            outlier_penalty = 1.0
    
    prob_input_trusted *= outlier_penalty
    prob_input_trusted = float(max(0.01, min(0.999, prob_input_trusted)))
    
    print(f"\n   📊 Baseline (price_to_test = {user_price:,.0f} VNĐ):")
    print(f"      prob_input (raw): {prob_input:.4f}")
    print(f"      prob_input_trusted (after trust): {prob_input_trusted:.4f}")
    print(f"      trust_user: {trust_user:.4f}")

    # 7) Evaluate candidate prices
    valid_candidates = []
    median_discount = (disc_low + disc_high) / 2.0
    
    # Hệ số phạt/thưởng theo outlier severity
    if outlier_severity == 'heavy':
        penalty_multiplier = 1.5
        reward_multiplier = 0.7
    elif outlier_severity == 'light':
        penalty_multiplier = 1.2
        reward_multiplier = 0.85
    else:
        penalty_multiplier = 1.0
        reward_multiplier = 1.0
    
    # Log first 3 and last 3 prices being evaluated
    log_prices = list(candidate_prices[:3]) + list(candidate_prices[-3:])
    
    for idx, p in enumerate(candidate_prices):
        discount_p = max(0.0, (original_price - p) / (original_price + 1e-9))
        
        # Log sample evaluations
        if p in log_prices:
            print(f"\n   🔍 Evaluating price {p:,.0f} VNĐ (discount={discount_p:.1%})...")

        fv = prepare_input_features(name, store_name, category_group, float(p),
                                    comment_count=user_comment_count, rating=user_rating,
                                    use_sim_fill_for_missing=True)
        prob = predict_prob_sold_gt100(fv)

        price_tr_cand = compute_price_trust(p, market_median)
        discount_tr_cand = compute_discount_trust(discount_p, disc_low, disc_high)
        tr_cand = aggregate_trust(tr_review, price_tr_cand, discount_tr_cand, store_tr, neigh_cons)
        
        if p in log_prices:
            print(f"      Raw prob: {prob:.4f}, Trust: {tr_cand:.4f}")

        # New probability formula with market fit and review rewards
        prob_component_1_2 = 0.60 * prob + 0.25 * tr_cand * prob
        
        # Market fit reward
        market_fit_reward = 0.0
        if p >= market_low and p <= market_high:
            market_fit_reward += 0.5
            if discount_p >= disc_low and discount_p <= disc_high:
                market_fit_reward += 0.5
        
        # Review reward
        review_reward = 0.0
        if user_comment_count is not None and user_comment_count > 0:
            if user_comment_count >= 100:
                review_reward += 0.3
            elif user_comment_count >= 30:
                review_reward += 0.2
            elif user_comment_count >= 10:
                review_reward += 0.15
            else:
                review_reward += 0.05
        
        if user_rating is not None and user_rating > 0:
            if user_rating >= 4.8:
                review_reward += 0.7
            elif user_rating >= 4.6:
                review_reward += 0.5
            elif user_rating >= 4.3:
                review_reward += 0.3
            elif user_rating >= 4.0:
                review_reward += 0.15
            else:
                review_reward += 0.05
        
        prob_scaled = (
            prob_component_1_2 +
            0.10 * market_fit_reward +
            0.05 * review_reward
        )
        prob_scaled = max(0.0, min(0.999, prob_scaled))
        
        # Outlier penalty on candidate price
        if outlier_severity == 'heavy':
            discount_deviation = abs(discount_p - median_discount)
            if discount_deviation <= 0.10:
                penalty = max(0.95, 1.0 - discount_deviation * 0.5)
            elif discount_deviation <= 0.20:
                penalty = max(0.85, 1.0 - (discount_deviation - 0.10) * 1.5 - 0.05)
            elif discount_deviation <= 0.30:
                penalty = max(0.75, 1.0 - (discount_deviation - 0.20) * 0.5 - 0.15)
            else:
                excess = discount_deviation - 0.30
                penalty = max(0.10, 0.75 * math.exp(-excess * 4.5))
            prob_scaled *= penalty
        elif outlier_severity == 'light':
            discount_deviation = abs(discount_p - median_discount)
            if discount_deviation <= 0.15:
                penalty = max(0.97, 1.0 - discount_deviation * 0.2)
            elif discount_deviation <= 0.30:
                penalty = max(0.90, 0.97 - (discount_deviation - 0.15) * 0.5)
            elif discount_deviation <= 0.50:
                penalty = max(0.80, 0.90 - (discount_deviation - 0.30) * 0.5)
            else:
                excess = discount_deviation - 0.50
                penalty = max(0.50, 0.80 * math.exp(-excess * 2.0))
            prob_scaled *= penalty
        
        # Calculate metrics
        profit = p - original_price
        profit_margin = profit / (original_price + 1e-9)
        expected_revenue = prob_scaled * p
        expected_profit = prob_scaled * profit
        
        # Strategy-specific penalties
        profit_penalty = 1.0
        prob_penalty = 1.0
        actual_discount = (original_price - p) / original_price
        range_width = disc_high - disc_low
        
        if strategy == 'conservative':
            # CONSERVATIVE: Tối đa DOANH THU (prob × price)
            if actual_discount < disc_low or actual_discount > disc_high:
                # Ngoài range → phạt nặng
                if actual_discount < disc_low:
                    deviation = disc_low - actual_discount
                else:
                    deviation = actual_discount - disc_high
                
                if deviation <= 0.10:
                    base_penalty = max(0.70, 1.0 - deviation * 3.0)
                elif deviation <= 0.20:
                    base_penalty = max(0.50, 0.70 - (deviation - 0.10) * 2.0)
                else:
                    base_penalty = max(0.20, 0.50 * math.exp(-(deviation - 0.20) * 3.0))
                
                penalty_strength = 1.0 - base_penalty
                penalty_strength *= penalty_multiplier
                profit_penalty = max(0.10, 1.0 - penalty_strength)
                prob_penalty = 1.0
            
            elif actual_discount >= disc_low and actual_discount <= median_discount:
                # Vùng thưởng: [disc_low, median] - giá cao
                position = (actual_discount - disc_low) / (median_discount - disc_low + 1e-9)
                position = max(0.0, min(1.0, position))
                base_profit_reward = 0.30 * (1.0 - position)
                profit_penalty = min(1.30, 1.0 + base_profit_reward * reward_multiplier)
                prob_penalty = 1.0
            
            else:
                # Vùng phạt: (median, disc_high] - giá thấp
                position = (actual_discount - median_discount) / (disc_high - median_discount + 1e-9)
                position = max(0.0, min(1.0, position))
                base_profit_penalty = 0.05 + 0.45 * position
                profit_penalty = max(0.50, 1.0 - base_profit_penalty * penalty_multiplier)
                prob_penalty = 1.0
        
        elif strategy == 'aggressive':
            # AGGRESSIVE: Tối đa TỶ LỆ BÁN (prob)
            if actual_discount < disc_low or actual_discount > disc_high:
                # Ngoài range → phạt nặng
                if actual_discount < disc_low:
                    deviation = disc_low - actual_discount
                else:
                    deviation = actual_discount - disc_high
                
                if deviation <= 0.10:
                    base_penalty = max(0.70, 1.0 - deviation * 3.0)
                elif deviation <= 0.20:
                    base_penalty = max(0.50, 0.70 - (deviation - 0.10) * 2.0)
                else:
                    base_penalty = max(0.20, 0.50 * math.exp(-(deviation - 0.20) * 3.0))
                
                penalty_strength = 1.0 - base_penalty
                penalty_strength *= penalty_multiplier
                prob_penalty = max(0.10, 1.0 - penalty_strength)
                profit_penalty = 1.0
            
            elif actual_discount >= median_discount and actual_discount <= disc_high:
                # Vùng thưởng: [median, disc_high] - giảm nhiều
                position = (actual_discount - median_discount) / (disc_high - median_discount + 1e-9)
                position = max(0.0, min(1.0, position))
                base_prob_reward = 0.40 * position
                prob_penalty = min(1.40, 1.0 + base_prob_reward * reward_multiplier)
                profit_penalty = 1.0
            
            else:
                # Vùng phạt: [disc_low, median) - giảm ít
                position = (actual_discount - disc_low) / (median_discount - disc_low + 1e-9)
                position = max(0.0, min(1.0, position))
                base_prob_penalty = 0.40 * (1.0 - position)
                prob_penalty = max(0.60, 1.0 - base_prob_penalty * penalty_multiplier)
                profit_penalty = 1.0
        
        elif strategy == 'balanced':
            # BALANCED: Cân bằng TỶ LỆ BÁN và DOANH THU
            distance_to_median = abs(actual_discount - median_discount)
            
            if actual_discount >= disc_low and actual_discount <= disc_high:
                # Trong range
                normalized_distance = distance_to_median / (range_width / 2.0 + 1e-9)
                normalized_distance = max(0.0, min(1.0, normalized_distance))
                
                if normalized_distance <= 0.3:
                    base_reward = 0.25 * (1.0 - normalized_distance / 0.3)
                elif normalized_distance <= 0.6:
                    base_reward = 0.15 * (1.0 - (normalized_distance - 0.3) / 0.3)
                else:
                    base_penalty = 0.15 * (normalized_distance - 0.6) / 0.4
                    base_reward = -base_penalty
                
                adjusted_reward = base_reward * reward_multiplier if base_reward > 0 else base_reward * penalty_multiplier
                prob_penalty = max(0.80, min(1.25, 1.0 + adjusted_reward))
                profit_penalty = max(0.80, min(1.25, 1.0 + adjusted_reward))
            
            else:
                # Ngoài range → phạt nặng
                if actual_discount < disc_low:
                    deviation = disc_low - actual_discount
                else:
                    deviation = actual_discount - disc_high
                
                if deviation <= 0.10:
                    base_penalty = max(0.70, 1.0 - deviation * 3.0)
                elif deviation <= 0.20:
                    base_penalty = max(0.50, 0.70 - (deviation - 0.10) * 2.0)
                else:
                    base_penalty = max(0.30, 0.50 * math.exp(-(deviation - 0.20) * 2.5))
                
                penalty_strength = 1.0 - base_penalty
                penalty_strength *= penalty_multiplier
                final_penalty = max(0.20, 1.0 - penalty_strength)
                prob_penalty = final_penalty
                profit_penalty = final_penalty
        
        # Apply penalties
        final_profit = profit * profit_penalty
        final_prob_scaled = prob_scaled * prob_penalty
        final_prob_scaled = min(0.999, final_prob_scaled)
        final_expected_revenue = final_prob_scaled * p
        final_expected_profit = final_prob_scaled * final_profit
        
        # Log final values for sample prices
        if p in log_prices:
            print(f"      Penalty - Prob: {prob_penalty:.4f}, Profit: {profit_penalty:.4f}")
            print(f"      Final - Prob: {final_prob_scaled:.4f}, Revenue: {final_expected_revenue:,.0f}, Margin: {profit_margin:.2%}")
        
        # Ràng buộc tỷ lệ bán theo strategy
        if strategy == 'balanced':
            if final_prob_scaled < prob_input_trusted:
                if p in log_prices:
                    print(f"      ❌ SKIP: final_prob < baseline ({final_prob_scaled:.4f} < {prob_input_trusted:.4f})")
                continue
        
        if p in log_prices:
            print(f"      ✅ ADDED to valid_candidates")

        valid_candidates.append((
            float(p), prob, float(final_prob_scaled), final_expected_revenue, 
            discount_p, tr_cand, float(final_profit), float(profit_margin), float(final_expected_profit)
        ))
    
    print(f"\n   📊 Valid candidates found: {len(valid_candidates)}")
    if len(valid_candidates) > 0:
        top_5 = sorted(valid_candidates, key=lambda x: x[2], reverse=True)[:5]
        print(f"   🔝 Top 5 by probability:")
        for i, c in enumerate(top_5, 1):
            print(f"      {i}. Price: {c[0]:>10,.0f} | Prob: {c[2]:>6.1%} | Discount: {c[4]:>6.1%} | Margin: {c[7]:>7.1%}")

    # 8) Choose best candidate based on strategy
    if len(valid_candidates) > 0:
        if strategy == 'aggressive':
            # AGGRESSIVE: TỐI ĐA HÓA XÁC SUẤT BÁN
            # - KHÔNG ràng buộc lỗ/lãi, chấp nhận mọi mức giá
            # - Chỉ chọn giá có xác suất bán cao nhất
            best = max(valid_candidates, key=lambda x: x[2])  # Max prob_scaled
            print(f"\n   🔴 AGGRESSIVE - Best candidate selected:")
            print(f"      Price: {best[0]:,.0f} VNĐ")
            print(f"      Prob: {best[2]:.1%}")
            print(f"      Discount: {best[4]:.1%}")
            print(f"      Margin: {best[7]:.1%}")
            
            # PHASE 2: Boundary expansion - Mở rộng động nếu best price chạm biên LOW
            candidate_prices_list = sorted([c[0] for c in valid_candidates])
            min_candidate = min(candidate_prices_list)
            
            if best[0] == min_candidate:
                # Giá tốt nhất chạm biên LOW → Mở rộng xuống thấp hơn
                discount_best = (original_price - best[0]) / original_price
                max_expansion_discount = discount_best + 0.10 * (1 - discount_best)
                max_expansion_price = original_price * (1 - max_expansion_discount)
                
                expansion_prices = []
                p = best[0] - 5000
                while p > max_expansion_price and p > 0 and len(expansion_prices) < 20:
                    expansion_prices.append(p)
                    p -= 5000
                
                for p in expansion_prices:
                    discount_p = (original_price - p) / original_price
                    
                    if discount_p > max_expansion_discount:
                        excess = discount_p - max_expansion_discount
                        expansion_penalty = math.exp(-excess * 20)
                    else:
                        expansion_penalty = 1.0
                    
                    fv = prepare_input_features(name, store_name, category_group, float(p),
                                                comment_count=user_comment_count, rating=user_rating,
                                                use_sim_fill_for_missing=True)
                    prob = predict_prob_sold_gt100(fv)
                    price_tr_cand = compute_price_trust(p, market_median)
                    discount_tr_cand = compute_discount_trust(discount_p, disc_low, disc_high)
                    tr_cand = aggregate_trust(tr_review, price_tr_cand, discount_tr_cand, store_tr, neigh_cons)
                    
                    prob_component_1_2 = 0.60 * prob + 0.25 * tr_cand * prob
                    market_fit_reward = 0.0
                    if p >= market_low and p <= market_high:
                        market_fit_reward += 0.5
                        if discount_p >= disc_low and discount_p <= disc_high:
                            market_fit_reward += 0.5
                    
                    review_reward = 0.0
                    if user_comment_count is not None and user_comment_count > 0:
                        if user_comment_count >= 100:
                            review_reward += 0.3
                        elif user_comment_count >= 30:
                            review_reward += 0.2
                        elif user_comment_count >= 10:
                            review_reward += 0.15
                        else:
                            review_reward += 0.05
                    if user_rating is not None and user_rating > 0:
                        if user_rating >= 4.8:
                            review_reward += 0.7
                        elif user_rating >= 4.6:
                            review_reward += 0.5
                        elif user_rating >= 4.3:
                            review_reward += 0.3
                        elif user_rating >= 4.0:
                            review_reward += 0.15
                        else:
                            review_reward += 0.05
                    
                    prob_scaled = prob_component_1_2 + 0.10 * market_fit_reward + 0.05 * review_reward
                    prob_scaled = max(0.0, min(0.999, prob_scaled))
                    
                    # Apply outlier penalty
                    if outlier_severity == 'heavy':
                        discount_deviation = abs(discount_p - median_discount)
                        if discount_deviation <= 0.10:
                            penalty = max(0.95, 1.0 - discount_deviation * 0.5)
                        elif discount_deviation <= 0.20:
                            penalty = max(0.85, 1.0 - (discount_deviation - 0.10) * 1.5 - 0.05)
                        elif discount_deviation <= 0.30:
                            penalty = max(0.75, 1.0 - (discount_deviation - 0.20) * 0.5 - 0.15)
                        else:
                            excess_dev = discount_deviation - 0.30
                            penalty = max(0.10, 0.75 * math.exp(-excess_dev * 4.5))
                        prob_scaled *= penalty
                    elif outlier_severity == 'light':
                        discount_deviation = abs(discount_p - median_discount)
                        if discount_deviation <= 0.15:
                            penalty = max(0.97, 1.0 - discount_deviation * 0.2)
                        elif discount_deviation <= 0.30:
                            penalty = max(0.90, 0.97 - (discount_deviation - 0.15) * 0.5)
                        elif discount_deviation <= 0.50:
                            penalty = max(0.80, 0.90 - (discount_deviation - 0.30) * 0.5)
                        else:
                            excess_dev = discount_deviation - 0.50
                            penalty = max(0.50, 0.80 * math.exp(-excess_dev * 2.0))
                        prob_scaled *= penalty
                    
                    # Apply expansion penalty
                    final_prob_scaled = prob_scaled * expansion_penalty
                    
                    if final_prob_scaled > best[2]:
                        profit = p - original_price
                        margin = profit / (original_price + 1e-9)
                        revenue = final_prob_scaled * p
                        exp_profit = final_prob_scaled * profit
                        best = (float(p), prob, float(final_prob_scaled), revenue, discount_p, tr_cand, 
                               float(profit), float(margin), float(exp_profit))
            
        elif strategy == 'conservative':
            # CONSERVATIVE: Tối đa DOANH THU KỲ VỌNG (prob × price)
            best = max(valid_candidates, key=lambda x: x[3])  # Max expected_revenue
            print(f"\n   🟢 CONSERVATIVE - Best candidate selected:")
            print(f"      Price: {best[0]:,.0f} VNĐ")
            print(f"      Prob: {best[2]:.1%}")
            print(f"      Revenue: {best[3]:,.0f} VNĐ")
            print(f"      Discount: {best[4]:.1%}")
            print(f"      Margin: {best[7]:.1%}")
            
            # PHASE 2: Boundary expansion - Mở rộng động nếu best price chạm biên HIGH
            candidate_prices_list = sorted([c[0] for c in valid_candidates])
            max_candidate = max(candidate_prices_list)
            
            if best[0] == max_candidate:
                # Giá tốt nhất chạm biên HIGH → Mở rộng lên cao hơn
                discount_best = (original_price - best[0]) / original_price
                min_expansion_discount = max(0.0, discount_best - 0.10 * discount_best)
                min_expansion_price = original_price * (1 - min_expansion_discount)
                
                expansion_prices = []
                p = best[0] + 5000
                while p < min_expansion_price and len(expansion_prices) < 20:
                    expansion_prices.append(p)
                    p += 5000
                
                for p in expansion_prices:
                    discount_p = (original_price - p) / original_price
                    
                    if discount_p < min_expansion_discount:
                        excess = min_expansion_discount - discount_p
                        expansion_penalty = math.exp(-excess * 20)
                    else:
                        expansion_penalty = 1.0
                    
                    fv = prepare_input_features(name, store_name, category_group, float(p),
                                                comment_count=user_comment_count, rating=user_rating,
                                                use_sim_fill_for_missing=True)
                    prob = predict_prob_sold_gt100(fv)
                    price_tr_cand = compute_price_trust(p, market_median)
                    discount_tr_cand = compute_discount_trust(discount_p, disc_low, disc_high)
                    tr_cand = aggregate_trust(tr_review, price_tr_cand, discount_tr_cand, store_tr, neigh_cons)
                    
                    prob_component_1_2 = 0.60 * prob + 0.25 * tr_cand * prob
                    market_fit_reward = 0.0
                    if p >= market_low and p <= market_high:
                        market_fit_reward += 0.5
                        if discount_p >= disc_low and discount_p <= disc_high:
                            market_fit_reward += 0.5
                    
                    review_reward = 0.0
                    if user_comment_count is not None and user_comment_count > 0:
                        if user_comment_count >= 100:
                            review_reward += 0.3
                        elif user_comment_count >= 30:
                            review_reward += 0.2
                        elif user_comment_count >= 10:
                            review_reward += 0.15
                        else:
                            review_reward += 0.05
                    if user_rating is not None and user_rating > 0:
                        if user_rating >= 4.8:
                            review_reward += 0.7
                        elif user_rating >= 4.6:
                            review_reward += 0.5
                        elif user_rating >= 4.3:
                            review_reward += 0.3
                        elif user_rating >= 4.0:
                            review_reward += 0.15
                        else:
                            review_reward += 0.05
                    
                    prob_scaled = prob_component_1_2 + 0.10 * market_fit_reward + 0.05 * review_reward
                    prob_scaled = max(0.0, min(0.999, prob_scaled))
                    
                    # Apply outlier penalty
                    if outlier_severity == 'heavy':
                        discount_deviation = abs(discount_p - median_discount)
                        if discount_deviation <= 0.10:
                            penalty = max(0.95, 1.0 - discount_deviation * 0.5)
                        elif discount_deviation <= 0.20:
                            penalty = max(0.85, 1.0 - (discount_deviation - 0.10) * 1.5 - 0.05)
                        elif discount_deviation <= 0.30:
                            penalty = max(0.75, 1.0 - (discount_deviation - 0.20) * 0.5 - 0.15)
                        else:
                            excess_dev = discount_deviation - 0.30
                            penalty = max(0.10, 0.75 * math.exp(-excess_dev * 4.5))
                        prob_scaled *= penalty
                    elif outlier_severity == 'light':
                        discount_deviation = abs(discount_p - median_discount)
                        if discount_deviation <= 0.15:
                            penalty = max(0.97, 1.0 - discount_deviation * 0.2)
                        elif discount_deviation <= 0.30:
                            penalty = max(0.90, 0.97 - (discount_deviation - 0.15) * 0.5)
                        elif discount_deviation <= 0.50:
                            penalty = max(0.80, 0.90 - (discount_deviation - 0.30) * 0.5)
                        else:
                            excess_dev = discount_deviation - 0.50
                            penalty = max(0.50, 0.80 * math.exp(-excess_dev * 2.0))
                        prob_scaled *= penalty
                    
                    # Apply expansion penalty
                    final_prob_scaled = prob_scaled * expansion_penalty
                    revenue = final_prob_scaled * p
                    
                    if revenue > best[3]:
                        profit = p - original_price
                        margin = profit / (original_price + 1e-9)
                        exp_profit = final_prob_scaled * profit
                        best = (float(p), prob, float(final_prob_scaled), revenue, discount_p, tr_cand, 
                               float(profit), float(margin), float(exp_profit))
            
        else:  # 'balanced'
            # BALANCED: Cân bằng giữa TỶ LỆ BÁN và DOANH THU với composite score
            filtered = [c for c in valid_candidates if c[7] >= -0.10]
            if len(filtered) == 0:
                filtered = valid_candidates
            
            # Tính min/max để normalize
            probs = [c[2] for c in filtered]
            revenues = [c[3] for c in filtered]
            
            min_prob, max_prob = min(probs), max(probs)
            min_revenue, max_revenue = min(revenues), max(revenues)
            
            prob_range = max_prob - min_prob if max_prob > min_prob else 1.0
            revenue_range = max_revenue - min_revenue if max_revenue > min_revenue else 1.0
            
            def compute_balance_score(c):
                prob_norm = (c[2] - min_prob) / prob_range
                revenue_norm = (c[3] - min_revenue) / revenue_range
                base_score = 0.5 * prob_norm + 0.5 * revenue_norm
                balance_deviation = abs(prob_norm - revenue_norm)
                balance_bonus = (1.0 - balance_deviation) * 0.2
                return base_score + balance_bonus
            
            best = max(filtered, key=compute_balance_score)
            best_balance_score = compute_balance_score(best)
            print(f"\n   🟡 BALANCED - Best candidate selected:")
            print(f"      Price: {best[0]:,.0f} VNĐ")
            print(f"      Prob: {best[2]:.1%}")
            print(f"      Revenue: {best[3]:,.0f} VNĐ")
            print(f"      Balance score: {best_balance_score:.4f}")
            print(f"      Discount: {best[4]:.1%}")
            print(f"      Margin: {best[7]:.1%}")
        
        best_price, best_prob_raw, best_prob_scaled, best_rev, best_discount, best_trust, best_profit, best_margin, best_exp_profit = best
        
        # KIỂM TRA FALLBACK theo từng STRATEGY (chỉ warning, không thực sự fallback)
        # Fallback CHỈ xảy ra khi không tìm được giá tốt hơn theo mục tiêu của strategy
        use_fallback = False
        fallback_reason = ""
        
        print(f"\n   🔍 CHECKING FALLBACK for {strategy.upper()}:")
        
        if strategy == 'aggressive':
            # Max tỷ lệ: Nếu prob không tốt hơn baseline → warning
            print(f"      Comparing prob: best={best_prob_scaled:.4f} vs baseline={prob_input_trusted:.4f}")
            if best_prob_scaled <= prob_input_trusted:
                use_fallback = True
                fallback_reason = f"Không tìm được giá cho tỷ lệ bán tốt hơn ({best_prob_scaled:.1%} ≤ {prob_input_trusted:.1%})"
                print(f"      ⚠️  FALLBACK TRIGGERED: {fallback_reason}")
            else:
                print(f"      ✅ NO FALLBACK: best prob > baseline")
        elif strategy == 'conservative':
            # Max doanh thu: Nếu revenue không tốt hơn baseline → warning  
            baseline_revenue = prob_input_trusted * user_price if user_price else 0
            print(f"      Comparing revenue: best={best_rev:,.0f} vs baseline={baseline_revenue:,.0f}")
            if best_rev <= baseline_revenue:
                use_fallback = True
                fallback_reason = f"Không tìm được giá cho doanh thu kỳ vọng tốt hơn ({best_rev:,.0f} ≤ {baseline_revenue:,.0f})"
                print(f"      ⚠️  FALLBACK TRIGGERED: {fallback_reason}")
            else:
                print(f"      ✅ NO FALLBACK: best revenue > baseline")
        else:  # balanced
            # Balanced: So sánh balance score
            baseline_revenue = prob_input_trusted * user_price if user_price else 0
            baseline_prob_norm = (prob_input_trusted - min_prob) / prob_range if prob_range > 0 else 0.5
            baseline_revenue_norm = (baseline_revenue - min_revenue) / revenue_range if revenue_range > 0 else 0.5
            baseline_balance_dev = abs(baseline_prob_norm - baseline_revenue_norm)
            baseline_balance_score = 0.5 * baseline_prob_norm + 0.5 * baseline_revenue_norm + (1.0 - baseline_balance_dev) * 0.2
            best_balance_score = compute_balance_score(best)
            print(f"      Comparing balance score: best={best_balance_score:.4f} vs baseline={baseline_balance_score:.4f}")
            if best_balance_score <= baseline_balance_score:
                use_fallback = True
                fallback_reason = f"Không tìm được giá cân bằng tốt hơn (balance_score={best_balance_score:.3f} ≤ {baseline_balance_score:.3f})"
                print(f"      ⚠️  FALLBACK TRIGGERED: {fallback_reason}")
            else:
                print(f"      ✅ NO FALLBACK: best balance score > baseline")
        
        if use_fallback:
            # FALLBACK: Sử dụng chính xác price_to_test
            print(f"\n   ⚠️  FALLBACK ({strategy.upper()}): {fallback_reason}")
            print(f"       → Sử dụng chính xác price_to_test = {user_price:,.0f} VNĐ")
            best_price = float(user_price) if user_price else original_price
            best_discount = max(0.0, (original_price - best_price) / (original_price + 1e-9))
            best_prob_scaled = prob_input_trusted
            best_prob_raw = prob_input
            best_profit = best_price - original_price
            best_margin = best_profit / (original_price + 1e-9)
            best_rev = best_prob_scaled * best_price
            best_exp_profit = best_prob_scaled * best_profit
            best_trust = trust_user
        
        return {
            "market_low": market_low,
            "market_high": market_high,
            "market_discount_low": disc_low,
            "market_discount_high": disc_high,
            "market_orig_low": market_orig_low,
            "market_orig_high": market_orig_high,
            "market_orig_median": market_orig_median,
            "similar_products_filtered": filtered_sim,
            "prob_if_use_input_price": prob_input,
            "prob_if_use_input_price_trusted": prob_input_trusted,
            "recommended_price": float(best_price),
            "expected_discount_percent": float(best_discount),
            "prob_sold_well_at_recommended": float(best_prob_scaled),
            "prob_sold_well_at_recommended_raw": float(best_prob_raw),
            "expected_revenue_at_recommended": float(best_rev),
            "profit": float(best_profit),
            "profit_margin": float(best_margin),
            "expected_profit": float(best_exp_profit),
            "strategy_used": strategy,
            "fallback_used": False,
            "outlier_flag": outlier_flag,
            "outlier_severity": outlier_severity,
            "discount_user": discount_user,
            "trust_user": trust_user,
            "trust_recommended": best_trust
        }

    # Fallback logic
    fallback_candidates = []
    relaxed_threshold = prob_input_trusted * 0.5
    for p in candidate_prices:
        discount_p = max(0.0, (original_price - p) / (original_price + 1e-9))
        fv = prepare_input_features(name, store_name, category_group, float(p),
                                    comment_count=user_comment_count, rating=user_rating,
                                    use_sim_fill_for_missing=True)
        prob = predict_prob_sold_gt100(fv)
        dist = 0.0
        if discount_p < disc_low:
            dist = disc_low - discount_p
        elif discount_p > disc_high:
            dist = discount_p - disc_high

        price_tr_cand = compute_price_trust(p, market_median)
        discount_tr_cand = compute_discount_trust(discount_p, disc_low, disc_high)
        tr_cand = aggregate_trust(tr_review, price_tr_cand, discount_tr_cand, store_tr, neigh_cons)
        prob_scaled = prob * (0.55 + 0.45 * tr_cand)

        allowed = (prob_scaled >= relaxed_threshold) or (dist <= margin_discount * 2.0)
        if not allowed:
            continue
        expected_revenue = prob_scaled * p
        fallback_candidates.append((float(p), float(prob), float(prob_scaled), float(expected_revenue), float(dist), float(discount_p), float(tr_cand)))

    if len(fallback_candidates) == 0:
        median_disc = (disc_low + disc_high) / 2.0
        anchor_price = original_price * (1.0 - median_disc)
        fv = prepare_input_features(name, store_name, category_group, anchor_price,
                                    comment_count=user_comment_count, rating=user_rating,
                                    use_sim_fill_for_missing=True)
        prob = predict_prob_sold_gt100(fv)
        price_tr_cand = compute_price_trust(anchor_price, market_median)
        disc_tr_cand = compute_discount_trust(median_disc, disc_low, disc_high)
        tr_cand = aggregate_trust(tr_review, price_tr_cand, disc_tr_cand, store_tr, neigh_cons)
        prob_scaled = prob * (0.5 + 0.5 * tr_cand)
        expected_revenue = prob_scaled * anchor_price
        return {
            "market_low": market_low,
            "market_high": market_high,
            "market_discount_low": disc_low,
            "market_discount_high": disc_high,
            "market_orig_low": market_orig_low,
            "market_orig_high": market_orig_high,
            "market_orig_median": market_orig_median,
            "similar_products_filtered": filtered_sim,
            "prob_if_use_input_price": prob_input,
            "prob_if_use_input_price_trusted": prob_input_trusted,
            "recommended_price": float(anchor_price),
            "expected_discount_percent": float(median_disc),
            "prob_sold_well_at_recommended": float(prob_scaled),
            "expected_revenue_at_recommended": float(expected_revenue),
            "fallback_used": True,
            "outlier_flag": outlier_flag,
            "outlier_severity": outlier_severity,
            "discount_user": discount_user,
            "trust_user": trust_user,
            "trust_recommended": tr_cand
        }

    fallback_sorted = sorted(fallback_candidates, key=lambda x: (x[4], -x[3]))
    best_price, raw_prob, scaled_prob, best_rev, best_dist, best_discount, best_trust = fallback_sorted[0]
    return {
        "market_low": market_low,
        "market_high": market_high,
        "market_discount_low": disc_low,
        "market_discount_high": disc_high,
        "market_orig_low": market_orig_low,
        "market_orig_high": market_orig_high,
        "market_orig_median": market_orig_median,
        "similar_products_filtered": filtered_sim,
        "prob_if_use_input_price": prob_input,
        "prob_if_use_input_price_trusted": prob_input_trusted,
        "recommended_price": float(best_price),
        "expected_discount_percent": float(best_discount),
        "prob_sold_well_at_recommended": float(scaled_prob),
        "expected_revenue_at_recommended": float(best_rev),
        "fallback_used": True,
        "outlier_flag": outlier_flag,
        "outlier_severity": outlier_severity,
        "discount_user": discount_user,
        "trust_user": trust_user,
        "trust_recommended": best_trust
    }

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'artifacts_loaded': artifacts is not None,
        'embed_model_loaded': embed_model is not None,
        'clf_loaded': clf_final is not None,
        'nn_loaded': nn_final is not None,
        'train_samples': len(df_train_full) if df_train_full is not None else 0
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    ENHANCED VERSION with Trust Score and 3 Strategies: Predict optimal price and sales probability
    Uses the full recommend_price logic from Price_opt_with_review_penalty.py

    User provides:
    - name: product name
    - category_group_processed: category
    - store_name: store name
    - original_price: giá gốc trước khi giảm (required)
    - price_to_test: giá bán thực tế cho khách hàng (optional - nếu không có sẽ dùng original_price)
    - rating: optional (will be imputed if missing)
    - comment_count: optional (will be imputed if missing)
    - strategy: 'aggressive', 'balanced', or 'conservative' (optional, default: 'balanced')

    Returns:
    - Full recommendation with trust scores and market analysis
    """
    try:
        data = request.json

        # Validate required fields
        required_fields = ['name', 'category_group_processed', 'store_name', 'original_price']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400

        # Check if models are loaded
        if clf_final is None or embed_model is None:
            return jsonify({
                'error': 'Models not loaded. Please ensure train_and_save_model.py has been run.'
            }), 503

        # Extract input values
        name = data['name']
        category_group = data['category_group_processed']
        store_name = data['store_name']
        original_price = float(data['original_price'])
        
        # price_to_test is optional - if not provided OR equals original_price, treat as no current price
        price_to_test_input = float(data['price_to_test']) if 'price_to_test' in data and data['price_to_test'] else None
        
        # Determine if user has a current selling price different from original
        if price_to_test_input is None or abs(price_to_test_input - original_price) < 0.01:
            # No current price OR price equals original -> treat as new product
            price_to_test = original_price
            has_current_price = False
        else:
            # Has a different selling price
            price_to_test = price_to_test_input
            has_current_price = True

        # Optional: rating and comment_count (will be imputed if None)
        rating = float(data['rating']) if 'rating' in data and data['rating'] else None
        comment_count = int(data['comment_count']) if 'comment_count' in data and data['comment_count'] else None
        
        # Strategy selection (default: balanced)
        strategy = data.get('strategy', 'balanced').lower()
        if strategy not in ['aggressive', 'balanced', 'conservative']:
            strategy = 'balanced'

        # ============================================================
        # RUN ALL 3 STRATEGIES AND CROSS-VALIDATE (like notebook)
        # ============================================================
        print(f"\n{'='*80}")
        print(f"RUNNING ALL 3 STRATEGIES FOR CROSS-VALIDATION")
        print(f"{'='*80}")
        
        # Run all 3 strategies
        strategies_to_run = ['aggressive', 'balanced', 'conservative']
        results = {}
        
        for strat in strategies_to_run:
            print(f"\n{'='*80}")
            print(f"STRATEGY: {strat.upper()}")
            print(f"{'='*80}")
            results[strat] = recommend_price(
                original_price=original_price,
                name=name,
                store_name=store_name,
                category_group=category_group,
                price_to_test=price_to_test,
                user_comment_count=comment_count,
                user_rating=rating,
                price_grid_steps=40,
                market_top_k=20,
                strategy=strat
            )
        
        # ============================================================
        # CROSS-VALIDATION: Ensure constraints between strategies
        # ============================================================
        print(f"\n{'='*80}")
        print(f"🔍 CROSS-VALIDATION: Kiểm tra ràng buộc giữa các chiến lược")
        print(f"{'='*80}")
        
        prob_agg = results['aggressive']['prob_sold_well_at_recommended']
        prob_bal = results['balanced']['prob_sold_well_at_recommended']
        prob_con = results['conservative']['prob_sold_well_at_recommended']
        prob_baseline = results['balanced']['prob_if_use_input_price_trusted']
        
        revenue_agg = results['aggressive']['expected_revenue_at_recommended']
        revenue_bal = results['balanced']['expected_revenue_at_recommended']
        revenue_con = results['conservative']['expected_revenue_at_recommended']
        
        print(f"\n📊 Kết quả ban đầu:")
        print(f"   Tỷ lệ bán:    AGG={prob_agg:.1%} | BAL={prob_bal:.1%} | CON={prob_con:.1%} | Baseline={prob_baseline:.1%}")
        print(f"   Doanh thu KV:  AGG={revenue_agg:,.0f} | BAL={revenue_bal:,.0f} | CON={revenue_con:,.0f}")
        
        adjusted = False
        
        # Ràng buộc 1: AGG prob >= BAL prob >= CON prob
        print(f"\n✓ Kiểm tra ràng buộc 1: Tỷ lệ bán AGG ≥ BAL ≥ CON")
        if prob_agg < prob_bal:
            print(f"   ⚠️  VI PHẠM: AGGRESSIVE ({prob_agg:.1%}) < BALANCED ({prob_bal:.1%})")
            print(f"   🔄 ĐIỀU CHỈNH: Sử dụng giá từ BALANCED cho AGGRESSIVE")
            print(f"      BALANCED prob ({prob_bal:.1%}) > baseline ({prob_baseline:.1%})")
            # Copy balanced result to aggressive
            results['aggressive']['recommended_price'] = results['balanced']['recommended_price']
            results['aggressive']['expected_discount_percent'] = results['balanced']['expected_discount_percent']
            results['aggressive']['prob_sold_well_at_recommended'] = results['balanced']['prob_sold_well_at_recommended']
            results['aggressive']['expected_revenue_at_recommended'] = results['balanced']['expected_revenue_at_recommended']
            results['aggressive']['profit'] = results['balanced']['profit']
            results['aggressive']['profit_margin'] = results['balanced']['profit_margin']
            results['aggressive']['expected_profit'] = results['balanced']['expected_profit']
            results['aggressive']['trust_recommended'] = results['balanced']['trust_recommended']
            print(f"      ✅ AGGRESSIVE mới: Giá={results['aggressive']['recommended_price']:,.0f} | Prob={results['aggressive']['prob_sold_well_at_recommended']:.1%}")
            adjusted = True
        elif prob_bal < prob_con:
            print(f"   ⚠️  VI PHẠM: BALANCED ({prob_bal:.1%}) < CONSERVATIVE ({prob_con:.1%})")
            # This shouldn't happen normally, but handle it
        else:
            print(f"   ✅ ĐẠT: {prob_agg:.1%} ≥ {prob_bal:.1%} ≥ {prob_con:.1%}")
        
        # Ràng buộc 2: CON revenue >= BAL revenue >= AGG revenue
        print(f"\n✓ Kiểm tra ràng buộc 2: Doanh thu KV CON ≥ BAL ≥ AGG")
        revenue_agg_new = results['aggressive']['expected_revenue_at_recommended']
        revenue_bal_new = results['balanced']['expected_revenue_at_recommended']
        revenue_con_new = results['conservative']['expected_revenue_at_recommended']
        
        if revenue_con_new >= revenue_bal_new >= revenue_agg_new:
            print(f"   ✅ ĐẠT: {revenue_con_new:,.0f} ≥ {revenue_bal_new:,.0f} ≥ {revenue_agg_new:,.0f}")
        else:
            print(f"   ⚠️  Không đạt hoàn toàn (có thể chấp nhận được)")
        
        # Ràng buộc 3: AGG & BAL prob >= baseline
        print(f"\n✓ Kiểm tra ràng buộc 3: AGG & BAL prob ≥ baseline")
        prob_agg_new = results['aggressive']['prob_sold_well_at_recommended']
        prob_bal_new = results['balanced']['prob_sold_well_at_recommended']
        
        if prob_agg_new >= prob_baseline and prob_bal_new >= prob_baseline:
            print(f"   ✅ ĐẠT: AGG={prob_agg_new:.1%} & BAL={prob_bal_new:.1%} ≥ baseline={prob_baseline:.1%}")
        else:
            if prob_agg_new < prob_baseline:
                print(f"   ⚠️  AGGRESSIVE ({prob_agg_new:.1%}) < baseline ({prob_baseline:.1%})")
            if prob_bal_new < prob_baseline:
                print(f"   ⚠️  BALANCED ({prob_bal_new:.1%}) < baseline ({prob_baseline:.1%})")
        
        if adjusted:
            print(f"\n🔧 Đã thực hiện điều chỉnh cross-validation")
            print(f"\n📊 Kết quả sau điều chỉnh:")
            print(f"   Tỷ lệ bán:    AGG={results['aggressive']['prob_sold_well_at_recommended']:.1%} | BAL={results['balanced']['prob_sold_well_at_recommended']:.1%} | CON={results['conservative']['prob_sold_well_at_recommended']:.1%}")
            print(f"   Doanh thu KV:  AGG={results['aggressive']['expected_revenue_at_recommended']:,.0f} | BAL={results['balanced']['expected_revenue_at_recommended']:,.0f} | CON={results['conservative']['expected_revenue_at_recommended']:,.0f}")
        else:
            print(f"\n✅ Không cần điều chỉnh - Tất cả ràng buộc đều đạt")
        
        # Select the result based on user's requested strategy
        result = results[strategy]
        print(f"\n🎯 Trả về kết quả cho strategy: {strategy.upper()}")

        # ============================================================
        # FORMAT RESPONSE FOR API
        # ============================================================
        # Calculate additional metrics
        recommended_price = result['recommended_price']
        profit = result.get('profit', recommended_price - original_price)
        profit_margin = result.get('profit_margin', profit / (original_price + 1e-9)) * 100
        expected_profit = result.get('expected_profit', 0)
        
        # Format similar products
        similar_list = []
        if result.get('similar_products_filtered') is not None:
            sim_df = result['similar_products_filtered']
            for idx, row in sim_df.head(10).iterrows():
                similar_list.append({
                    'name': str(row.get('name', '')),
                    'price': round(float(row.get('price', 0)), 0),
                    'sold': int(row.get('sold', 0)),
                    'comment_count': int(row.get('comment_count', 0)),
                    'rating': round(float(row.get('rating', 0)), 1),
                    'category_group': str(row.get('category_group_processed', ''))
                })

        # Calculate discount percentage
        user_discount_percent = ((original_price - price_to_test) / original_price) * 100 if has_current_price else 0
        
        # Build comprehensive response
        response = {
            # Input information
            'original_price': round(float(original_price), 0),
            'price_to_test': round(float(price_to_test), 0) if has_current_price else None,
            'has_current_price': has_current_price,
            'user_discount_percent': round(float(user_discount_percent), 2),
            'input_comment_count': comment_count,
            'input_rating': rating,
            'strategy_used': strategy,
            
            # Market analysis
            'market_low': round(float(result['market_low']), 0),
            'market_high': round(float(result['market_high']), 0),
            'market_avg': round(float(result.get('market_avg', (result['market_low'] + result['market_high']) / 2)), 0),
            'market_discount_low': round(float(result['market_discount_low'] * 100), 2),
            'market_discount_high': round(float(result['market_discount_high'] * 100), 2),
            'market_discount_avg': round(float(result.get('market_discount_avg', (result['market_discount_low'] + result['market_discount_high']) / 2) * 100), 2),
            
            # Recommendation
            'recommended_price': round(float(recommended_price), 0),
            'expected_discount_percent': round(float(result['expected_discount_percent'] * 100), 2),
            'profit_margin': round(float(profit_margin), 2),
            
            # Probabilities
            'prob_at_input_price': round(float(result['prob_if_use_input_price']), 4),
            'prob_at_input_price_trusted': round(float(result['prob_if_use_input_price_trusted']), 4),
            'prob_sold_well_at_recommended': round(float(result['prob_sold_well_at_recommended']), 4),
            'prob_sold_well_at_recommended_raw': round(float(result.get('prob_sold_well_at_recommended_raw', result['prob_sold_well_at_recommended'])), 4),
            
            # Revenue
            'expected_revenue': round(float(result['expected_revenue_at_recommended']), 0),
            'expected_profit': round(float(expected_profit), 0),
            
            # Trust scores
            'trust_user': round(float(result['trust_user']), 3),
            'trust_recommended': round(float(result['trust_recommended']), 3),
            
            # Flags
            'fallback_used': result['fallback_used'],
            'outlier_flag': result['outlier_flag'],
            
            # Similar products
            'similar_products': similar_list,
            
            # Recommendations
            'recommendation': '',
            'recommendation_class': '',
            'sales_assessment': '',
            'sales_class': ''
        }

        # Generate strategy-specific recommendations
        strategy_descriptions = {
            'aggressive': 'Chiến lược tích cực: Tối đa hóa xác suất bán (chấp nhận lỗ ≤50%)',
            'balanced': 'Chiến lược cân bằng: Tối đa hóa doanh thu kỳ vọng',
            'conservative': 'Chiến lược thận trọng: Tối đa hóa lợi nhuận (bảo vệ margin)'
        }
        
        if strategy == 'aggressive':
            if profit_margin >= -10:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Giá đề xuất phù hợp để bán nhanh!'
                response['recommendation_class'] = 'good'
            elif profit_margin >= -30:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lỗ nhẹ để bán nhanh - chấp nhận được.'
                response['recommendation_class'] = 'warning'
            else:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lỗ nặng - cân nhắc kỹ!'
                response['recommendation_class'] = 'danger'
        elif strategy == 'conservative':
            if profit_margin >= 15:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lợi nhuận cao - rất tốt!'
                response['recommendation_class'] = 'good'
            elif profit_margin >= 5:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lợi nhuận ổn định.'
                response['recommendation_class'] = 'good'
            else:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lợi nhuận thấp - xem xét tăng giá.'
                response['recommendation_class'] = 'warning'
        else:  # balanced
            if profit_margin >= 10:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Cân bằng tốt giữa lợi nhuận và bán hàng!'
                response['recommendation_class'] = 'good'
            elif profit_margin >= 0:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lợi nhuận thấp - cân nhắc điều chỉnh.'
                response['recommendation_class'] = 'warning'
            else:
                response['recommendation'] = f'{strategy_descriptions[strategy]}. Lỗ - không khuyến khích!'
                response['recommendation_class'] = 'danger'

        # Sales assessment
        prob_recommended = result['prob_sold_well_at_recommended']
        if prob_recommended < 0.5:
            response['sales_assessment'] = 'Xác suất bán <50%. Sản phẩm có thể khó bán!'
            response['sales_class'] = 'Low'
        elif prob_recommended > 0.8:
            response['sales_assessment'] = 'Xác suất bán >80%. Sản phẩm có tiềm năng tốt!'
            response['sales_class'] = 'High'
        else:
            response['sales_assessment'] = 'Xác suất bán trung bình (50-80%).'
            response['sales_class'] = 'Medium'

        # Add warnings
        if result['fallback_used']:
            response['warning_fallback'] = 'Đã sử dụng fallback - chọn giá tối ưu theo discount-range + doanh thu'
        
        if result['outlier_flag']:
            response['warning_outlier'] = 'Giá gốc có vẻ là outlier so với thị trường. Model ưu tiên chiến lược discount-range.'

        return jsonify(response)

    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/categories', methods=['GET'])
def get_categories():
    """Get list of available categories"""
    if major_categories is not None:
        categories = major_categories
    else:
        # Default categories if not loaded
        categories = [
            'Thời trang khác',
            'Đồ ăn khác',
            'Mỹ phẩm khác',
            'Đồ điện tử khác',
            'Khác',
            'Other'
        ]
    return jsonify({'categories': sorted(categories)})

@app.route('/strategies', methods=['GET'])
def get_strategies():
    """Get list of available pricing strategies"""
    strategies = [
        {
            'value': 'aggressive',
            'name': 'Tích cực (Aggressive)',
            'description': 'Tối đa hóa xác suất bán - Chấp nhận lỗ để bán nhanh',
            'target': 'Bán nhanh, thanh lý, hàng tồn kho',
            'risk': 'Cao - có thể lỗ tối đa 50%'
        },
        {
            'value': 'balanced',
            'name': 'Cân bằng (Balanced)', 
            'description': 'Tối đa hóa doanh thu kỳ vọng - Cân bằng lợi nhuận và bán hàng',
            'target': 'Kinh doanh bình thường, cân bằng rủi ro',
            'risk': 'Trung bình - lỗ tối đa 10%'
        },
        {
            'value': 'conservative',
            'name': 'Thận trọng (Conservative)',
            'description': 'Tối đa hóa lợi nhuận - Bảo vệ margin, hy sinh tỷ lệ bán',
            'target': 'Tối ưu lợi nhuận, hàng cao cấp',
            'risk': 'Thấp - ưu tiên không lỗ'
        }
    ]
    return jsonify({'strategies': strategies})

if __name__ == '__main__':
    print("=" * 80)
    print("🚀 STARTING FLASK API SERVER - ENHANCED VERSION")
    print("=" * 80)
    load_models()
    print("\n" + "=" * 80)
    print("✅ Server ready!")
    print("   API endpoint: http://localhost:5000")
    print("   Health check: http://localhost:5000/health")
    print("=" * 80 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)

