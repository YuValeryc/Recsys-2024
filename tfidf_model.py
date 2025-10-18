import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import time
from tqdm import tqdm
import re
import nltk
from nltk.corpus import stopwords
import os

# Tải các stopwords tiếng Đan Mạch nếu chưa có
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Định nghĩa đường dẫn
BASE_PATH = "./input/ebnerd_small/"
TRAIN_PATH = os.path.join(BASE_PATH, "train")
VALIDATION_PATH = os.path.join(BASE_PATH, "validation")

# --- 1. Tải và tiền xử lý dữ liệu ---

def load_and_preprocess_data(data_path):
    print(f"Đang tải dữ liệu từ: {data_path}")
    df_behaviors = pl.read_parquet(os.path.join(data_path, "behaviors.parquet"))
    df_articles = pl.read_parquet(os.path.join(BASE_PATH, "articles.parquet")) # Articles.parquet là chung cho cả train/val
    df_history = pl.read_parquet(os.path.join(data_path, "history.parquet"))
    print("Đã tải xong.")

    # Explode history data
    df_history_exploded = df_history.explode([
        "impression_time_fixed",
        "scroll_percentage_fixed",
        "article_id_fixed",
        "read_time_fixed"
    ])
    df_history_exploded = df_history_exploded.with_columns(
        pl.col("impression_time_fixed").cast(pl.Datetime(time_unit='us'))
    )

    return df_behaviors, df_articles, df_history_exploded

# --- 2. Xây dựng Profile Bài viết (TF-IDF) ---

# Tiền xử lý văn bản cho TF-IDF
danish_stopwords = set(stopwords.words('danish'))

def preprocess_text(text):
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zæøå0-9\s]', '', text) # Giữ lại chữ cái Đan Mạch và số
    text = ' '.join([word for word in text.split() if word not in danish_stopwords])
    return text

def create_article_profiles(df_articles):
    print("Đang tạo profile bài viết...")
    # Kết hợp Title, Subtitle và Body (nếu muốn, Body có thể rất lớn)
    # df_articles_cleaned = df_articles.with_columns([
    #     (pl.col("Title").fill_null("") + " " + pl.col("Subtitle").fill_null("") + " " + pl.col("Body").fill_null("")).alias("full_text")
    # ])
    df_articles_cleaned = df_articles.with_columns([
        (pl.col("title").fill_null("") + " " + pl.col("subtitle").fill_null("")).alias("full_text")
    ])

    # Áp dụng tiền xử lý văn bản
    df_articles_cleaned = df_articles_cleaned.with_columns([
        pl.Series(
            "processed_text",
            [preprocess_text(t) for t in df_articles_cleaned["full_text"].to_list()]
        )
    ])

    # Sử dụng TF-IDF Vectorizer
    # Có thể điều chỉnh max_features và ngram_range tùy vào tài nguyên
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    article_tfidf_matrix = tfidf_vectorizer.fit_transform(df_articles_cleaned["processed_text"].to_list())

    # Lưu trữ ánh xạ từ article_id sang index của ma trận TF-IDF
    article_id_to_idx = {aid: idx for idx, aid in enumerate(df_articles_cleaned["article_id"].to_list())}

    print("Đã tạo profile bài viết xong.")
    return article_tfidf_matrix, article_id_to_idx, tfidf_vectorizer

# --- 3. Xây dựng Profile Người dùng ---

def create_user_profiles(df_history_exploded, article_tfidf_matrix, article_id_to_idx):
    print("Đang tạo profile người dùng...")
    user_profiles = {} # Dictionary: user_id -> vector TF-IDF
    
    # Lấy danh sách các user_id duy nhất và lịch sử click của họ
    # Nhóm lịch sử click theo user_id
    user_history_grouped = df_history_exploded.group_by("user_id").agg(
        pl.col("article_id_fixed").alias("clicked_articles")
    )

    # Lặp qua từng người dùng để tạo profile
    for user_row in tqdm(user_history_grouped.iter_rows(named=True), total=len(user_history_grouped), desc="Creating user profiles"):
        user_id = user_row["user_id"]
        clicked_article_ids = user_row["clicked_articles"]

        # Lọc ra các article_id có trong profile bài viết
        valid_clicked_indices = [
            article_id_to_idx[aid]
            for aid in clicked_article_ids
            if aid in article_id_to_idx
        ]

        if valid_clicked_indices:
            # Lấy các vector TF-IDF của các bài viết đã click
            clicked_article_vectors = article_tfidf_matrix[valid_clicked_indices]
            # Tính trung bình để tạo profile người dùng
            user_profile = np.mean(clicked_article_vectors, axis=0)
            user_profiles[user_id] = user_profile
        else:
            user_profiles[user_id] = None # Người dùng chưa click bài viết nào có profile

    print("Đã tạo profile người dùng xong.")
    return user_profiles

# --- 4. Hàm dự đoán và xếp hạng ---

def predict_and_rank(df_behaviors, user_profiles, article_tfidf_matrix, article_id_to_idx, article_data):
    print("Đang tiến hành dự đoán và xếp hạng...")
    predictions = []

    # Map article_id from df_articles to the TF-IDF index
    article_data_map = article_data.with_columns(
        pl.Series("tfidf_idx", [article_id_to_idx.get(aid) for aid in article_data["article_id"].to_list()], dtype=pl.UInt32)
    )

    # Join df_behaviors with relevant article info to get inview article data
    # Đây là một cách để tránh lặp lại việc tìm kiếm article info trong loop
    # Tuy nhiên, do article_ids_inview là list, ta sẽ phải xử lý từng impression riêng lẻ.
    # Nên dùng cách lặp qua từng impression_id như dưới đây sẽ đơn giản hơn.

    for behavior_row in tqdm(df_behaviors.iter_rows(named=True), total=len(df_behaviors), desc="Generating predictions"):
        impression_id = behavior_row["impression_id"]
        user_id = behavior_row["user_id"]
        inview_article_ids = behavior_row["article_ids_inview"]

        ranked_article_ids = []
        user_profile = user_profiles.get(user_id)

        if user_profile is not None:
            # Chuyển user_profile từ dạng ma trận thưa (nếu có) sang dạng mảng dày
            # Nếu user_profile là sparse matrix hoặc numpy array
            if hasattr(user_profile, 'toarray'):
                user_profile_dense = user_profile.toarray()
            else:
                user_profile_dense = np.asarray(user_profile).reshape(1, -1)

            # Lấy TF-IDF vectors của các bài viết inview
            inview_indices = [
                article_id_to_idx[aid]
                for aid in inview_article_ids
                if aid in article_id_to_idx
            ]

            if inview_indices:
                # ✅ KHÔNG convert sang np.asarray() nữa!
                inview_article_vectors = article_tfidf_matrix[inview_indices]

                # Giữ nguyên sparse matrix
                similarities = cosine_similarity(user_profile_dense, inview_article_vectors).flatten()

                # Ghép các similarity với article ID và sắp xếp
                article_sim_pairs = []
                for i, aid in enumerate(inview_article_ids):
                    if aid in article_id_to_idx: # Chỉ tính cho các bài có trong tfidf_vectorizer
                        original_idx_in_inview = inview_article_ids.index(aid)
                        # Tìm vị trí của aid trong inview_indices để lấy similarity đúng
                        try:
                            similarity_idx = inview_indices.index(article_id_to_idx[aid])
                            article_sim_pairs.append((aid, similarities[similarity_idx]))
                        except ValueError:
                            # Nếu bài viết không có trong inview_indices (tức là không có TF-IDF profile), bỏ qua
                            pass
                    else:
                        # Bài viết không có TF-IDF profile, gán similarity thấp hoặc bằng 0
                        article_sim_pairs.append((aid, -1.0)) # Gán giá trị thấp để xếp hạng cuối

                # Sắp xếp theo độ tương đồng giảm dần
                article_sim_pairs.sort(key=lambda x: x[1], reverse=True)
                ranked_article_ids = [str(aid) for aid, _ in article_sim_pairs]
            else:
                # Nếu không có bài viết inview nào có TF-IDF profile, xếp hạng ngẫu nhiên hoặc theo thứ tự mặc định
                ranked_article_ids = [str(aid) for aid in inview_article_ids]
        else:
            # Nếu người dùng chưa có profile (chưa click bài nào), xếp hạng ngẫu nhiên hoặc theo thứ tự mặc định
            ranked_article_ids = [str(aid) for aid in inview_article_ids]
        
        predictions.append({
            "impression_id": str(impression_id),
            "ranked_article_ids": " ".join(ranked_article_ids)
        })

    print("Đã hoàn tất dự đoán và xếp hạng.")
    return pl.DataFrame(predictions)


# --- Chạy mô hình cho tập validation ---

# 1. Tải dữ liệu
df_behaviors_val, df_articles_all, df_history_val_exploded = load_and_preprocess_data(VALIDATION_PATH)

# 2. Tạo profile bài viết (dùng toàn bộ articles.parquet)
article_tfidf_matrix, article_id_to_idx, tfidf_vectorizer = create_article_profiles(df_articles_all)

# 3. Tạo profile người dùng (dùng lịch sử click của tập validation)
user_profiles_val = create_user_profiles(df_history_val_exploded, article_tfidf_matrix, article_id_to_idx)

# 4. Dự đoán và xếp hạng
# Giả định df_behaviors_val có impression_id và article_ids_inview
predictions_df = predict_and_rank(df_behaviors_val, user_profiles_val, article_tfidf_matrix, article_id_to_idx, df_articles_all)

# 5. Lưu kết quả ra file CSV
output_path = "output.csv"
predictions_df.write_csv(output_path)
print(f"\nKết quả đã được lưu vào: {output_path}")
print(predictions_df.head())