import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import joblib

# ============================
# NSL-KDD KOLON İSİMLERİ
# ============================
columns = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files",
    "num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]

# ============================
# ENCODER
# ============================
def encode_protocol(p):
    return {"tcp":6, "udp":17, "icmp":1}.get(p, 0)

flag_map = {"SF":1, "S0":2, "REJ":4, "RSTR":8}

def encode_flag(f):
    return flag_map.get(f, 0)

# ============================
# FEATURE SEÇİMİ
# ============================
def prepare_dataset(df):
    df = df.copy()

    df["protocol"] = df["protocol_type"].apply(encode_protocol)
    df["flag_enc"] = df["flag"].apply(encode_flag)

    X = df[
        [
            "duration",
            "protocol",
            "flag_enc",
            "src_bytes",
            "dst_bytes",
            "count",
            "srv_count",
            "serror_rate",
            "diff_srv_rate"
        ]
    ]

    return X.fillna(0)

# ============================
# MODEL EĞİTİMİ
# ============================
def train():
    print("[*] NSL-KDD yükleniyor...")
    df = pd.read_csv("KDDTrain+.txt", names=columns)

    # 🔴 SADECE NORMAL TRAFİK
    df = df[df["label"] == "normal"]

    X = prepare_dataset(df)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    distances = kmeans.transform(X_scaled).min(axis=1)
    threshold = np.quantile(distances, 0.995)

    joblib.dump(kmeans, "kmeans_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(threshold, "threshold.pkl")

    print("[+] Model eğitildi")
    print("[+] Threshold:", threshold)

if __name__ == "__main__":
    train()
