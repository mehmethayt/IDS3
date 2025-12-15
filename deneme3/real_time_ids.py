from scapy.all import sniff, IP, TCP, ICMP
import time
import pandas as pd
import numpy as np
import joblib

WINDOW = 2  # NSL-KDD uyumlu

packet_times = {}
syn_counter = {}

# ============================
# MODEL YÜKLE
# ============================
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")
threshold = joblib.load("threshold.pkl")

# ============================
# TCP FLAG ENCODE
# ============================
def encode_flag(flags):
    if "S" in flags and "A" not in flags:
        return 2  # S0 benzeri
    if "A" in flags:
        return 1  # SF benzeri
    return 0

# ============================
# WINDOW GÜNCELLE
# ============================
def update(src, ts):
    if src not in packet_times:
        packet_times[src] = []
    packet_times[src].append(ts)
    packet_times[src] = [t for t in packet_times[src] if t >= ts - WINDOW]

def pps(src):
    return len(packet_times.get(src, []))

# ============================
# FEATURE ÇIKAR
# ============================
def extract_features(pkt):
    ts = time.time()
    if not pkt.haslayer(IP):
        return None, None

    src = pkt[IP].src
    update(src, ts)

    protocol = 1 if pkt.haslayer(ICMP) else 6 if pkt.haslayer(TCP) else 0
    flags = str(pkt[TCP].flags) if pkt.haslayer(TCP) else ""

    features = {
        "duration": 0,
        "protocol": protocol,
        "flag_enc": encode_flag(flags),
        "src_bytes": len(pkt),
        "dst_bytes": 0,
        "count": pps(src),
        "srv_count": 1,
        "serror_rate": 1 if "S" in flags and "A" not in flags else 0,
        "diff_srv_rate": 0
    }

    return pd.DataFrame([features]), src

# ============================
# SALDIRI TÜRÜ
# ============================
def detect_attack(pkt, df):
    count = df["count"].iloc[0]

    if pkt.haslayer(ICMP) and count > 10:
        return "ICMP Flood"

    if pkt.haslayer(TCP):
        flags = str(pkt[TCP].flags)
        if "S" in flags and count > 10:
            return "SYN Flood"

        if count > 5:
            return "Port Tarama"

    return None

# ============================
# ANA IDS
# ============================
def start():
    print("[*] Gerçek zamanlı IDS başlatıldı")

    def handle(pkt):
        df, src = extract_features(pkt)
        if df is None:
            return

        scaled = scaler.transform(df)
        dist = np.min(kmeans.transform(scaled))
        anomaly = dist > threshold

        if anomaly:
            attack = detect_attack(pkt, df)
            if attack:
                print(f"[SALDIRI] {attack} | Kaynak: {src}")
            else:
                print(f"[ANOMALİ] Şüpheli trafik | {src}")

    sniff(prn=handle, store=False)

if __name__ == "__main__":
    start()
