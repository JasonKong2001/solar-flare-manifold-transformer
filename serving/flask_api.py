"""
太阳耀斑预测系统 - Flask API (7-seed Ensemble 版本)
配置: K=3000 NoMTL 7-seed Ensemble + Isotonic Calibration + 4-tier Risk + JPL Horizons Orbit
v+: 实时推理只切最近 N 天 (REALTIME_WINDOW_DAYS)，避免对全量 master CSV 反复推理
"""
import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from flask import Flask, jsonify, send_from_directory, send_file
from flask_cors import CORS
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, LayerNormalization, Dropout,
                                     MultiHeadAttention, Add, Lambda)
from tensorflow.keras.models import Model
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from datetime import datetime, timedelta, timezone
import io
import requests
import threading
import warnings
import subprocess
warnings.filterwarnings('ignore')
from functools import wraps
from collections import defaultdict
import time as _time

try:
    from ptah_realtime_predict import PTAHRealtimePredictor
except Exception as e:
    print(f"⚠️ ptah_realtime_predict import failed: {e}")
    PTAHRealtimePredictor = None

# 限流器
_rate_store = defaultdict(list)
_RATE_LIMIT  = 10
_RATE_WINDOW = 60
def rate_limit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        from flask import request, jsonify
        ip  = request.remote_addr or 'unknown'
        now = _time.time()
        _rate_store[ip] = [t for t in _rate_store[ip] if now - t < _RATE_WINDOW]
        if len(_rate_store[ip]) >= _RATE_LIMIT:
            return jsonify({"error": "Too many requests, please try again later."}), 429
        _rate_store[ip].append(now)
        return func(*args, **kwargs)
    return wrapper

# ⭐ SinePE class
class SinePE(tf.keras.layers.Layer):
    def __init__(self, max_len, d_model, **kw):
        super().__init__(**kw)
        self.max_len = max_len
        self.d_model = d_model
        pos = np.arange(max_len)[:, None]
        dims = np.arange(d_model)[None, :]
        ang = pos / np.power(10000, (2*(dims//2))/d_model)
        ang[:, 0::2] = np.sin(ang[:, 0::2])
        ang[:, 1::2] = np.cos(ang[:, 1::2])
        self.pe = tf.cast(ang[None, :, :], tf.float32)
    def call(self, x):
        return x + self.pe[:, :tf.shape(x)[1], :]
    def get_config(self):
        c = super().get_config()
        c.update({'max_len': self.max_len, 'd_model': self.d_model})
        return c

# ⭐ build_model
def build_model(hp_dict, n_feats=35, seq_len=120, use_multitask=False):
    d_model = hp_dict['d_model']
    n_heads = hp_dict['n_heads']
    drop = hp_dict['dropout']
    l2v = hp_dict['l2']
    reg = tf.keras.regularizers.l2(l2v)
    inp = Input(shape=(seq_len, n_feats), name='seq_input')
    x = Dense(d_model, activation='linear', kernel_regularizer=reg)(inp)
    x = LayerNormalization(epsilon=1e-6)(x)
    x = SinePE(seq_len, d_model)(x)
    for _ in range(2):
        attn = MultiHeadAttention(num_heads=n_heads, key_dim=d_model//n_heads)(x, x)
        x = Add()([x, attn])
        x = LayerNormalization(epsilon=1e-6)(x)
        ff = Dense(d_model, activation='gelu', kernel_regularizer=reg)(x)
        ff = Dropout(drop)(ff)
        ff = Dense(d_model, kernel_regularizer=reg)(ff)
        x = Add()([x, ff])
        x = LayerNormalization(epsilon=1e-6)(x)
    x = Lambda(lambda z: z[:, -1, :], name='extract_last')(x)
    x = Dropout(drop)(x)
    features = Dense(64, activation='relu', kernel_regularizer=reg, name='features')(x)
    features = Dropout(drop * 0.5)(features)
    main_out = Dense(1, activation='sigmoid', kernel_regularizer=reg, name='main_out')(features)
    if use_multitask:
        mx_out = Dense(1, activation='sigmoid', kernel_regularizer=reg, name='mx_out')(features)
        rv_out = Dense(1, activation='linear', kernel_regularizer=reg, name='rv_out')(features)
        model = Model(inp, [main_out, mx_out, rv_out, features])
    else:
        model = Model(inp, [main_out, features])
    return model

# ============ JPL Horizons 探测器 + 行星星历 ============
HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"
FLEET = [
    {"name":"Earth", "id":"399",  "color":"#00d4ff", "P":365},   # 地球
    {"name":"Mars",  "id":"499",  "color":"#ff7675", "P":687},   # 火星
    {"name":"PSP",   "id":"-96",  "color":"#cc99ff", "P":88},    # 帕克太阳探测器 (PSP)
    {"name":"SolO",  "id":"-144", "color":"#55efc4", "P":168},   # 太阳轨道器 (SolO)
    {"name":"STA",   "id":"-234", "color":"#ffd23f", "P":347},   # STEREO-A
    {"name":"STB",   "id":"-235", "color":"#ff9f43", "P":347},   # STEREO-B
]
cached_fleet = {"positions": [], "updated": None}
_fleet_lock = threading.Lock()

def _utc_to_jd(dt):
    a=(14-dt.month)//12; y=dt.year+4800-a; m=dt.month+12*a-3
    jdn=dt.day+(153*m+2)//5+365*y+y//4-y//100+y//400-32045
    return jdn + (dt.hour-12)/24 + dt.minute/1440 + dt.second/86400

def _horizons_xyz(naif_id, t0, t1, step="1d"):
    p = {"format":"text","COMMAND":f"'{naif_id}'","OBJ_DATA":"NO","MAKE_EPHEM":"YES",
         "EPHEM_TYPE":"VECTORS","CENTER":"@sun","REF_PLANE":"ECLIPTIC",
         "VEC_TABLE":"1","OUT_UNITS":"AU-D","CSV_FORMAT":"YES",
         "START_TIME":f"'{t0}'","STOP_TIME":f"'{t1}'","STEP_SIZE":f"'{step}'"}
    try:
        txt = requests.get(HORIZONS_API, params=p, timeout=30).text
        if "$$SOE" not in txt: return []
        body = txt.split("$$SOE")[1].split("$$EOE")[0].strip()
        rows = []
        for line in body.splitlines():
            c = [s.strip() for s in line.split(",")]
            if len(c) >= 5:
                try: rows.append((float(c[0]), float(c[2]), float(c[3]), float(c[4])))
                except: pass
        return rows
    except Exception as e:
        print(f"× [Horizons Request Error] {naif_id}: {e}")
        return []

def refresh_fleet_positions():
    now = datetime.utcnow(); jd_now = _utc_to_jd(now)
    out = []
    for sc in FLEET:
        try:
            # 过去视窗设为周期的 105%（历史数据充足，保证轨道点相互重叠，完全消除缺口）
            t0 = (now - timedelta(days=int(sc["P"]*1.05))).strftime("%Y-%m-%d")
            # 未来预测视窗安全限制在 30 天内，避免超出 JPL 探测器轨道的预测限值
            t1 = (now + timedelta(days=30)).strftime("%Y-%m-%d")
            
            rows = _horizons_xyz(sc["id"], t0, t1, "1d")
            if not rows:
                out.append({"name":sc["name"],"color":sc["color"],"available":False}); continue
            cur = min(rows, key=lambda r: abs(r[0]-jd_now))
            out.append({"name":sc["name"], "color":sc["color"], "available":True,
                        "x":round(cur[1],4), "y":round(cur[2],4), "z":round(cur[3],4),
                        "r":round((cur[1]**2+cur[2]**2+cur[3]**2)**0.5,3),
                        "trail":[[round(r[1],4), round(r[2],4)] for r in rows]})
        except Exception as e:
            print(f"× [Horizons] {sc['name']}: {e}")
            out.append({"name":sc["name"],"color":sc["color"],"available":False})
    with _fleet_lock:
        cached_fleet["positions"] = out; cached_fleet["updated"] = now.isoformat()
    print(f"√ [Horizons] Fleet Positions updated: {[p['name'] for p in out if p.get('available')]}")

app = Flask(__name__, static_folder='static', static_url_path='')
# ⭐ 关掉 Flask 静态文件的 12h 默认缓存，防止浏览器一直用旧版 index.html
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

@app.after_request
def _no_cache_html(resp):
    # 对 html/js/css 强制 no-cache（不影响图片/JSON 等）
    ct = resp.headers.get('Content-Type', '')
    if ct.startswith(('text/html', 'application/javascript', 'text/css', 'text/javascript')):
        resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        resp.headers['Pragma'] = 'no-cache'
        resp.headers['Expires'] = '0'
    return resp
CORS(app)

# Shared access token for the web frontend. Read from the environment so that no
# credential is committed to this repository; the deployment exports
# SWF_ACCESS_TOKEN before launching the server. Requests are refused when the
# variable is unset, so the service fails closed rather than open.
ACCESS_TOKEN = os.environ.get("SWF_ACCESS_TOKEN", "")

@app.before_request
def check_access():
    from flask import request, abort, make_response
    if request.remote_addr in ('127.0.0.1', '::1'):
        return
    if request.path.startswith('/image/'):
        return
    token = request.args.get('token') or request.cookies.get('auth_token')
    if (not ACCESS_TOKEN) or token != ACCESS_TOKEN:
        return make_response('🔒 Access Denied. Please add ?token=YOUR_TOKEN to the URL.', 403)

@app.after_request
def set_auth_cookie(response):
    from flask import request
    token = request.args.get('token')
    if ACCESS_TOKEN and token == ACCESS_TOKEN:
        response.set_cookie('auth_token', token, max_age=86400*7, httponly=True, samesite='Lax')
    return response

@app.after_request
def set_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

@app.route('/api/fleet_positions')
def fleet_positions():
    with _fleet_lock:
        return jsonify({"success": True, "updated": cached_fleet["updated"],
                        "fleet": cached_fleet["positions"]})

# 路径 + 配置
MODEL_DIR = "/home/jsjiang/Solar active region/Jason_Kong/Code/Model_Scheme1_Strict_more/v12_Stratified_Cycle_NoMTL_1/K_3000"
INPUT_CSV = "/home/jsjiang/Solar active region/Jason_Kong/Code/Data/perdition/solar_data_live_master (2).csv"
DOWNLOAD_SCRIPT = "/home/jsjiang/Solar active region/Jason_Kong/Code/sharp_download-Copy1.py"
IMAGE_DIR = "/home/jsjiang/solar_flare_webapp/image"

SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "selected_features.json")
ISOTONIC_PATH = os.path.join(MODEL_DIR, "isotonic_regressor.pkl")
BEST_HP_PATH = os.path.join(MODEL_DIR, "best_hp.json")
LGBM_DIR = "/home/jsjiang/solar_flare_webapp_model/LGBM_artifacts_2025"

# KNN pre-filter 配置
TSNE_PARENT_DIR = os.path.dirname(MODEL_DIR)
MAPPER_A_PATH = os.path.join(TSNE_PARENT_DIR, "mapper_A.keras")
TSNE_3D_PATH = os.path.join(TSNE_PARENT_DIR, "tsne_3d_pipeA.npy")
TSNE_LABELS_PATH = os.path.join(TSNE_PARENT_DIR, "tsne_labels_pipeA.npy")
K_VAL = 3000
BASE_FEATS_25 = ['MEANJZD','MEANGBZ','TOTUSJZ','MEANGBT','R_VALUE','EPSX',
                 'AREA_ACR','TOTFZ','MEANGAM','MEANJZH','USFLUX','TOTFX',
                 'EPSY','SHRGT45','TOTPOT','ABSNJZH','MEANSHR','EPSZ',
                 'MEANPOT','TOTFY','MEANALP','MEANGBH','TOTBSQ','SAVNCPP','TOTUSJH']

SEEDS = [42, 123, 456, 789, 1000, 2024, 31415]
SEED_WEIGHT_PATHS = [os.path.join(MODEL_DIR, f"seed_{s}.weights.h5") for s in SEEDS]

CLIMATOLOGY    = 0.033
THR_OPERATING  = 0.079
THR_MEDIUM     = 0.150
THR_HIGH       = 0.300
THRESHOLD = THR_OPERATING

SEQ_LEN = 120
MAX_GAP_HOURS = 2
DOWNLOAD_TIMEOUT = 600
AUTO_DOWNLOAD = True
HARP_OFFSET = 1_000_000
REALTIME_WINDOW_DAYS = 7   # ⭐ NEW: 实时推理只取最近 N 天(另含 3 天前导帧)

_model_lock = threading.Lock()
_predict_lock = threading.Lock()
_download_lock = threading.Lock()
_hmi_lock = threading.Lock()

models = []
lgb_engine = None
scaler = None
top_feats = None
iso_regressor = None
best_hp = None

mapper_A = None
scaler_A = None
knn_index = None
is_fl_train_raw = None

cached_predictions = {"transformer": None, "lightgbm": None}
last_update_time = None
cached_hmi_image_bytes = None


def assign_risk_tier(prob_calibrated):
    if prob_calibrated >= THR_HIGH:        return "critical"
    elif prob_calibrated >= THR_MEDIUM:    return "high"
    elif prob_calibrated >= THR_OPERATING: return "medium"
    else:                                   return "low"


def read_clean_csv(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read().replace('\x00', '')
        return pd.read_csv(io.StringIO(content), low_memory=False)


def parse_time(t):
    try:
        t_str = str(t).replace('_TAI', '').replace('Z', '').strip()
        if '_' in t_str: return datetime.strptime(t_str, '%Y.%m.%d_%H:%M:%S')
        else: return datetime.strptime(t_str, '%Y-%m-%dT%H:%M:%S')
    except: return pd.NaT


# ⭐ NEW: 切最近 N 天(含前导帧)为临时 CSV，供实时推理
def slice_recent_csv(csv_path, window_days=7, lead_days=3):
    """master CSV 只增不减，整份推理会越来越慢；实时轮只需最近几天。
    历史统计走离线重跑脚本 (rerun_bulletin_stats.py)，不受影响。"""
    try:
        import glob, tempfile
        # 清掉上一轮残留的切片文件，防 /tmp 积累
        for old in glob.glob(os.path.join(tempfile.gettempdir(), 'swf_rt_*.csv')):
            try: os.unlink(old)
            except OSError: pass
        df = read_clean_csv(csv_path)
        t_col = 'T_REC' if 'T_REC' in df.columns else 'timestamp'
        ts = df[t_col].apply(parse_time)
        latest = ts.max()
        if pd.isna(latest): return None
        lo = latest - timedelta(days=window_days + lead_days)
        sub = df[ts.notna() & (ts >= lo)]
        if sub.empty: return None
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, prefix='swf_rt_')
        sub.to_csv(tmp.name, index=False)
        return tmp.name
    except Exception as e:
        print(f"× [Slice] {e}")
        return None


def check_data_gap(csv_path, max_gap_hours=2):
    try:
        if not os.path.exists(csv_path): return {'needs_download': True, 'gap_hours': 999}
        df = read_clean_csv(csv_path)
        if df.empty: return {'needs_download': True, 'gap_hours': 999}
        t_col = 'T_REC' if 'T_REC' in df.columns else 'timestamp'
        if t_col not in df.columns: return {'needs_download': True, 'gap_hours': 999}
        df['timestamp'] = df[t_col].apply(parse_time)
        latest_time = df['timestamp'].max()
        if pd.isna(latest_time): return {'needs_download': True, 'gap_hours': 999}
        gap_hours = (datetime.utcnow() - latest_time).total_seconds() / 3600
        return {'needs_download': gap_hours > max_gap_hours, 'gap_hours': gap_hours, 'latest_time': latest_time}
    except: return {'needs_download': True, 'gap_hours': 9999}


def run_download_script(script_path, timeout=600):
    if not os.path.exists(script_path):
        return False
    try:
        result = subprocess.run([sys.executable, script_path], capture_output=True, text=True,
                              timeout=timeout, cwd=os.path.dirname(script_path))
        return result.returncode == 0
    except Exception as e:
        print(f"× [Download] {e}")
        return False


def load_features_from_json(path):
    with open(path, 'r') as f: data = json.load(f)
    if isinstance(data, list): return data
    elif isinstance(data, dict):
        for key in ['top_feats', 'features', 'top_features', 'selected_features', 'columns']:
            if key in data: return data[key]
        return list(data.keys())
    return []


def engineer_basic_features(df, feature_cols):
    df_eng  = df.copy()
    grouped = df_eng.groupby('NOAA_ID')
    for col in feature_cols:
        df_eng[col] = pd.to_numeric(df_eng[col], errors='coerce').fillna(0).astype(np.float32)
        df_eng[f'{col}_diff'] = grouped[col].diff().fillna(0).astype(np.float32)
        df_eng[f'{col}_mean'] = grouped[col].transform(lambda x: x.rolling(window=6, min_periods=1).mean()).fillna(0).astype(np.float32)
        df_eng[f'{col}_diff2'] = grouped[f'{col}_diff'].diff().fillna(0).astype(np.float32)
        def slope(x):
            x = x.values; n = len(x)
            if n < 3: return 0.0
            t = np.arange(n, dtype=np.float32)
            t_mean = t.mean(); x_mean = x.mean()
            denom = ((t - t_mean)**2).sum()
            return float(((t - t_mean) * (x - x_mean)).sum() / denom) if denom > 0 else 0.0
        df_eng[f'{col}_slope'] = grouped[col].transform(
            lambda x: x.rolling(window=12, min_periods=3).apply(slope, raw=False)
        ).fillna(0).astype(np.float32)
    safe_eps = 1e-3
    if 'USFLUX' in df_eng and 'AREA_ACR' in df_eng: df_eng['MEAN_FLUX_DENSITY'] = df_eng['USFLUX'] / (df_eng['AREA_ACR'] + safe_eps)
    if 'TOTUSJH' in df_eng and 'USFLUX' in df_eng: df_eng['HELICITY_DENSITY']  = df_eng['TOTUSJH'] / (df_eng['USFLUX'] + safe_eps)
    if 'SAVNCPP' in df_eng and 'USFLUX' in df_eng: df_eng['CURRENT_FLUX_RATIO'] = df_eng['SAVNCPP'] / (df_eng['USFLUX'] + safe_eps)
    if 'R_VALUE' in df_eng and 'AREA_ACR' in df_eng: df_eng['R_VALUE_DENSITY'] = df_eng['R_VALUE'] / (df_eng['AREA_ACR'] + safe_eps)
    if 'TOTPOT' in df_eng and 'USFLUX' in df_eng: df_eng['FREE_ENERGY_RATIO'] = df_eng['TOTPOT'] / (df_eng['USFLUX'] + safe_eps)
    return df_eng


def engineer_advanced_features(df):
    safe_eps = 1e-3
    if 'MEANJZD' in df and 'AREA_ACR' in df: df['JZ_PER_AREA'] = df['MEANJZD'] / (df['AREA_ACR'] + safe_eps)
    if 'TOTPOT' in df and 'USFLUX' in df: df['POT_PER_FLUX'] = df['TOTPOT'] / (df['USFLUX'] + safe_eps)
    if 'SHRGT45' in df and 'AREA_ACR' in df: df['SHR_PER_AREA'] = df['SHRGT45'] / (df['AREA_ACR'] + safe_eps)
    if 'ABSNJZH' in df and 'USFLUX' in df: df['NJZH_PER_FLUX'] = df['ABSNJZH'] / (df['USFLUX'] + safe_eps)
    if 'R_VALUE' in df and 'AREA_ACR' in df: df['R_PER_AREA'] = df['R_VALUE'] / (df['AREA_ACR'] + safe_eps)
    if 'MEANALP' in df and 'AREA_ACR' in df: df['ALPHA_X_AREA'] = df['MEANALP'] * df['AREA_ACR']
    if 'TOTUSJZ' in df and 'AREA_ACR' in df: df['USJ_PER_AREA'] = df['TOTUSJZ'] / (df['AREA_ACR'] + safe_eps)
    if 'MEANGBT' in df and 'MEANGBZ' in df: df['GRAD_RATIO'] = df['MEANGBT'] / (df['MEANGBZ'] + safe_eps)
    for col in ['USFLUX','TOTPOT','TOTUSJZ','TOTUSJH','ABSNJZH','SAVNCPP','AREA_ACR']:
        if col in df: df[f'{col}_log'] = np.log1p(np.abs(df[col].values)).astype(np.float32)
    return df


def reconstruct_features(df, selected_features):
    X_rec = np.zeros((len(df), len(selected_features)), dtype=np.float32)
    for i, feat_name in enumerate(selected_features):
        if feat_name in df.columns: vals = df[feat_name].values
        elif ' ' in feat_name:
            f1, f2 = feat_name.split(' ')
            if f1 in df.columns and f2 in df.columns: vals = df[f1].values * df[f2].values
            else: vals = np.zeros(len(df))
        else: vals = np.zeros(len(df))
        vals = np.nan_to_num(vals, nan=0.0, posinf=1e9, neginf=-1e9)
        X_rec[:, i] = np.clip(vals, -1e9, 1e9).astype(np.float32)
    return X_rec


def predict_from_csv(csv_path, models_list, scaler_obj, feats_obj):
    global mapper_A, scaler_A, knn_index, is_fl_train_raw
    try: df = read_clean_csv(csv_path)
    except Exception as e: return {"error": f"CSV读取失败: {str(e)}"}
    if df.empty: return {"error": "CSV为空"}

    df['NOAA_AR_val'] = pd.to_numeric(df.get('NOAA_AR', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
    df['HARPNUM_val'] = pd.to_numeric(df.get('HARPNUM', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
    harp_to_noaa = df[df['NOAA_AR_val'] > 0].groupby('HARPNUM_val')['NOAA_AR_val'].last().to_dict()
    def assign_id(row):
        h_val, n_val = row['HARPNUM_val'], row['NOAA_AR_val']
        if h_val > 0 and h_val in harp_to_noaa: return harp_to_noaa[h_val], 'noaa'
        elif n_val > 0: return n_val, 'noaa'
        elif h_val > 0: return h_val + HARP_OFFSET, 'harp'
        else: return -1, 'unknown'
    id_result = df.apply(assign_id, axis=1)
    df['NOAA_ID'], df['ID_SOURCE'] = id_result.apply(lambda x: x[0]), id_result.apply(lambda x: x[1])
    df = df[df['NOAA_ID'] > 0]

    t_col = 'T_REC' if 'T_REC' in df.columns else 'timestamp'
    df['timestamp'] = df[t_col].apply(parse_time)
    df = df.sort_values(['NOAA_ID', 'timestamp']).reset_index(drop=True)
    df = df[df['timestamp'].notna()]
    if len(df) < 2: return {"error": "数据不足"}

    base_feats = ['MEANJZD', 'MEANGBZ', 'TOTUSJZ', 'MEANGBT', 'R_VALUE', 'EPSX', 'AREA_ACR',
                  'TOTFZ', 'MEANGAM', 'MEANJZH', 'USFLUX', 'TOTFX', 'EPSY', 'SHRGT45',
                  'TOTPOT', 'ABSNJZH', 'MEANSHR', 'EPSZ', 'MEANPOT', 'TOTFY', 'MEANALP',
                  'MEANGBH', 'TOTBSQ', 'SAVNCPP', 'TOTUSJH']
    present_feats = [c for c in base_feats if c in df.columns]

    df_eng = engineer_advanced_features(engineer_basic_features(df, present_feats)).reset_index(drop=True)
    if 'ID_SOURCE' in df.columns: df_eng['ID_SOURCE'] = df['ID_SOURCE'].values

    X_raw = reconstruct_features(df_eng, feats_obj)
    X_seq_list, timestamps, noaa_ids, is_padded_list, id_sources = [], [], [], [], []

    for noaa_id in df_eng['NOAA_ID'].unique():
        ar_mask = df_eng['NOAA_ID'] == noaa_id
        ar_indices = df_eng[ar_mask].index.tolist()
        ar_df = df_eng.iloc[ar_indices].reset_index(drop=True)
        if 'AREA_ACR' in ar_df.columns and ar_df['AREA_ACR'].max() < 50.0: continue

        ar_features = X_raw[ar_indices]
        n_obs = len(ar_df)
        src = ar_df['ID_SOURCE'].iloc[0] if 'ID_SOURCE' in ar_df.columns else 'noaa'
        if n_obs < 2: continue

        if n_obs >= SEQ_LEN + 1:
            for i in range(SEQ_LEN, n_obs):
                t_end, t_start = ar_df.loc[i - 1, 'timestamp'], ar_df.loc[i - SEQ_LEN, 'timestamp']
                if (t_end - t_start) > timedelta(hours=48): continue
                X_seq_list.append(ar_features[i - SEQ_LEN : i])
                timestamps.append(t_end); noaa_ids.append(noaa_id)
                is_padded_list.append(False); id_sources.append(src)
        else:
            actual_len = n_obs - 1
            pad_len = SEQ_LEN - actual_len
            t_start, t_end = ar_df.loc[0, 'timestamp'], ar_df.loc[actual_len - 1, 'timestamp']
            if pd.notna(t_start) and pd.notna(t_end) and (t_end - t_start) > timedelta(hours=48): continue
            seq = np.concatenate([np.repeat(ar_features[0:1], pad_len, axis=0), ar_features[:actual_len]], axis=0)
            X_seq_list.append(seq)
            timestamps.append(ar_df.loc[actual_len - 1, 'timestamp'])
            noaa_ids.append(noaa_id); is_padded_list.append(True); id_sources.append(src)

    if not X_seq_list: return {"error": "没有有效序列"}
    X_seq = np.array(X_seq_list, dtype=np.float32)
    try:
        N, T, F  = X_seq.shape
        X_input  = np.nan_to_num(scaler_obj.transform(X_seq.reshape(-1, F)).reshape(N, T, F), nan=0.0).astype(np.float32)
    except Exception as e: return {"error": f"缩放错误: {str(e)}"}
    
    # KNN Pre-filter
    in_safe_zone = np.zeros(N, dtype=bool)
    if mapper_A is not None and knn_index is not None and scaler_A is not None and is_fl_train_raw is not None:
        try:
            target_25d = np.zeros((N, len(BASE_FEATS_25)), dtype=np.float32)
            for i, (nid, ts) in enumerate(zip(noaa_ids, timestamps)):
                mask = (df_eng['NOAA_ID'] == nid) & (df_eng['timestamp'] == ts)
                if mask.sum() > 0:
                    row_idx = df_eng[mask].index[0]
                    for j, feat in enumerate(BASE_FEATS_25):
                        if feat in df_eng.columns:
                            v = df_eng.loc[row_idx, feat]
                            target_25d[i, j] = float(v) if pd.notna(v) else 0.0
            target_25d = np.nan_to_num(target_25d, nan=0.0, posinf=1e9, neginf=-1e9)
            
            target_25d_scaled = scaler_A.transform(target_25d).astype(np.float32)
            target_3d = mapper_A.predict(target_25d_scaled, batch_size=512, verbose=0).astype(np.float32)
            
            _, kidx = knn_index.kneighbors(target_3d)
            flare_counts = is_fl_train_raw[kidx].sum(axis=1)
            in_safe_zone = (flare_counts == 0)
            print(f"[KNN] {in_safe_zone.sum()}/{N} frames in safe zone -> direct LOW")
        except Exception as e:
            print(f"× [KNN] Pre-filter error: {e}")
            in_safe_zone = np.zeros(N, dtype=bool)
    
    # Transformer Inference
    y_pred_raw = np.zeros(N, dtype=np.float32)
    non_safe_idx = np.where(~in_safe_zone)[0]
    if len(non_safe_idx) > 0:
        X_input_nonsafe = X_input[non_safe_idx]
        all_preds = []
        for m in models_list:
            out = m.predict(X_input_nonsafe, batch_size=64, verbose=0)
            main_pred = out[0] if isinstance(out, (list, tuple)) else out
            all_preds.append(np.array(main_pred).flatten())
        y_pred_raw_nonsafe = np.mean(all_preds, axis=0)
        y_pred_raw[non_safe_idx] = y_pred_raw_nonsafe
    
    if in_safe_zone.sum() > 0:
        y_pred_raw[in_safe_zone] = 0.4
    
    # Isotonic Calibration
    if iso_regressor is not None:
        y_pred_cal = iso_regressor.transform(y_pred_raw)
    else:
        y_pred_cal = y_pred_raw
    
    y_pred_cal[in_safe_zone] = 0.0

    result_df = pd.DataFrame({
        'Timestamp': timestamps,
        'NOAA_ID': noaa_ids,
        'Flare_Prob_24h': y_pred_cal,
        'Flare_Prob_24h_raw': y_pred_raw,
        'is_padded': is_padded_list,
        'ID_SOURCE': id_sources
    })
    result_df['Hour'] = result_df['Timestamp'].dt.floor('H')
    aggregated = result_df.groupby(['NOAA_ID', 'Hour']).agg(
        Flare_Prob_24h=('Flare_Prob_24h', 'mean'),
        Flare_Prob_24h_raw=('Flare_Prob_24h_raw', 'mean'),
        Timestamp=('Timestamp', 'last'),
        is_padded=('is_padded', 'any'),
        ID_SOURCE=('ID_SOURCE', 'first')
    ).reset_index()
    return aggregated.sort_values(['NOAA_ID', 'Hour']).reset_index(drop=True)

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/image/<path:filename>')
def serve_custom_image(filename):
    safe_path = os.path.realpath(os.path.join(IMAGE_DIR, filename))
    if not safe_path.startswith(os.path.realpath(IMAGE_DIR)):
        from flask import abort; abort(403)
    return send_from_directory(IMAGE_DIR, filename)

@app.route('/api/hmi_image')
def get_hmi_image():
    global cached_hmi_image_bytes
    with _hmi_lock:
        if cached_hmi_image_bytes is None:
            return "HMI image not ready", 503
        return send_file(
            io.BytesIO(cached_hmi_image_bytes),
            mimetype='image/jpeg'
        )

@app.route('/api/status', methods=['GET'])
def get_status():
    global models, iso_regressor, lgb_engine
    gap_info = check_data_gap(INPUT_CSV, MAX_GAP_HOURS)
    return jsonify({
        "status": "online",
        "model_loaded": len(models) > 0,
        "n_seeds": len(models),
        "iso_loaded": iso_regressor is not None,
        "lgb_model_loaded": lgb_engine is not None,
        "data_status": "fresh" if not gap_info['needs_download'] else "outdated",
        "gap_hours": gap_info.get('gap_hours', 0),
        "last_prediction_time": last_update_time.isoformat() if last_update_time else None,
        "threshold_operating": THR_OPERATING,
        "threshold_medium": THR_MEDIUM,
        "threshold_high": THR_HIGH,
        "auto_download": AUTO_DOWNLOAD,
        "lgb_threshold_operating": 0.0469,
        "lgb_threshold_medium": 0.0938,
        "lgb_threshold_high": 0.1876,
        "lgb_threshold_critical": 0.1876,
    })

@app.route('/api/predict', methods=['POST'])
@rate_limit
def run_prediction():
    global cached_predictions, last_update_time
    from flask import request
    model_type = request.args.get('model', 'transformer').lower()
    if model_type not in cached_predictions: return jsonify({"success": False, "error": "Unknown model"}), 400
    preds = cached_predictions.get(model_type)
    if preds is None: return jsonify({"success": False, "error": "Generating predictions..."}), 503
    return jsonify({"success": True, "predictions": preds, "count": len(preds),
                   "timestamp": last_update_time.isoformat() if last_update_time else None,
                   "cached": True})

def update_hmi_cache():
    global cached_hmi_image_bytes
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    sources = ['https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMIBC.jpg',
               'https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMII.jpg',
               'https://soho.nascom.nasa.gov/data/realtime/hmi_mag/1024/latest.jpg']
    for src in sources:
        try:
            resp = requests.get(src, headers=headers, timeout=10, verify=False)
            if resp.status_code == 200:
                with _hmi_lock: cached_hmi_image_bytes = resp.content
                return True
        except: continue
    return False

@app.route('/api/ar_positions')
def ar_positions():
    regions = dict()
    if os.path.exists(INPUT_CSV):
        try:
            df = read_clean_csv(INPUT_CSV)
            if 'LAT_FWT' in df.columns and 'LON_FWT' in df.columns:
                t_col = 'T_REC' if 'T_REC' in df.columns else 'timestamp'
                df['_ts'] = df[t_col].apply(parse_time)
                df = df[df['_ts'].notna()]
                if not df.empty:
                    cutoff = df['_ts'].max() - timedelta(hours=12)
                    df_recent = df[df['_ts'] >= cutoff].copy()
                    df_recent['NOAA_AR_val'] = pd.to_numeric(df_recent.get('NOAA_AR', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
                    df_recent['HARPNUM_val'] = pd.to_numeric(df_recent.get('HARPNUM', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
                    harp_mapping = df_recent[df_recent['NOAA_AR_val'] > 0].groupby('HARPNUM_val')['NOAA_AR_val'].last().to_dict()
                    def get_display_id(row):
                        h_val, n_val = row['HARPNUM_val'], row['NOAA_AR_val']
                        if h_val > 0 and h_val in harp_mapping: return harp_mapping[h_val], 'noaa'
                        elif n_val > 0: return n_val, 'noaa'
                        elif h_val > 0: return h_val, 'harp'
                        else: return -1, 'unknown'
                    mapped = df_recent.apply(get_display_id, axis=1)
                    df_recent['MASTER_ID'], df_recent['MASTER_SOURCE'] = mapped.apply(lambda x: x[0]), mapped.apply(lambda x: x[1])
                    valid_df = df_recent[df_recent['MASTER_ID'] > 0]
                    if not valid_df.empty:
                        latest_regions = valid_df.sort_values('_ts').groupby('MASTER_ID').last().reset_index()
                        for _, row in latest_regions.iterrows():
                            area = float(row['AREA_ACR']) if pd.notna(row.get('AREA_ACR', None)) else 50
                            if area < 100.0: continue
                            source = row['MASTER_SOURCE']
                            ar_id = str(int(row['MASTER_ID'])) if source == 'noaa' else f"HARP{int(row['MASTER_ID'])}"
                            lat, lon = float(row['LAT_FWT']) if pd.notna(row['LAT_FWT']) else 0, float(row['LON_FWT']) if pd.notna(row['LON_FWT']) else 0
                            loc = f"{'N' if lat>=0 else 'S'}{abs(int(lat)):02d}{'W' if lon>=0 else 'E'}{abs(int(lon)):02d}"
                            regions[ar_id] = {'region': ar_id, 'latitude': lat, 'longitude': lon, 'area': area, 'location': loc, 'id_source': source}
        except Exception as e: print(f"[AR_POS] SHARP读取失败: {e}")
    try:
        resp = requests.get('https://services.swpc.noaa.gov/json/solar_regions.json', timeout=10)
        data = resp.json()
        if data:
            latest_date = max(d['observed_date'] for d in data)
            for r in data:
                if r['observed_date'] == latest_date and str(r['region']) not in regions and r['region'] > 10000:
                    regions[str(r['region'])] = {'region': str(r['region']), 'latitude': r['latitude'], 'longitude': r['longitude'], 'area': r.get('area') or 50, 'location': r.get('location', ''), 'id_source': 'noaa'}
    except: pass
    return jsonify({"success": True, "date": "realtime", "regions": list(regions.values())})

@app.route('/api/recent_flares')
def recent_flares():
    import re
    try:
        result_flares = []
        try:
            events = requests.get('https://services.swpc.noaa.gov/json/edited_events.json', timeout=10).json()
            for ev in events:
                if ev.get('type') != 'XRA': continue
                cls = str(ev.get('particulars1') or '').strip()
                if not cls or cls[0] not in ('M', 'X'): continue
                region_raw = ev.get('region')
                ar_num = str(int(region_raw) + 10000) if region_raw and int(region_raw) > 0 else None
                max_dt, beg_dt, end_dt = ev.get('max_datetime', '') or '', ev.get('begin_datetime', '') or '', ev.get('end_datetime', '') or ''
                if max_dt and not max_dt.endswith('Z'): max_dt += 'Z'
                if beg_dt and not beg_dt.endswith('Z'): beg_dt += 'Z'
                if end_dt and not end_dt.endswith('Z'): end_dt += 'Z'
                result_flares.append({'max_class': cls, 'max_time': max_dt, 'begin_time': beg_dt, 'end_time': end_dt, 'noaa_ar': ar_num})
        except: pass
        # ⭐ 2026-08 SWPC services 域被 AWS WAF 拦(202+空响应)，edited_events 拿不到时
        #    改用 NOAA Open Data S3 镜像 xray-flares-7-day（无 WAF，7 天全部耀斑，无 AR 编号）
        if not result_flares:
            try:
                s3_events = requests.get('https://noaa-swpc-pds.s3.amazonaws.com/json/goes/primary/xray-flares-7-day.json', timeout=15).json()
                for ev in s3_events:
                    cls = str(ev.get('max_class') or '').strip()
                    if not cls or cls[0] not in ('M', 'X'): continue
                    max_dt, beg_dt, end_dt = ev.get('max_time', '') or '', ev.get('begin_time', '') or '', ev.get('end_time', '') or ''
                    if not max_dt: continue
                    if not max_dt.endswith('Z'): max_dt += 'Z'
                    if beg_dt and not beg_dt.endswith('Z'): beg_dt += 'Z'
                    if end_dt and not end_dt.endswith('Z'): end_dt += 'Z'
                    result_flares.append({'max_class': cls, 'max_time': max_dt, 'begin_time': beg_dt, 'end_time': end_dt, 'noaa_ar': None})
            except: pass
        try:
            alerts = requests.get('https://services.swpc.noaa.gov/products/alerts.json', timeout=10).json()
            for alert in alerts:
                pid, msg = alert.get('product_id', ''), alert.get('message', '')
                if not re.search(r'ALT[MX]\d|SUMX0[123]', pid, re.I): continue
                cls_match = re.search(r'X-ray\s+(?:Class|Event)\s*[:\s]+([A-Z]\d+\.?\d*)', msg, re.I)
                region_match = re.search(r'(?:Active\s+Region|Region)\s*[:#]?\s*(\d{4,5})', msg, re.I)
                if not cls_match or cls_match.group(1)[0] not in ('M', 'X'): continue
                issue_time = alert.get('issue_time', '')
                if issue_time and not issue_time.endswith('Z'): issue_time += 'Z'
                try: af_ms = datetime.fromisoformat(issue_time.replace('Z', '+00:00')).timestamp() * 1000
                except: af_ms = 0
                if not any(abs(datetime.fromisoformat(fl['max_time'].replace('Z', '+00:00')).timestamp() * 1000 - af_ms) < 30 * 60 * 1000 and fl['max_class'][0] == cls_match.group(1)[0] for fl in result_flares if fl.get('max_time')):
                    result_flares.append({'max_class': cls_match.group(1), 'max_time': issue_time, 'begin_time': issue_time, 'end_time': '', 'noaa_ar': region_match.group(1) if region_match else None})
        except: pass
        result_flares.sort(key=lambda fl: datetime.fromisoformat(fl['max_time'].replace('Z', '+00:00')).timestamp() if fl['max_time'] else 0, reverse=True)
        seen, deduped = set(), []
        for fl in result_flares:
            t_bin = round(datetime.fromisoformat(fl['max_time'].replace('Z', '+00:00')).timestamp() / 300) if fl['max_time'] else 0
            key = (t_bin, fl['max_class'][0])
            if key not in seen: seen.add(key); deduped.append(fl)
        return jsonify({"success": True, "flares": deduped})
    except Exception as e: return jsonify({"success": False, "error": str(e)})


# ============ Background Worker (JPL Horizons Hydrated) ============
def background_worker():
    import time
    global cached_predictions, last_update_time
    global models, scaler, top_feats, iso_regressor, best_hp

    time.sleep(5)

    # 1. 优先加载行星与深空探测器高精度星历
    try:
        print("[Background] Initializing JPL Horizons fleet orbits...")
        refresh_fleet_positions()
    except Exception as e:
        print(f"× [Background] Horizons initial load failed: {e}")

    # 2. 模型与参数加载
    try:
        if not models:
            print("[Background] Loading best_hp...")
            with open(BEST_HP_PATH) as f:
                best_hp = json.load(f)
            print(f"[Background] HP: {best_hp}")
            
            print("[Background] Loading 7-seed ensemble...")
            for i, weights_path in enumerate(SEED_WEIGHT_PATHS):
                print(f"  [Seed {SEEDS[i]}] loading {weights_path}")
                m = build_model(best_hp, n_feats=35, use_multitask=False)
                m.load_weights(weights_path)
                models.append(m)
            print(f"√ [Background] {len(models)} seeds loaded")
            
            print("[Background] Loading scaler + features...")
            scaler = joblib.load(SCALER_PATH)
            top_feats = load_features_from_json(FEATURE_PATH)
            print(f"√ [Background] Scaler + {len(top_feats)} features loaded")
    except Exception as e: print(f"× [Background] Model loading error: {e}")

    try:
        if iso_regressor is None:
            iso_regressor = joblib.load(ISOTONIC_PATH)
            print(f"√ [Background] Isotonic regressor loaded")
    except Exception as e: print(f"× [Background] Isotonic error: {e}")

    try:
        global lgb_engine
        if lgb_engine is None and PTAHRealtimePredictor is not None:
            print("[Background] Loading PTAH LightGBM bundle...")
            lgb_engine = PTAHRealtimePredictor(LGBM_DIR)
            print("√ [Background] PTAH LightGBM loaded")
    except Exception as e:
        print(f"× [Background] LGBM load error: {e}"); lgb_engine = None
    
    # 3. KNN Pre-filter 资源
    try:
        global mapper_A, scaler_A, knn_index, is_fl_train_raw
        print("[Background] Loading mapper_A...")
        mapper_A = tf.keras.models.load_model(MAPPER_A_PATH, compile=False)
        print(f"√ [Background] mapper_A loaded")
        
        print("[Background] Loading t-SNE 3D coordinates...")
        X_3d_train = np.load(TSNE_3D_PATH).astype(np.float32)
        print(f"√ [Background] t-SNE 3D coordinates: shape={X_3d_train.shape}")
        
        print("[Background] Loading training flare labels...")
        y_labels_train = np.load(TSNE_LABELS_PATH, allow_pickle=True)
        is_fl_train_raw = (y_labels_train != 'No Flare').astype(bool)
        print(f"√ [Background] {is_fl_train_raw.sum():,}/{len(is_fl_train_raw):,} train samples are flares")
        
        SCALER_A_PATH = os.path.join(TSNE_PARENT_DIR, "scaler_A.pkl")
        if os.path.exists(SCALER_A_PATH):
            scaler_A = joblib.load(SCALER_A_PATH)
            print(f"√ [Background] scaler_A loaded from {SCALER_A_PATH}")
        else:
            print(f"⚠ [Background] scaler_A.pkl NOT FOUND - fit needed from training raw features")
            scaler_A = None
        
        if scaler_A is not None:
            print(f"[Background] Building KNN index (K={K_VAL})...")
            knn_index = NearestNeighbors(n_neighbors=K_VAL, n_jobs=4)
            knn_index.fit(X_3d_train)
            print(f"√ [Background] KNN index built ({X_3d_train.shape[0]:,} points)")
        
        del X_3d_train; import gc; gc.collect()
        
    except Exception as e:
        print(f"× [Background] KNN pre-filter setup failed: {e}")
        mapper_A = None; scaler_A = None; knn_index = None; is_fl_train_raw = None

    # 星历定期更新记录（12小时）
    last_fleet_update = time.time()

    while True:
        try:
            update_hmi_cache()

            # 每隔 12 小时在后台线程重新同步 Horizons API
            if time.time() - last_fleet_update > 43200:
                print("[Background] Running periodic JPL Horizons update...")
                threading.Thread(target=refresh_fleet_positions, daemon=True).start()
                last_fleet_update = time.time()

            if check_data_gap(INPUT_CSV, MAX_GAP_HOURS).get('needs_download') and AUTO_DOWNLOAD:
                if _download_lock.acquire(blocking=False):
                    try: 
                        print(f"[{datetime.utcnow()}] [Background] Data outdated. Starting download script...")
                        success = run_download_script(DOWNLOAD_SCRIPT, DOWNLOAD_TIMEOUT)
                        print(f"[{datetime.utcnow()}] [Background] Download finished. Success: {success}")
                    except Exception as e:
                        print(f"× [Download Error] {e}")
                    finally: _download_lock.release()

            if os.path.exists(INPUT_CSV):
                csv_mtime = datetime.utcfromtimestamp(os.path.getmtime(INPUT_CSV))
                if last_update_time is None or (datetime.utcnow() - last_update_time) > timedelta(minutes=5) or csv_mtime > last_update_time:
                    print("[Background] Running 7-seed ensemble inference...")

                    # ⭐ CHANGED: 推理前先切最近 N 天；切片失败则退回整份 CSV
                    rt_csv = slice_recent_csv(INPUT_CSV, REALTIME_WINDOW_DAYS) or INPUT_CSV

                    with _predict_lock:
                        result_tf = predict_from_csv(rt_csv, models, scaler, top_feats) if models else {"error": "Models not loaded"}

                    tf_preds = []
                    if not isinstance(result_tf, dict):
                        for _, row in result_tf.iterrows():
                            raw_id, id_source = int(row['NOAA_ID']), row.get('ID_SOURCE', 'noaa')
                            display_id = raw_id - HARP_OFFSET if id_source == 'harp' else raw_id
                            ts_obj, hr_obj = row['Timestamp'], row['Hour']
                            ts_str = ts_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(ts_obj) else ''
                            hr_str = hr_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(hr_obj) else ''
                            prob_cal = float(row['Flare_Prob_24h'])
                            prob_raw = float(row.get('Flare_Prob_24h_raw', prob_cal))

                            tf_preds.append({
                                "noaa_id": display_id, "id_source": id_source,
                                "display_label": f"HARP {display_id}" if id_source == 'harp' else f"AR {display_id}",
                                "timestamp": ts_str, "hour": hr_str,
                                "probability": prob_cal,
                                "probability_raw": prob_raw,
                                "risk_level": assign_risk_tier(prob_cal),
                                "is_padded": bool(row['is_padded'])
                            })

                    lgb_preds = []
                    if lgb_engine is not None:
                        try:
                            with _predict_lock:
                                res_lgb = lgb_engine.predict_from_csv([rt_csv], mode='all', min_risk=None)
                            if res_lgb is not None and not res_lgb.empty:
                                res_lgb = res_lgb.copy()
                                # [2026-06-15] 标签与 Transformer 对齐: 用 HARPNUM + NOAA_AR 映射统一 ID，
                                # 支持 HARP-only 活动区并修掉 AR 0，避免前端逐区 "Waiting for data"。
                                # harp_to_noaa 与 predict_from_csv (transformer) 用同一份切片 CSV 构建。
                                df_map = pd.read_csv(rt_csv, low_memory=False)
                                df_map['NOAA_AR_val'] = pd.to_numeric(df_map.get('NOAA_AR', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
                                df_map['HARPNUM_val'] = pd.to_numeric(df_map.get('HARPNUM', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
                                harp_to_noaa = df_map[df_map['NOAA_AR_val'] > 0].groupby('HARPNUM_val')['NOAA_AR_val'].last().to_dict()

                                if 'is_padded' not in res_lgb.columns:
                                    res_lgb['is_padded'] = False  # 兼容旧版引擎(无 is_padded 列)
                                res_lgb['harp_val'] = pd.to_numeric(res_lgb['harpnum'], errors='coerce').fillna(0).astype(int)
                                res_lgb['noaa_raw'] = pd.to_numeric(res_lgb['ar_num'], errors='coerce').fillna(0).astype(int)

                                # 与 transformer 的 assign_id 同一套优先级: harp→noaa 映射 > noaa > harp
                                def _assign_master(row):
                                    h_val, n_val = row['harp_val'], row['noaa_raw']
                                    if h_val > 0 and h_val in harp_to_noaa: return harp_to_noaa[h_val], 'noaa'
                                    elif n_val > 0: return n_val, 'noaa'
                                    elif h_val > 0: return h_val, 'harp'
                                    else: return -1, 'unknown'
                                assigned = res_lgb.apply(_assign_master, axis=1)
                                res_lgb['master_id']  = assigned.apply(lambda x: x[0])
                                res_lgb['master_src'] = assigned.apply(lambda x: x[1])
                                res_lgb = res_lgb[res_lgb['master_id'] > 0]

                                if not res_lgb.empty:
                                    res_lgb['prob']     = pd.to_numeric(res_lgb['calibrated_prob_pct'], errors='coerce') / 100.0
                                    res_lgb['prob_raw'] = pd.to_numeric(res_lgb['raw_prob_pct'], errors='coerce') / 100.0
                                    res_lgb['hour']     = pd.to_datetime(res_lgb['timestamp']).dt.floor('H')
                                    agg = res_lgb.groupby(['master_id', 'master_src', 'hour']).agg(
                                        prob=('prob', 'mean'),
                                        prob_raw=('prob_raw', 'mean'),
                                        timestamp=('timestamp', 'last'),
                                        is_padded=('is_padded', 'max')).reset_index()
                                    for _, row in agg.iterrows():
                                        prob_cal = float(row['prob'])
                                        ts_obj = pd.to_datetime(row['timestamp']); hr_obj = row['hour']
                                        mid, src = int(row['master_id']), row['master_src']
                                        lgb_preds.append({
                                            "noaa_id": mid, "id_source": src,
                                            "display_label": f"HARP {mid}" if src == 'harp' else f"AR {mid}",
                                            "timestamp": ts_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(ts_obj) else '',
                                            "hour": hr_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(hr_obj) else '',
                                            "probability": prob_cal,
                                            "probability_raw": float(row['prob_raw']),
                                            "risk_level": assign_risk_tier(prob_cal),
                                            "is_padded": bool(row['is_padded'])
                                        })
                        except Exception as e:
                            print(f"× [Background] LGBM inference error: {e}"); lgb_preds = []

                    # ⭐ NEW: 清理本轮临时切片(下一轮 slice 开头也会兜底清理残留)
                    if rt_csv != INPUT_CSV:
                        try: os.unlink(rt_csv)
                        except OSError: pass

                    with _predict_lock:
                        cached_predictions["transformer"] = tf_preds
                        cached_predictions["lightgbm"] = lgb_preds
                        last_update_time = datetime.utcnow()

                    # ⭐ 持久化到 history/ 分片（供 /api/history/* 查询）
                    try:
                        _persist_predictions(tf_preds, 'transformer')
                        _persist_predictions(lgb_preds, 'lightgbm')
                    except Exception as e:
                        print(f"× [Background] Persist error: {e}")

                    tier_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
                    for p in tf_preds:
                        tier_counts[p['risk_level']] += 1
                    print(f"√ [Background] 7-seed predictions updated: {len(tf_preds)} samples")
                    print(f"  Tier dist: LOW={tier_counts['low']}, MED={tier_counts['medium']}, HIGH={tier_counts['high']}, CRIT={tier_counts['critical']}")
        except Exception as e: print(f"× [Background] Worker error: {e}")
        time.sleep(30)

_bg_thread = threading.Thread(target=background_worker, daemon=True)
_bg_thread.start()


# ═════════════════════════════════════════════════════════════════════════════
#  历史预测持久化 + 查询 API（Sprint 1）
# ═════════════════════════════════════════════════════════════════════════════
HISTORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history')
os.makedirs(HISTORY_DIR, exist_ok=True)
_history_lock = threading.Lock()


def _history_path(day, model):
    return os.path.join(HISTORY_DIR, f"{day.isoformat()}_{model}.parquet")


def _persist_predictions(preds, model):
    if not preds:
        return
    df_new = pd.DataFrame(preds)
    if df_new.empty or 'timestamp' not in df_new.columns:
        return
    df_new['timestamp'] = pd.to_datetime(df_new['timestamp'], errors='coerce', utc=False)
    df_new = df_new.dropna(subset=['timestamp'])
    if df_new.empty:
        return
    df_new['_day'] = df_new['timestamp'].dt.date
    with _history_lock:
        for day, group in df_new.groupby('_day'):
            group = group.drop(columns=['_day'])
            path = _history_path(day, model)
            if os.path.exists(path):
                try:
                    df_old = pd.read_parquet(path)
                except Exception:
                    df_old = pd.DataFrame()
                combined = pd.concat([df_old, group], ignore_index=True)
            else:
                combined = group
            if 'noaa_id' in combined.columns:
                combined = combined.drop_duplicates(subset=['timestamp', 'noaa_id'], keep='last')
            else:
                combined = combined.drop_duplicates(subset=['timestamp'], keep='last')
            combined = combined.sort_values('timestamp')
            combined.to_parquet(path, index=False, compression='snappy')


def _load_history_range(start_ts, end_ts, model):
    if model not in ('transformer', 'lightgbm'):
        return pd.DataFrame()
    dfs = []
    day = start_ts.date()
    while day <= end_ts.date():
        path = _history_path(day, model)
        if os.path.exists(path):
            try:
                dfs.append(pd.read_parquet(path))
            except Exception:
                pass
        day += timedelta(days=1)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])
    return df[(df['timestamp'] >= start_ts) & (df['timestamp'] <= end_ts)].sort_values('timestamp')


def _parse_iso(s):
    if not s:
        return None
    try:
        s = s.replace('Z', '+00:00')
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is not None:
            # 统一转 UTC 后去掉时区标记（parquet 存的是 naive UTC），
            # astimezone(tz=None) 会转成服务器本地时区，在非 UTC 机器上偏移
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except Exception:
        return None


@app.route('/api/history/available_range')
def history_available_range():
    """扫描 history/ 目录得到每个 model 的最早/最晚日期"""
    from flask import request
    model = request.args.get('model', 'transformer')
    if model not in ('transformer', 'lightgbm'):
        return jsonify({"success": False, "error": "invalid model"}), 400
    import glob
    pattern = os.path.join(HISTORY_DIR, f"*_{model}.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        return jsonify({"success": True, "model": model, "earliest": None, "latest": None, "days": 0})
    # 文件名 YYYY-MM-DD_<model>.parquet
    earliest = os.path.basename(files[0]).split('_')[0]
    latest   = os.path.basename(files[-1]).split('_')[0]
    return jsonify({
        "success": True,
        "model": model,
        "earliest": earliest,
        "latest": latest,
        "days": len(files),
    })


@app.route('/api/history/at')
def history_at():
    from flask import request
    time_s = request.args.get('time')
    model = request.args.get('model', 'transformer')
    tol_min = int(request.args.get('tolerance_min', 12))
    center = _parse_iso(time_s)
    if not center:
        return jsonify({"success": False, "error": "invalid time"}), 400
    start = center - timedelta(minutes=tol_min)
    end = center + timedelta(minutes=tol_min)
    df = _load_history_range(start, end, model)
    if df.empty:
        return jsonify({"success": True, "count": 0, "time": center.isoformat(), "predictions": []})
    df['_delta'] = (df['timestamp'] - center).abs()
    df = df.sort_values('_delta').drop_duplicates(subset=['noaa_id'], keep='first')
    df = df.drop(columns=['_delta']).sort_values('noaa_id')
    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    if 'hour' in df.columns:
        df['hour'] = pd.to_datetime(df['hour'], errors='coerce').dt.strftime('%Y-%m-%dT%H:%M:%S').fillna('')
    return jsonify({
        "success": True,
        "time": center.isoformat(),
        "model": model,
        "count": len(df),
        "predictions": df.to_dict(orient='records')
    })


@app.route('/api/history/context')
def history_context():
    from flask import request
    time_s = request.args.get('time')
    model = request.args.get('model', 'transformer')
    hours = int(request.args.get('hours', 24))
    center = _parse_iso(time_s)
    if not center:
        return jsonify({"success": False, "error": "invalid time"}), 400
    start = center - timedelta(hours=hours)
    end = center + timedelta(hours=hours)
    df = _load_history_range(start, end, model)
    predictions = []
    if not df.empty:
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
        if 'hour' in df.columns:
            df['hour'] = pd.to_datetime(df['hour'], errors='coerce').dt.strftime('%Y-%m-%dT%H:%M:%S').fillna('')
        predictions = df.to_dict(orient='records')
    # 实际耀斑事件——用 SWPC edited_events（跟 /api/recent_flares 同一数据源），
    # 覆盖历史比 xray-flares-7-day 长得多，AR 编号 = region + 10000
    flares = []
    try:
        events = requests.get('https://services.swpc.noaa.gov/json/edited_events.json', timeout=10).json()
        for ev in events:
            if ev.get('type') != 'XRA': continue
            cls = str(ev.get('particulars1') or '').strip()
            if not cls or cls[0] not in ('M', 'X'): continue
            max_dt = ev.get('max_datetime') or ''
            if not max_dt: continue
            try:
                mx = datetime.fromisoformat(max_dt.replace('Z', '')).replace(tzinfo=None)
            except Exception:
                continue
            if not (start <= mx <= end): continue
            region_raw = ev.get('region')
            ar_num = None
            try:
                if region_raw is not None and int(region_raw) > 0:
                    ar_num = str(int(region_raw) + 10000)
            except Exception:
                pass
            if max_dt and not max_dt.endswith('Z'): max_dt += 'Z'
            flares.append({
                "max_time": max_dt,
                "max_class": cls,
                "noaa_ar": ar_num,
            })
    except Exception as e:
        print(f"× [history_context] Flare fetch error: {e}")
    # 去重：edited_events 里同一耀斑常有多条记录（多观测站/修订并存），
    # 与 /api/recent_flares 同策略——max_time 按 5 分钟分桶 + 级别首字母作 key
    flares.sort(key=lambda fl: fl['max_time'])
    seen, deduped = set(), []
    for fl in flares:
        t_bin = round(datetime.fromisoformat(fl['max_time'].replace('Z', '+00:00')).timestamp() / 300)
        key = (t_bin, fl['max_class'][0])
        if key not in seen: seen.add(key); deduped.append(fl)
    flares = deduped
    return jsonify({
        "success": True,
        "time": center.isoformat(),
        "window_hours": hours,
        "model": model,
        "predictions": predictions,
        "flares": flares,
    })


@app.route('/api/history/backfill', methods=['POST'])
def history_backfill():
    from flask import request
    global models, scaler, top_feats
    start_s = request.args.get('start')
    if start_s and 'T' not in start_s:
        start_s = start_s + 'T00:00:00Z'
    start_dt = _parse_iso(start_s)
    if not start_dt:
        return jsonify({"success": False, "error": "invalid start (YYYY-MM-DD)"}), 400
    if not os.path.exists(INPUT_CSV):
        return jsonify({"success": False, "error": "INPUT_CSV not found"}), 500
    days_back = int((datetime.utcnow() - start_dt).total_seconds() / 86400) + 2
    rt_csv = slice_recent_csv(INPUT_CSV, days_back) or INPUT_CSV
    stats = {"transformer": 0}
    if models:
        try:
            with _predict_lock:
                result_tf = predict_from_csv(rt_csv, models, scaler, top_feats)
            if not isinstance(result_tf, dict):
                tf_preds = []
                for _, row in result_tf.iterrows():
                    raw_id, id_source = int(row['NOAA_ID']), row.get('ID_SOURCE', 'noaa')
                    display_id = raw_id - HARP_OFFSET if id_source == 'harp' else raw_id
                    ts_obj = row['Timestamp']
                    if pd.notnull(ts_obj) and ts_obj < start_dt:
                        continue
                    hr_obj = row['Hour']
                    prob_cal = float(row['Flare_Prob_24h'])
                    tf_preds.append({
                        "noaa_id": display_id, "id_source": id_source,
                        "display_label": f"HARP {display_id}" if id_source == 'harp' else f"AR {display_id}",
                        "timestamp": ts_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(ts_obj) else '',
                        "hour": hr_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(hr_obj) else '',
                        "probability": prob_cal,
                        "probability_raw": float(row.get('Flare_Prob_24h_raw', prob_cal)),
                        "risk_level": assign_risk_tier(prob_cal),
                        "is_padded": bool(row.get('is_padded', False)),
                    })
                _persist_predictions(tf_preds, 'transformer')
                stats["transformer"] = len(tf_preds)
        except Exception as e:
            print(f"× [Backfill] Transformer error: {e}")

    # ⭐ LightGBM 全量回填（复用后台循环的处理逻辑）
    # 如果 rt_csv 被后台循环的 slice_recent_csv 清理了，重新切一次
    if lgb_engine is not None:
        if rt_csv != INPUT_CSV and not os.path.exists(rt_csv):
            print(f"[Backfill] rt_csv missing (被后台清理了)，重新切片")
            rt_csv = slice_recent_csv(INPUT_CSV, days_back) or INPUT_CSV
        try:
            with _predict_lock:
                res_lgb = lgb_engine.predict_from_csv([rt_csv], mode='all', min_risk=None)
            if res_lgb is not None and not res_lgb.empty:
                res_lgb = res_lgb.copy()
                df_map = pd.read_csv(rt_csv, low_memory=False)
                df_map['NOAA_AR_val'] = pd.to_numeric(df_map.get('NOAA_AR', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
                df_map['HARPNUM_val'] = pd.to_numeric(df_map.get('HARPNUM', pd.Series(dtype=float)), errors='coerce').fillna(0).astype(int)
                harp_to_noaa = df_map[df_map['NOAA_AR_val'] > 0].groupby('HARPNUM_val')['NOAA_AR_val'].last().to_dict()

                if 'is_padded' not in res_lgb.columns:
                    res_lgb['is_padded'] = False
                res_lgb['harp_val'] = pd.to_numeric(res_lgb['harpnum'], errors='coerce').fillna(0).astype(int)
                res_lgb['noaa_raw'] = pd.to_numeric(res_lgb['ar_num'], errors='coerce').fillna(0).astype(int)

                def _assign_master(row):
                    h_val, n_val = row['harp_val'], row['noaa_raw']
                    if h_val > 0 and h_val in harp_to_noaa: return harp_to_noaa[h_val], 'noaa'
                    elif n_val > 0: return n_val, 'noaa'
                    elif h_val > 0: return h_val, 'harp'
                    else: return -1, 'unknown'
                assigned = res_lgb.apply(_assign_master, axis=1)
                res_lgb['master_id']  = assigned.apply(lambda x: x[0])
                res_lgb['master_src'] = assigned.apply(lambda x: x[1])
                res_lgb = res_lgb[res_lgb['master_id'] > 0]
                res_lgb['ts_parsed'] = pd.to_datetime(res_lgb['timestamp'], errors='coerce')
                res_lgb = res_lgb[res_lgb['ts_parsed'] >= start_dt]

                if not res_lgb.empty:
                    res_lgb['prob']     = pd.to_numeric(res_lgb['calibrated_prob_pct'], errors='coerce') / 100.0
                    res_lgb['prob_raw'] = pd.to_numeric(res_lgb['raw_prob_pct'], errors='coerce') / 100.0
                    res_lgb['hour']     = res_lgb['ts_parsed'].dt.floor('H')
                    agg = res_lgb.groupby(['master_id', 'master_src', 'hour']).agg(
                        prob=('prob', 'mean'),
                        prob_raw=('prob_raw', 'mean'),
                        timestamp=('timestamp', 'last'),
                        is_padded=('is_padded', 'max')).reset_index()
                    lgb_preds = []
                    for _, row in agg.iterrows():
                        prob_cal = float(row['prob'])
                        ts_obj = pd.to_datetime(row['timestamp']); hr_obj = row['hour']
                        mid, src = int(row['master_id']), row['master_src']
                        lgb_preds.append({
                            "noaa_id": mid, "id_source": src,
                            "display_label": f"HARP {mid}" if src == 'harp' else f"AR {mid}",
                            "timestamp": ts_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(ts_obj) else '',
                            "hour": hr_obj.strftime('%Y-%m-%dT%H:%M:%S') if pd.notnull(hr_obj) else '',
                            "probability": prob_cal,
                            "probability_raw": float(row['prob_raw']),
                            "risk_level": assign_risk_tier(prob_cal),
                            "is_padded": bool(row['is_padded']),
                        })
                    _persist_predictions(lgb_preds, 'lightgbm')
                    stats["lightgbm"] = len(lgb_preds)
        except Exception as e:
            print(f"× [Backfill] LightGBM error: {e}")

    if rt_csv != INPUT_CSV:
        try: os.unlink(rt_csv)
        except OSError: pass
    return jsonify({
        "success": True,
        "start": start_dt.isoformat(),
        "persisted": stats,
        "note": "Transformer + LightGBM 均已回填",
    })


if __name__ == '__main__':
    print("Flask server starting (7-seed Ensemble + Horizons mode)...")
    app.run(host='0.0.0.0', port=5000, debug=False)

