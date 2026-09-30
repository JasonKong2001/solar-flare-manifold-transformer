# %% [markdown]
# # P-TAH Realtime Predictor
#
# 基于 artifacts/ 的自包含实时太阳耀斑预测模块
# Physics-guided feature-based LightGBM (bundle format_version >= 3)
#
# **运行时依赖**: lightgbm, numpy, pandas, drms
# **无需**: PyTorch, sklearn, onnxruntime

# %% [markdown]
# ## Cell 1: 导入 + Artifact 加载

# %%
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import lightgbm as lgb
import numpy as np
import pandas as pd


def _resolve_artifact_path(artifact_dir: Path, rel_path: Union[str, Path],
                           output_dir: Optional[Union[str, Path]] = None) -> Path:
    rel_path = Path(rel_path)
    candidates = [(artifact_dir / rel_path).resolve()]
    if output_dir is not None:
        candidates.append((Path(output_dir) / rel_path.name).resolve())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Artifact not found: {rel_path}")


def apply_serialized_calibrator(scores: np.ndarray,
                                calibrator: Optional[Dict]) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    if not calibrator:
        return scores

    cal_type = str(calibrator.get('type', 'none')).lower()
    if cal_type == 'none':
        return scores

    if cal_type == 'platt':
        lower, upper = calibrator.get('clip_bounds', [1e-7, 1 - 1e-7])
        clipped = np.clip(scores.astype(np.float64), float(lower), float(upper))
        logits = np.log(clipped / (1.0 - clipped))
        z = float(calibrator['coef']) * logits + float(calibrator['intercept'])
        probs = 1.0 / (1.0 + np.exp(-z))
        return np.clip(probs, 0.0, 1.0).astype(np.float32)

    if cal_type == 'isotonic':
        x = np.asarray(calibrator.get('x_thresholds', []), dtype=np.float64)
        y = np.asarray(calibrator.get('y_thresholds', []), dtype=np.float64)
        if x.size == 0 or y.size == 0:
            return scores
        probs = np.interp(scores.astype(np.float64), x, y, left=y[0], right=y[-1])
        return np.clip(probs, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unsupported calibrator type: {cal_type}")


def load_artifacts(artifact_dir: Union[str, Path], output_dir: Optional[Union[str, Path]] = None):
    """加载 manifest + scalers + calibrator + fold metadata，返回配置 dict。

    仅支持 physics-guided feature-based bundle (format_version >= 3,
    bundle_type == 'ptah_physics_feature_lgbm')。旧 hybrid bundle 会明确报错。
    """
    artifact_dir = Path(artifact_dir)
    with open(artifact_dir / 'manifest.json', 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    bundle_type = str(manifest.get('bundle_type', ''))
    if bundle_type != 'ptah_physics_feature_lgbm':
        raise ValueError(
            f"Unsupported bundle_type={bundle_type!r}. This predictor only loads "
            f"'ptah_physics_feature_lgbm' bundles (format_version >= 3)."
        )
    if 'tcn_onnx' in manifest.get('paths', {}):
        raise ValueError(
            "Manifest contains legacy 'paths.tcn_onnx'; hybrid TCN bundles are no "
            "longer supported. Re-export the bundle from the current training script."
        )

    with open(artifact_dir / manifest['paths']['scalers_json'], 'r', encoding='utf-8') as f:
        scalers = json.load(f)

    features = sorted(scalers['features'], key=lambda x: int(x['index']))
    raw_names = [item['name'] for item in features]
    if raw_names != manifest['feature_names']['raw']:
        raise ValueError("scaler feature order mismatch with manifest")

    paths_cfg = manifest.get('paths', {})
    lgbm_cfg = manifest.get('lightgbm', {})

    # 解析 LightGBM 路径与逐折 keep_idx
    lgbm_paths = []
    fold_specs = []
    fold_entries = lgbm_cfg.get('folds', [])
    if fold_entries:
        for i, entry in enumerate(fold_entries):
            rel = entry.get('model_file')
            if rel is None:
                legacy_files = paths_cfg.get('lgbm_model_files', [])
                if i >= len(legacy_files):
                    raise KeyError("manifest missing LightGBM model path for fold")
                rel = legacy_files[i]
            lgbm_paths.append(_resolve_artifact_path(artifact_dir, rel, output_dir))
            keep_idx = entry.get('keep_idx', manifest.get('keep_col_idx'))
            fold_specs.append({
                'fold': int(entry.get('fold', i + 1)),
                'model_file': str(rel),
                'keep_idx': keep_idx,
                'feature_names': entry.get('feature_names'),
            })
    else:
        legacy_files = paths_cfg.get('lgbm_model_files', [])
        if not legacy_files:
            raise KeyError("manifest missing paths.lgbm_model_files")
        legacy_keep_idx = manifest.get('keep_col_idx')
        legacy_feature_names = (
            manifest.get('feature_names', {}).get('final')
            or manifest.get('feature_names', {}).get('fused')
        )
        for i, rel in enumerate(legacy_files):
            lgbm_paths.append(_resolve_artifact_path(artifact_dir, rel, output_dir))
            fold_specs.append({
                'fold': i + 1,
                'model_file': str(rel),
                'keep_idx': legacy_keep_idx,
                'feature_names': legacy_feature_names,
            })

    calibrator = {'type': lgbm_cfg.get('calibrator_type', 'none')}
    calibrator_rel = paths_cfg.get('calibrator_json')
    if calibrator_rel:
        with open(_resolve_artifact_path(artifact_dir, calibrator_rel, output_dir), 'r', encoding='utf-8') as f:
            calibrator = json.load(f)
    elif calibrator['type'] != 'none':
        raise FileNotFoundError("calibrator_json missing but manifest requires calibrated inference")

    return {
        'manifest': manifest,
        'scaler_features': features,
        'raw_names': raw_names,
        'lgbm_paths': lgbm_paths,
        'fold_specs': fold_specs,
        'calibrator': calibrator,
        'artifact_dir': artifact_dir,
    }


# %% [markdown]
# ## Cell 2: DRMS 数据获取

# %%
SERIES_NAME_DEFAULT = "hmi.sharp_cea_720s_nrt"
SHARP_KEYS_DEFAULT = [
    'T_REC', 'HARPNUM', 'NOAA_AR', 'USFLUX', 'TOTUSJH', 'TOTBSQ', 'TOTPOT',
    'TOTUSJZ', 'ABSNJZH', 'SAVNCPP', 'AREA_ACR', 'TOTFZ', 'MEANPOT', 'R_VALUE',
    'EPSZ', 'SHRGT45', 'MEANSHR', 'MEANGAM', 'MEANGBT', 'MEANGBZ', 'MEANGBH',
    'MEANJZH', 'TOTFY', 'MEANJZD', 'MEANALP', 'TOTFX', 'EPSY', 'EPSX',
]


def _strip_xy_suffix(name: str) -> str:
    return name[:-2] if isinstance(name, str) and name.endswith(('_x', '_y')) else name


def _candidate_source_columns(target: str) -> List[str]:
    if target.endswith(('_x', '_y')):
        return [target, _strip_xy_suffix(target)]
    return [target, f'{target}_y', f'{target}_x']


def _build_runtime_fetch_keys(raw_names: Sequence[str],
                              cfg: Dict,
                              manifest_keys: Optional[Sequence[str]] = None) -> List[str]:
    keys: List[str] = []
    seen = set()

    def _add(name: Optional[str]):
        if not name:
            return
        if name not in seen:
            seen.add(name)
            keys.append(name)

    _add(cfg.get('TIME_COL'))
    _add(cfg.get('AR_COL'))
    _add(cfg.get('HARPNUM_COL'))
    for name in cfg.get('LONGITUDE_COLS', []):
        _add(name)
    for name in manifest_keys or []:
        _add(name)
    for feat in raw_names:
        _add(_strip_xy_suffix(feat))

    return keys


def _prepare_input_frame(df: pd.DataFrame,
                         cfg: Dict,
                         expected_raw_names: Sequence[str]) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    frame = df.copy()
    time_col = cfg['TIME_COL']
    ar_col = cfg['AR_COL']
    harp_col = cfg['HARPNUM_COL']

    if 'timestamp' not in frame.columns and time_col not in frame.columns:
        raise KeyError(f"Missing required time column: '{time_col}' or 'timestamp'")
    missing_meta = [c for c in [ar_col, harp_col] if c not in frame.columns]
    if missing_meta:
        raise KeyError(f"Missing required metadata columns: {missing_meta}")

    y_cols = [c for c in frame.columns if c.endswith('_y')]
    if y_cols:
        x_drops = [c[:-2] + '_x' for c in y_cols if (c[:-2] + '_x') in frame.columns]
        if x_drops:
            frame = frame.drop(columns=x_drops, errors='ignore')
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()

    alias_log: List[Tuple[str, str]] = []
    for target in expected_raw_names:
        if target in frame.columns:
            continue
        for source in _candidate_source_columns(target):
            if source != target and source in frame.columns:
                frame[target] = frame[source]
                alias_log.append((target, source))
                break

    return frame, alias_log


def _validate_expected_raw_columns(frame: pd.DataFrame,
                                   raw_names: Sequence[str],
                                   context: str) -> None:
    missing = [name for name in raw_names if name not in frame.columns]
    if missing:
        preview = ', '.join(missing[:12])
        more = '' if len(missing) <= 12 else f' ... (+{len(missing) - 12} more)'
        raise ValueError(f"{context}: missing required raw feature columns: {preview}{more}")


def fetch_sharp_data(start_time: datetime, end_time: datetime,
                     harpnum=None, email: str = '账户', # 放到jupyter中记得加入账号
                     series_name: str = SERIES_NAME_DEFAULT,
                     keys: Sequence[str] = SHARP_KEYS_DEFAULT) -> pd.DataFrame:
    import drms
    client = drms.Client(email=email)
    s = start_time.strftime('%Y.%m.%d_%H:%M:%S')
    e = end_time.strftime('%Y.%m.%d_%H:%M:%S')
    q = f"{series_name}[{harpnum}][{s}-{e}]" if harpnum else f"{series_name}[][{s}-{e}]"
    result = client.query(q, key=list(keys))
    if result is None or len(result) == 0:
        return pd.DataFrame()
    return result.drop_duplicates(subset=['T_REC', 'HARPNUM']).copy()


# %% [markdown]
# ## Cell 3: 数据清洗 + 特征变换 (纯函数)

# %%
def _log_modulus(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _parse_timestamp(value) -> Optional[datetime]:
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        dt = value if isinstance(value, datetime) else value.to_pydatetime()
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    text = str(value)
    try:
        return datetime.strptime(text.replace('_TAI', '').replace('_', ' '), '%Y.%m.%d %H:%M:%S')
    except ValueError:
        pass
    try:
        return pd.to_datetime(text).to_pydatetime()
    except Exception:
        return None


def clean_sharp_data(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """清洗原始 SHARP 数据，等价于训练脚本的 _clean_for_inference。"""
    if df is None or len(df) == 0:
        return pd.DataFrame()
    frame = df.copy()

    # 解析时间戳
    time_col, ar_col, harp_col = cfg['TIME_COL'], cfg['AR_COL'], cfg['HARPNUM_COL']
    if 'timestamp' not in frame.columns and time_col not in frame.columns:
        raise KeyError(f"Missing required time column: '{time_col}' or 'timestamp'")
    if ar_col not in frame.columns:
        raise KeyError(f"Missing required AR column: '{ar_col}'")
    if harp_col not in frame.columns:
        raise KeyError(f"Missing required HARPNUM column: '{harp_col}'")

    # 训练端始终从 TIME_COL 解析 timestamp；推理端在 TIME_COL 存在时保持同样优先级。
    if time_col in frame.columns:
        frame['timestamp'] = frame[time_col].apply(_parse_timestamp)
    else:
        frame['timestamp'] = frame['timestamp'].apply(_parse_timestamp)
    frame = frame.dropna(subset=['timestamp']).copy()
    if frame.empty:
        return frame

    # 重复列处理
    y_cols = [c for c in frame.columns if c.endswith('_y')]
    if y_cols:
        x_drops = [c[:-2] + '_x' for c in y_cols if (c[:-2] + '_x') in frame.columns]
        frame = frame.drop(columns=x_drops, errors='ignore')
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()

    # 关键列数值强转
    critical = [c for c in ['USFLUX', 'TOTPOT', 'TOTUSJH'] if c in frame.columns]
    for c in critical:
        frame[c] = pd.to_numeric(frame[c], errors='coerce')
    if critical:
        frame = frame.dropna(subset=critical)
    # [2026-06-15] 放宽: 不再只保留 NOAA_AR>0。harp-only 区(NOAA_AR=0 但 HARPNUM>0)
    # 也保留——下游按 [NOAA_AR, HARPNUM] 分组，只要有一个有效区标识即可。
    if ar_col in frame.columns:
        ar_vals = pd.to_numeric(frame[ar_col], errors='coerce').fillna(0)
        harp_vals0 = (pd.to_numeric(frame[harp_col], errors='coerce').fillna(0)
                      if harp_col in frame.columns else ar_vals)
        frame = frame.loc[(ar_vals != 0) | (harp_vals0 != 0)].copy()

    # 非数值列转换
    ignore = {'timestamp', time_col, ar_col, harp_col, '_bk', 'source_file'}
    for c in [col for col in frame.columns if col not in ignore]:
        if not pd.api.types.is_numeric_dtype(frame[c]):
            frame[c] = frame[c].replace('Invalid KeyLink', np.nan)
            frame[c] = pd.to_numeric(frame[c], errors='coerce')

    # Inf → NaN，与训练端一致
    numeric_cols_all = frame.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols_all:
        frame[numeric_cols_all] = frame[numeric_cols_all].replace([np.inf, -np.inf], np.nan)

    # [2026-06-15] 放宽: 保留 harp-only 区；仅剔除 NOAA_AR 与 HARPNUM 同时无效/为0 的行。
    frame[ar_col] = pd.to_numeric(frame[ar_col], errors='coerce')
    frame[harp_col] = pd.to_numeric(frame[harp_col], errors='coerce')
    _ar0 = frame[ar_col].fillna(0)
    _harp0 = frame[harp_col].fillna(0)
    frame = frame.loc[(_ar0 != 0) | (_harp0 != 0)].copy()
    if frame.empty:
        return frame
    frame[harp_col] = pd.to_numeric(frame[harp_col], errors='coerce')

    # 经度过滤
    lon_cols = [c for c in cfg['LONGITUDE_COLS'] if c in frame.columns]
    if lon_cols:
        mask = np.zeros(len(frame), dtype=bool)
        for c in lon_cols:
            frame[c] = pd.to_numeric(frame[c], errors='coerce')
            mask |= frame[c].abs() > cfg['LONGITUDE_THRESHOLD_DEG']
        frame = frame.loc[~mask].copy()
    if frame.empty:
        return frame

    # -9999 → NaN, 插值, 长缺失剔除
    # 与训练端一致：HARPNUM 也参与 -9999 处理和活动区内插值。
    num_cols = [c for c in frame.select_dtypes(include=[np.number]).columns
                if c != ar_col]
    for c in num_cols:
        frame[c] = frame[c].replace(-9999, np.nan)

    key_cols = [c for c in ['USFLUX', 'TOTUSJH', 'TOTPOT', 'AREA_ACR'] if c in frame.columns]
    groups = []
    # [2026-06-15] 改: 插值/缺失剔除也按 [ar_col, harp_col] 分组，避免把多个 harp-only
    # 区(NOAA_AR 同为0)混在一起跨区插值污染特征。
    for _, grp in frame.groupby([ar_col, harp_col], sort=False, dropna=False):
        grp = grp.sort_values('timestamp').copy()
        if num_cols:
            grp[num_cols] = grp[num_cols].interpolate(
                method='linear', limit=cfg['SHORT_GAP_LIMIT'], limit_direction='both')
        miss = grp[num_cols].isna().mean(axis=1) if num_cols else pd.Series(0.0, index=grp.index)
        key_miss = grp[key_cols].isna().all(axis=1) if key_cols else pd.Series(False, index=grp.index)
        grp = grp.loc[~((miss >= 0.9) | key_miss)]
        if not grp.empty:
            groups.append(grp)

    if not groups:
        return frame.iloc[0:0].copy()
    return (pd.concat(groups, ignore_index=True)
            .sort_values(['timestamp', ar_col])
            .reset_index(drop=True))


# [2026-04-17] 新增: 按 TIME_RESOLUTION_MINUTES 重采样，保证窗口步长与训练分布一致
def resample_to_cadence(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return frame

    ar_col, harp_col = cfg['AR_COL'], cfg['HARPNUM_COL']
    numeric_cols = [
        c for c in frame.columns
        if c not in {ar_col, harp_col, 'timestamp'}
    ]
    numeric_cols = [
        c for c in numeric_cols if pd.api.types.is_numeric_dtype(frame[c])
    ]
    # [2026-04-17] 修改: pandas 'T' 弃用告警，改用 'min'
    rule = f"{int(cfg['TIME_RESOLUTION_MINUTES'])}min"
    groups = []

    for _, grp in frame.groupby([ar_col, harp_col], sort=False, dropna=False):
        grp = grp.set_index('timestamp')
        grp = grp.loc[~grp.index.duplicated(keep='first')].sort_index()
        if len(grp) < 2:
            groups.append(grp.reset_index())
            continue

        start_ts = grp.index.min()
        end_ts = grp.index.max()
        resampled = grp.resample(rule).asfreq()
        if numeric_cols:
            resampled[numeric_cols] = (
                resampled[numeric_cols]
                .interpolate(
                    method='linear',
                    limit=cfg['SHORT_GAP_LIMIT'],
                    limit_direction='both',
                )
                .ffill()
                .bfill()
            )
        resampled[[ar_col, harp_col]] = resampled[[ar_col, harp_col]].ffill().bfill()
        resampled = resampled.loc[(resampled.index >= start_ts) & (resampled.index <= end_ts)]
        groups.append(resampled.reset_index())

    if not groups:
        return frame.iloc[0:0].copy()
    return (pd.concat(groups, ignore_index=True)
            .sort_values(['timestamp', ar_col])
            .reset_index(drop=True))


def transform_features(frame: pd.DataFrame, raw_names: List[str],
                       medians: np.ndarray, log_mask: np.ndarray,
                       loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """纯 numpy 特征变换，返回 (n_rows, n_features)。"""
    out = np.empty((len(frame), len(raw_names)), dtype=np.float32)
    for i, feat in enumerate(raw_names):
        if feat not in frame.columns:
            raise KeyError(f"Missing required raw feature column after cleaning: {feat}")
        col = pd.to_numeric(frame[feat], errors='coerce').to_numpy(dtype=np.float64)
        fill = float(medians[i])
        col = np.nan_to_num(col, nan=fill, posinf=fill, neginf=fill)
        if log_mask[i]:
            col = _log_modulus(col)
        scaled = (col - float(loc[i])) / float(scale[i])
        out[:, i] = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out


# %% [markdown]
# ## Cell 4: 窗口构建 + 特征工程

# %%
def build_windows(frame: pd.DataFrame, raw_names: List[str],
                  feat_matrix: np.ndarray, window_steps: int,
                  obs_hours: float, ar_col: str,
                  harp_col: str, mode: str = 'latest',
                  allow_padding: bool = True, min_obs: int = 2):
    """构建滑动窗口，返回 (samples_info, windows_array)。

    [2026-06-15] 新增 allow_padding: 与 Transformer 端 (flask_api.predict_from_csv)
    一致，对观测数不足 window_steps 的活动区做短序列回填——重复最早一帧补齐到
    window_steps，并在样本里标记 is_padded=True，避免新生/缺帧活动区被整段丢弃。
    min_obs 为允许回填所需的最少真实观测帧数（默认 2，与 Transformer 端一致）。
    """
    mode = str(mode).lower()
    if mode not in {'latest', 'all'}:
        raise ValueError(f"Unsupported mode: {mode}. Use 'latest' or 'all'.")
    max_span = pd.Timedelta(hours=obs_hours * 1.5)
    samples, windows = [], []

    # [2026-06-15] 修复: 按 [ar_col, harp_col] 联合分组（与 resample_to_cadence 一致）。
    # 此前仅按 ar_col 分组，harp-only 活动区 NOAA_AR 都为 0，会被并进同一个 ar=0 大组，
    # 组内不同 HARP 交错排列，窗口内 HARP 唯一性检查必然失败 -> 0 窗口、整段消失。
    for _, grp in frame.groupby([ar_col, harp_col], sort=False, dropna=False):
        n = len(grp)
        idx = grp.index.to_numpy()
        ts_list = grp['timestamp'].tolist()
        harp_vals = pd.to_numeric(grp[harp_col], errors='coerce') if harp_col in grp.columns else pd.Series(np.nan, index=grp.index)

        # [2026-06-15] 短序列回填分支：行数不足 window_steps 时不再整段跳过
        if n < window_steps:
            if not allow_padding or n < min_obs:
                continue
            # 仅取与最新一帧同 HARP 的尾部连续帧，保证窗口内 HARP 唯一
            last_harp = harp_vals.iloc[-1]
            if pd.isna(last_harp):
                continue
            keep = (harp_vals == last_harp).to_numpy()
            false_pos = np.where(~keep)[0]
            start_pos = int(false_pos[-1] + 1) if len(false_pos) else 0
            sel_idx = idx[start_pos:]
            sel_ts = ts_list[start_pos:]
            avail = len(sel_idx)
            if avail < min_obs:
                continue
            if sel_ts[-1] - sel_ts[0] > max_span:
                continue
            w_real = feat_matrix[sel_idx]
            pad_len = window_steps - avail
            # 重复最早一帧回填到序列前端
            w = np.concatenate([np.repeat(w_real[0:1], pad_len, axis=0), w_real], axis=0)
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            windows.append(w)
            samples.append({
                'ar_num': grp[ar_col].iloc[-1],
                'harpnum': int(last_harp),
                'timestamp': sel_ts[-1],
                'is_padded': True,
            })
            continue

        ends = [n - 1] if mode == 'latest' else list(range(window_steps - 1, n))
        for end in ends:
            start = end - window_steps + 1
            if ts_list[end] - ts_list[start] > max_span:
                continue
            win_harps = harp_vals.iloc[start:end + 1]
            if win_harps.isna().any() or win_harps.nunique(dropna=True) != 1:
                continue
            row_idx = idx[start:end + 1]
            w = feat_matrix[row_idx]
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            windows.append(w)
            samples.append({
                'ar_num': grp[ar_col].iloc[end],
                'harpnum': int(win_harps.iloc[0]),
                'timestamp': ts_list[end],
                'is_padded': False,
            })

    if not windows:
        return [], np.empty((0, window_steps, len(raw_names)), dtype=np.float32)
    return samples, np.stack(windows)


def compute_window_stats_batch(windows: np.ndarray) -> np.ndarray:
    """批量统计特征: (batch, steps, feats) → (batch, 8*feats)。"""
    x = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    t = np.arange(x.shape[1], dtype=np.float32)
    t_mean, t_var = float(t.mean()), float(t.var())

    mean_v = x.mean(axis=1)
    max_v = x.max(axis=1)
    min_v = x.min(axis=1)
    std_v = x.std(axis=1)
    latest = x[:, -1, :]
    d1 = np.diff(x, axis=1)
    fd = d1.mean(axis=1) if d1.shape[1] > 0 else np.zeros_like(mean_v)
    d2 = np.diff(x, n=2, axis=1)
    sd = d2.mean(axis=1) if d2.shape[1] > 0 else np.zeros_like(mean_v)
    if t_var > 0:
        cov = (x * t[None, :, None]).mean(axis=1) - mean_v * t_mean
        trend = cov / t_var
    else:
        trend = np.zeros_like(mean_v)

    # 排列: 每个特征 [mean, max, min, std, latest, fd, sd, trend]
    return np.stack([mean_v, max_v, min_v, std_v, latest, fd, sd, trend],
                    axis=2).reshape(x.shape[0], -1).astype(np.float32)


def compute_cycle_batch(timestamps: List[datetime],
                        c24_start: datetime, c25_start: datetime,
                        length_months: int) -> np.ndarray:
    """太阳周期特征: (batch, 4)。"""
    out = np.zeros((len(timestamps), 4), dtype=np.float32)
    for i, ts in enumerate(timestamps):
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts < c25_start:
            cycle, ref = 24, c24_start
        else:
            cycle, ref = 25, c25_start
        dm = (ts.year - ref.year) * 12 + (ts.month - ref.month)
        phase = min(dm / length_months, 1.0)
        out[i] = [cycle, phase, np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
    return out


def compute_cross_batch(stat_feat: np.ndarray, stat_idx: Dict[str, int]) -> np.ndarray:
    """交叉特征: (batch, 5)。"""
    def _i(name):
        return stat_idx.get(name)

    parts = []
    i_ut, i_um = _i('USFLUX_trend'), _i('USFLUX_mean')
    if i_ut is not None and i_um is not None:
        parts.append(np.clip(stat_feat[:, i_ut] / (np.abs(stat_feat[:, i_um]) + 1e-6), -100, 100))
    i_th = _i('TOTUSJH_mean')
    if i_th is not None and i_um is not None:
        parts.append(np.clip(stat_feat[:, i_th] / (np.abs(stat_feat[:, i_um]) + 1e-6), -100, 100))
    i_pt, i_am = _i('TOTPOT_trend'), _i('AREA_ACR_mean')
    if i_pt is not None and i_am is not None:
        parts.append(np.clip(stat_feat[:, i_pt] / (np.abs(stat_feat[:, i_am]) + 1e-6), -100, 100))
    i_gbz, i_gbh = _i('MEANGBZ_max'), _i('MEANGBH_max')
    if i_gbz is not None and i_gbh is not None:
        parts.append(np.sqrt(stat_feat[:, i_gbz] ** 2 + stat_feat[:, i_gbh] ** 2))
    i_shr = _i('MEANSHR_trend')
    if i_shr is not None:
        parts.append(stat_feat[:, i_shr])

    if not parts:
        return np.zeros((stat_feat.shape[0], 0), dtype=np.float32)
    return np.column_stack(parts).astype(np.float32)


# %% [markdown]
# ## Cell 5: PTAHRealtimePredictor

# %%
class PTAHRealtimePredictor:
    """基于 ONNX + LightGBM 原生格式的无 PyTorch 实时预测器。"""

    RESULT_COLS = [
        'ar_num', 'harpnum', 'timestamp',
        'M_flare_prob_pct', 'raw_prob_pct', 'calibrated_prob_pct',
        'probability_mode', 'risk_level', 'alert', 'is_padded',
    ]
    DISPLAY_PROBABILITY_MODES = {'calibrated', 'raw'}
    # [2026-04-17] 新增: 风险等级排序，用于 min_risk 过滤
    RISK_LEVEL_ORDER = {
        '极低 (Very Low)': 0,
        '低 (Low)': 1,
        '中 (Moderate)': 2,
        '高 (High)': 3,
        '极高 (Very High)': 4,
    }

    def __init__(self, artifact_dir: Union[str, Path],
                 output_dir: Optional[Union[str, Path]] = None,
                 drms_email: str = 'jiangjunshen099@gmail.com',
                 display_probability_mode: str = 'calibrated'):
        arts = load_artifacts(artifact_dir, output_dir)
        self.manifest = arts['manifest']
        self.cfg = self.manifest['config']
        self.raw_names = arts['raw_names']
        self.fnames = self.manifest['feature_names']
        self.fold_specs = arts['fold_specs']
        legacy_keep_idx = self.manifest.get('keep_col_idx')
        self.keep_idx = np.asarray(legacy_keep_idx, dtype=np.int64) if legacy_keep_idx is not None else None
        self.fold_keep_indices = [
            np.asarray(spec['keep_idx'], dtype=np.int64) if spec.get('keep_idx') is not None else self.keep_idx
            for spec in self.fold_specs
        ]
        self.window_steps = int(self.manifest['window_steps'])
        self.clip_abs_max = float(self.manifest.get('feature_pipeline', {}).get('clip_abs_max', 50.0))
        self.use_focal = bool(self.manifest['lightgbm']['use_focal_loss'])
        self.calibrator = arts['calibrator']
        self.calibrator_type = str(self.calibrator.get('type', 'none'))
        self.stat_idx = {name: i for i, name in enumerate(self.fnames['stat'])}
        self.drms_email = drms_email
        self.last_alias_log: List[Tuple[str, str]] = []
        self.verbose_diag = True

        # scaler 数值参数
        feats = arts['scaler_features']
        self.medians = np.array([f['median'] for f in feats], dtype=np.float32)
        self.log_mask = np.array([f['log_modulus'] for f in feats], dtype=bool)
        self.loc = np.array([
            f['center'] if f['center'] is not None else (f['mean'] if f['mean'] is not None else 0.0)
            for f in feats], dtype=np.float32)
        self.scale = np.array([
            max(abs(f['scale']) if f['scale'] is not None else 1.0, 1e-12)
            for f in feats], dtype=np.float32)

        # 太阳周期
        sc = self.manifest['solar_cycle']
        self.c24_start = datetime.fromisoformat(sc['cycle_24_start'])
        self.c25_start = datetime.fromisoformat(sc['cycle_25_start'])
        self.cycle_months = int(sc['cycle_length_months'])

        # DRMS 配置
        drms_cfg = self.manifest.get('drms', {})
        self.drms_series = drms_cfg.get('series_name', SERIES_NAME_DEFAULT)
        self.drms_keys = _build_runtime_fetch_keys(
            self.raw_names,
            self.cfg,
            manifest_keys=drms_cfg.get('keys', SHARP_KEYS_DEFAULT),
        )

        # LightGBM
        self.lgbm_models = [lgb.Booster(model_file=str(p)) for p in arts['lgbm_paths']]
        if len(self.lgbm_models) != len(self.fold_keep_indices):
            raise ValueError("Fold metadata count does not match LightGBM model count")

        # 拼接维度校验:physics-guided 输出必然为 stat + cycle + cross
        expected_dim = len(self.fnames.get('stat', [])) + len(self.fnames.get('cycle', [])) + len(self.fnames.get('cross', []))
        fused_dim = len(self.fnames.get('fused', []))
        if expected_dim and fused_dim and expected_dim != fused_dim:
            raise ValueError(
                f"manifest feature_names 不自洽:stat+cycle+cross={expected_dim}, fused={fused_dim}"
            )

        # 滚动 buffer: {NOAA_AR → DataFrame}
        self._buffers: Dict[object, pd.DataFrame] = {}
        self._buf_max = max(self.window_steps * 2, self.window_steps + 24)
        self._risk_cutoffs_user_override = False

        # [2026-06-15] 新增: 短序列回填开关（与 Transformer 端对齐），默认开启。
        # 行数不足 window_steps 的活动区会重复最早一帧补齐并标记 is_padded=True，
        # 而非整段丢弃。可通过 manifest.config 覆盖。
        self.allow_short_window_padding = bool(self.cfg.get('ALLOW_SHORT_WINDOW_PADDING', True))
        self.min_window_obs = int(self.cfg.get('MIN_WINDOW_OBS', 2))

        # 部署阈值驱动默认风险分级；可在运行时手动覆盖。
        self.set_threshold(float(self.manifest['lightgbm']['calibration_threshold']))
        self.risk_cutoffs_pct = self._build_risk_cutoffs()
        self.set_display_probability_mode(display_probability_mode)

        print(f"PTAHRealtimePredictor loaded: {artifact_dir}")
        print("  Bundle type: physics-guided feature-based LightGBM")
        print(
            f"  LightGBM folds={len(self.lgbm_models)} | "
            f"calibrator={self.calibrator_type} | threshold={self.threshold:.4f}"
        )
        print(f"  Runtime fetch keys={len(self.drms_keys)}")
        print(
            "  Risk cutoffs (%) | "
            f"low>={self.risk_cutoffs_pct['low']:.2f}, "
            f"moderate>={self.risk_cutoffs_pct['moderate']:.2f}, "
            f"high>={self.risk_cutoffs_pct['high']:.2f}, "
            f"very_high>={self.risk_cutoffs_pct['very_high']:.2f}"
        )
        print(f"  Cadence diagnostics: {'ON' if self.verbose_diag else 'OFF'}")
        print(f"  Display probability mode={self.display_probability_mode}")

    # ---- Public API ----

    # [2026-04-17] 修改: hours_back 默认由 24 调到 30，给 NRT 数据缺帧/延迟留裕量；utcnow 改 timezone-aware
    def predict_realtime(self, hours_back: int = 30,
                         end_time: Optional[datetime] = None,
                         harpnum=None,
                         mode: str = 'latest',
                         min_risk: Optional[str] = 'moderate',
                         sort_by: str = 'timestamp') -> pd.DataFrame:
        """从 DRMS 获取最新数据并预测。"""
        # [2026-04-17] 新增: 回溯时长不足时预警，避免 120 步窗口难以填满
        min_safe_hours = max(
            self.window_steps * self.cfg['TIME_RESOLUTION_MINUTES'] / 60.0 + 6.0,
            30.0,
        )
        if hours_back < min_safe_hours:
            print(
                f"[predict_realtime] 警告: hours_back={hours_back} < 推荐 {min_safe_hours:.0f}h。"
                f" NRT 通常缺帧 1~5 个，24h 恰好 {self.window_steps} 步 → 极易构不出窗口。"
                " 建议 hours_back>=30 或使用 buffer 累积。"
            )
        end_time = end_time or datetime.now(timezone.utc).replace(tzinfo=None)
        start_time = end_time - timedelta(hours=hours_back)
        df = fetch_sharp_data(start_time, end_time, harpnum=harpnum,
                              email=self.drms_email,
                              series_name=self.drms_series, keys=self.drms_keys)
        if df.empty:
            print(f"DRMS 返回空数据: {start_time} ~ {end_time}")
            return self._empty()
        print(f"DRMS 获取 {len(df)} 行, {df['HARPNUM'].nunique()} 个活动区")
        return self.predict_from_dataframe(df, mode=mode, update_buffer=True,
                                           min_risk=min_risk, sort_by=sort_by)

    def predict_from_csv(self, csv_paths: List[Union[str, Path]],
                         mode: str = 'all',
                         min_risk: Optional[str] = 'moderate',
                         sort_by: str = 'timestamp') -> pd.DataFrame:
        """从 CSV 文件预测，默认返回全部可用窗口。"""
        frames = [pd.read_csv(Path(p), low_memory=False) for p in csv_paths]
        if not frames:
            return self._empty()
        return self.predict_from_dataframe(pd.concat(frames, ignore_index=True),
                                           mode=mode, min_risk=min_risk, sort_by=sort_by)

    def predict_from_dataframe(self, df: pd.DataFrame,
                               mode: str = 'all',
                               update_buffer: bool = False,
                               min_risk: Optional[str] = 'moderate',
                               sort_by: str = 'timestamp') -> pd.DataFrame:
        """核心预测接口；离线数据默认返回全部可用窗口。"""
        frame, alias_log = _prepare_input_frame(df, self.cfg, self.raw_names)
        self.last_alias_log = alias_log
        if alias_log:
            preview = ', '.join([f'{dst}<-{src}' for dst, src in alias_log[:8]])
            suffix = '' if len(alias_log) <= 8 else f' ... (+{len(alias_log) - 8} more)'
            print(f"Input alias normalization: {preview}{suffix}")

        # 清洗 + 变换
        frame = clean_sharp_data(frame, self.cfg)
        if frame.empty:
            return self._empty()
        cleaned_frame = frame
        # [2026-04-17] 修改: 在窗口构建前先对 HARPNUM 分组做 12min 栅格对齐
        frame = resample_to_cadence(frame, self.cfg)
        # [2026-04-17] 新增: cadence 诊断打印，便于排查上游跳帧
        if getattr(self, 'verbose_diag', True):
            ar_col = self.cfg['AR_COL']
            harp_col = self.cfg['HARPNUM_COL']
            before_stats = []
            for (ar, harp), grp in cleaned_frame.groupby([ar_col, harp_col], sort=False, dropna=False):
                timestamps = grp['timestamp'].sort_values()
                gap = 0.0 if len(timestamps) < 2 else float(
                    timestamps.diff().dropna().dt.total_seconds().max() / 60.0
                )
                before_stats.append((ar, harp, len(grp), gap))
            if frame.empty:
                print("  [cadence] warning: resampled frame is empty after cadence alignment")
            else:
                after_counts = frame.groupby([ar_col, harp_col], sort=False, dropna=False).size()
                cadence_lines = [
                    f"  [cadence] AR={ar} HARP={harp}: {before_cnt}→{int(after_counts.get((ar, harp), 0))} rows, max_raw_gap={gap:.1f}min"
                    for ar, harp, before_cnt, gap in before_stats
                ]
                for line in cadence_lines[:20]:
                    print(line)
                if len(cadence_lines) > 20:
                    print(f"  [cadence] ... (+{len(cadence_lines) - 20} more HARPs)")
        _validate_expected_raw_columns(frame, self.raw_names, context='cleaned input frame')
        feat_mat = transform_features(frame, self.raw_names,
                                      self.medians, self.log_mask, self.loc, self.scale)
        frame[self.raw_names] = feat_mat

        # 更新 buffer
        if update_buffer:
            self._update_buffers(frame)
            # 从 buffer 构建窗口
            all_samples, all_windows = [], []
            for _, buf in self._buffers.items():
                buf_feat = buf[self.raw_names].to_numpy(dtype=np.float32)
                s, w = build_windows(
                    buf,
                    self.raw_names,
                    buf_feat,
                    self.window_steps,
                    self.cfg['OBSERVATION_WINDOW_HOURS'],
                    self.cfg['AR_COL'],
                    self.cfg['HARPNUM_COL'],
                    mode,
                    allow_padding=self.allow_short_window_padding,
                    min_obs=self.min_window_obs,
                )
                all_samples.extend(s)
                if len(w) > 0:
                    all_windows.append(w)
            # [2026-04-17] 修改: 不再提前 return，让 buffer 路径也进入统一诊断
            if all_windows:
                samples, windows = all_samples, np.concatenate(all_windows)
            else:
                samples, windows = [], np.empty((0, self.window_steps, len(self.raw_names)), dtype=np.float32)
        else:
            samples, windows = build_windows(
                frame,
                self.raw_names,
                feat_mat,
                self.window_steps,
                self.cfg['OBSERVATION_WINDOW_HOURS'],
                self.cfg['AR_COL'],
                self.cfg['HARPNUM_COL'],
                mode,
                allow_padding=self.allow_short_window_padding,
                min_obs=self.min_window_obs,
            )

        if not samples:
            # [2026-04-17] 新增: 诊断空窗口原因，帮助判断是数据不足还是 cadence 不合规
            if getattr(self, 'verbose_diag', True):
                ar_col = self.cfg['AR_COL']
                harp_col = self.cfg['HARPNUM_COL']
                counts = frame.groupby([ar_col, harp_col], sort=False, dropna=False).size()
                # [2026-06-15] 回填启用后，最低门槛由 window_steps 降为 min_window_obs
                floor = self.min_window_obs if self.allow_short_window_padding else self.window_steps
                short = counts[counts < floor]
                pad_note = f"(回填已开启, 满 {self.window_steps} 步免回填)" if self.allow_short_window_padding else ""
                print(f"  [empty] 无窗口: 需 ≥{floor} 行/HARP{pad_note}, 实际最多 {int(counts.max()) if len(counts) else 0} 行")
                if len(short):
                    preview = ', '.join(f'HARP={h}:{c}' for (_, h), c in short.head(5).items())
                    print(f"  [empty] 不足样本 {len(short)} 个 HARP, 例: {preview}")
            return self._empty()

        # 推理流水线
        prob_bundle = self._infer_batch(windows, [s['timestamp'] for s in samples])
        raw_probs = prob_bundle['raw_prob']
        calibrated_probs = prob_bundle['calibrated_prob']
        rows = []
        for s, raw_prob, calibrated_prob in zip(samples, raw_probs, calibrated_probs):
            display_prob = raw_prob if self.display_probability_mode == 'raw' else calibrated_prob
            pct = round(float(display_prob) * 100, 2)
            raw_pct = round(float(raw_prob) * 100, 2)
            calibrated_pct = round(float(calibrated_prob) * 100, 2)
            rows.append({
                'ar_num': s['ar_num'], 'harpnum': s['harpnum'],
                'timestamp': s['timestamp'],
                'M_flare_prob_pct': pct,
                'raw_prob_pct': raw_pct,
                'calibrated_prob_pct': calibrated_pct,
                'probability_mode': self.display_probability_mode,
                'risk_level': self._risk(pct),
                'alert': bool(calibrated_prob >= self.threshold),
                'is_padded': bool(s.get('is_padded', False)),
            })
        result_df = pd.DataFrame(rows, columns=self.RESULT_COLS)
        # [2026-04-17] 新增: min_risk 过滤（默认中等及以上）+ 按 timestamp 升序
        return self._postprocess_result(result_df, min_risk=min_risk, sort_by=sort_by)

    # [2026-04-17] 新增: 结果过滤+排序公共出口，便于外部复用
    def _postprocess_result(self, result_df: pd.DataFrame,
                            min_risk: Optional[str] = 'moderate',
                            sort_by: str = 'timestamp') -> pd.DataFrame:
        if result_df.empty:
            return result_df.reset_index(drop=True)
        if min_risk is not None:
            min_rank = self._risk_rank(min_risk)
            ranks = result_df['risk_level'].map(self.RISK_LEVEL_ORDER).fillna(-1).astype(int)
            result_df = result_df.loc[ranks >= min_rank]
        if sort_by in result_df.columns:
            ascending = (sort_by == 'timestamp')
            result_df = result_df.sort_values(sort_by, ascending=ascending)
        return result_df.reset_index(drop=True)

    def _risk_rank(self, name: str) -> int:
        if name in self.RISK_LEVEL_ORDER:
            return self.RISK_LEVEL_ORDER[name]
        key = str(name).strip().lower()
        alias = {
            'very_low': 0, 'verylow': 0, 'low': 1, 'moderate': 2, 'mid': 2,
            'high': 3, 'very_high': 4, 'veryhigh': 4,
            '极低': 0, '低': 1, '中': 2, '高': 3, '极高': 4,
        }
        if key in alias:
            return alias[key]
        raise ValueError(f"Unknown risk level: {name}. Use one of {list(self.RISK_LEVEL_ORDER)} or alias.")

    def reset_buffers(self):
        self._buffers.clear()

    def set_threshold(self, threshold: float) -> float:
        """运行时覆盖部署阈值；若未手动覆盖风险分级，也会同步更新 cutoffs。"""
        self.threshold = float(np.clip(threshold, 0.0, 1.0))
        if not self._risk_cutoffs_user_override:
            self.risk_cutoffs_pct = self._build_risk_cutoffs()
        return self.threshold

    def scale_threshold(self, factor: float) -> float:
        """按倍数缩放当前阈值，例如 factor=10.0。"""
        self.threshold = float(np.clip(self.threshold * float(factor), 0.0, 1.0))
        if not self._risk_cutoffs_user_override:
            self.risk_cutoffs_pct = self._build_risk_cutoffs()
        return self.threshold

    # [2026-04-17] 修改: risk cutoffs 从硬编码改为按 calibration_threshold 动态缩放，避免与 alert 自相矛盾
    def set_risk_cutoffs(self, low=None, moderate=None, high=None, very_high=None) -> Dict[str, float]:
        cutoffs = dict(self.risk_cutoffs_pct)
        overrides = {
            'low': low,
            'moderate': moderate,
            'high': high,
            'very_high': very_high,
        }
        for key, value in overrides.items():
            if value is None:
                continue
            value = float(value)
            if not 0.0 <= value <= 100.0:
                raise ValueError(f"Risk cutoff '{key}' must be within [0, 100], got {value}")
            cutoffs[key] = value
        ordered = [cutoffs['low'], cutoffs['moderate'], cutoffs['high'], cutoffs['very_high']]
        if ordered != sorted(ordered):
            raise ValueError("Risk cutoffs must be monotone non-decreasing")
        self._risk_cutoffs_user_override = True
        self.risk_cutoffs_pct = cutoffs
        return dict(self.risk_cutoffs_pct)

    def set_display_probability_mode(self, mode: str) -> str:
        """设置结果展示使用的概率通道；判定逻辑始终保持 calibrated。"""
        mode = str(mode).strip().lower()
        if mode not in self.DISPLAY_PROBABILITY_MODES:
            raise ValueError(
                f"Unsupported display probability mode: {mode}. "
                f"Use one of {sorted(self.DISPLAY_PROBABILITY_MODES)}."
            )
        self.display_probability_mode = mode
        return self.display_probability_mode

    # ---- Internal ----

    def _update_buffers(self, frame: pd.DataFrame):
        ar_col = self.cfg['AR_COL']
        harp_col = self.cfg['HARPNUM_COL']
        cols = ['timestamp', ar_col, harp_col] + self.raw_names
        avail_cols = [c for c in cols if c in frame.columns]
        for key, grp in frame[avail_cols].groupby(ar_col, sort=False):
            old = self._buffers.get(key)
            merged = grp if old is None else pd.concat([old, grp], ignore_index=True)
            dedup_cols = ['timestamp', harp_col] if harp_col in merged.columns else ['timestamp']
            merged = (merged.drop_duplicates(subset=dedup_cols, keep='last')
                      .sort_values('timestamp')
                      .tail(self._buf_max)
                      .reset_index(drop=True))
            self._buffers[key] = merged

    def _infer_batch(self, windows: np.ndarray, timestamps: List[datetime]) -> Dict[str, np.ndarray]:
        # Physics-guided feature assembly: [stat | cycle | cross]
        stat_feat = compute_window_stats_batch(windows)
        cycle_feat = compute_cycle_batch(timestamps, self.c24_start, self.c25_start, self.cycle_months)
        cross_feat = compute_cross_batch(stat_feat, self.stat_idx)
        fused = np.concatenate([stat_feat, cycle_feat, cross_feat], axis=1)
        fused = np.clip(fused, -self.clip_abs_max, self.clip_abs_max).astype(np.float32, copy=False)
        # LightGBM ensemble
        preds = []
        for m, keep_idx in zip(self.lgbm_models, self.fold_keep_indices):
            model_input = fused if keep_idx is None else fused[:, keep_idx]
            raw = np.asarray(m.predict(model_input), dtype=np.float32)
            preds.append(1.0 / (1.0 + np.exp(-raw)) if self.use_focal else raw)
        mean_pred = np.mean(preds, axis=0).astype(np.float32)
        calibrated_pred = apply_serialized_calibrator(mean_pred, self.calibrator)
        return {
            'raw_prob': mean_pred,
            'calibrated_prob': calibrated_pred,
        }

    def _empty(self) -> pd.DataFrame:
        return pd.DataFrame(columns=self.RESULT_COLS)

    def _build_risk_cutoffs(self) -> Dict[str, float]:
        threshold_pct = self.threshold * 100.0
        self._risk_cutoffs_user_override = False
        return {
            'low': max(0.5 * threshold_pct, 0.5),
            'moderate': threshold_pct,
            'high': min(2.0 * threshold_pct, 50.0),
            'very_high': min(4.0 * threshold_pct, 90.0),
        }

    def _risk(self, pct: float) -> str:
        if pct >= self.risk_cutoffs_pct['very_high']: return '极高 (Very High)'
        if pct >= self.risk_cutoffs_pct['high']: return '高 (High)'
        if pct >= self.risk_cutoffs_pct['moderate']: return '中 (Moderate)'
        if pct >= self.risk_cutoffs_pct['low']: return '低 (Low)'
        return '极低 (Very Low)'


# 兼容旧名
PTAHBundlePredictor = PTAHRealtimePredictor

# %% [markdown]
# ## Cell 6: 使用示例

# %%
if __name__ == '__main__':
    # ===== 配置路径 =====
    ARTIFACT_DIR = Path("outputs_ptah/artifacts")
    OUTPUT_DIR = Path("outputs_ptah")

    # ===== 初始化预测器 =====
    predictor = PTAHRealtimePredictor(ARTIFACT_DIR, output_dir=OUTPUT_DIR)

    # ----- 示例 1: 实时预报 (最近24小时) -----
    # result = predictor.predict_realtime(hours_back=24)
    # print(result)

    # ----- 示例 2: 从已有 CSV 预测 -----
    # result = predictor.predict_from_csv(["New_Data/sharp_cgem_2025_01.csv"])
    # print(result)

    # ----- 示例 3: 指定 HARPNUM 实时预测 -----
    # result = predictor.predict_realtime(hours_back=24, harpnum=9730)
    # print(result)

    # ----- 示例 4: 定时轮询 -----
    # import time
    # while True:
    #     result = predictor.predict_realtime(hours_back=26)
    #     alerts = result[result['alert'] == True]
    #     if not alerts.empty:
    #         print(f"\n{'='*50}")
    #         print(f"[{datetime.utcnow().strftime('%H:%M')} UTC] ALERT:")
    #         print(alerts.to_string(index=False))
    #     time.sleep(3600)  # 每小时更新
