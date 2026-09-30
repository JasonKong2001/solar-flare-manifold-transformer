import os
import json
import subprocess
import pandas as pd
from datetime import datetime, timedelta
import io

# ================= 配置区域 =================
JSOC_EMAIL = 'jiangjunshen099@gmail.com' 
MASTER_FILE = '/home/jsjiang/Solar active region/Jason_Kong/Code/Data/perdition/solar_data_live_master.csv'

# 历史回溯天数：建议回溯 4 天 (3天用于绘图显示 + 1天用于满足模型 SEQ_LEN=120 的预热)
BACKFILL_DAYS = 4 

SHARP_SERIES = 'hmi.sharp_cea_720s_nrt'
KEYWORDS = [
    'T_REC', 'HARPNUM', 'NOAA_AR', 'LAT_FWT', 'LON_FWT', 
    'USFLUX', 'TOTUSJH', 'TOTBSQ', 'TOTPOT', 'TOTUSJZ',
    'ABSNJZH', 'SAVNCPP', 'AREA_ACR', 'TOTFZ', 'MEANPOT',
    'R_VALUE', 'EPSZ', 'SHRGT45', 'MEANSHR', 'MEANGAM',
    'MEANGBT', 'MEANGBZ', 'MEANGBH', 'MEANJZH', 'TOTFY',
    'MEANJZD', 'MEANALP', 'TOTFX', 'EPSY', 'EPSX'
]

# ================= 核心引擎 =================

def fetch_jsoc_data(start_t, end_t):
    s_str = start_t.strftime('%Y.%m.%d_%H:%M:%S_TAI')
    e_str = end_t.strftime('%Y.%m.%d_%H:%M:%S_TAI')
    
    # 打印进度
    print(f"   ? 正在请求: {s_str} 至 {e_str}")
    
    ds = f"{SHARP_SERIES}[][{s_str}-{e_str}]"
    url = f"https://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info?op=rs_list&ds={ds}&key={','.join(KEYWORDS)}"

    curl_cmd = [
        'curl', '-g', '--insecure', 
        '--ciphers', 'DEFAULT@SECLEVEL=0', 
        '--tls-max', '1.2', 
        '-s', url
    ]

    try:
        result = subprocess.run(curl_cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0: return pd.DataFrame()

        resp_json = json.loads(result.stdout)
        if 'keywords' in resp_json and resp_json['keywords']:
            data = {k['name']: k['values'] for k in resp_json['keywords']}
            return pd.DataFrame(data)
    except Exception as e:
        print(f"   ?? 错误: {e}")
    return pd.DataFrame()

# ================= 方案 B 逻辑 =================

def get_start_time_with_backfill():
    """方案 B：检查文件，确保至少有 BACKFILL_DAYS 天的数据"""
    now_utc = datetime.utcnow()
    target_start = now_utc - timedelta(days=BACKFILL_DAYS)
    
    if not os.path.exists(MASTER_FILE):
        print(f"?? 文件不存在，将从 {BACKFILL_DAYS} 天前开始全量下载...")
        return target_start

    try:
        # 读取现有数据的时间范围
        df_brief = pd.read_csv(MASTER_FILE, usecols=['T_REC'])
        if df_brief.empty:
            return target_start
            
        df_brief['ts'] = pd.to_datetime(df_brief['T_REC'].str.split('[').str[0].replace('_TAI',''), format='%Y.%m.%d_%H:%M:%S')
        actual_min = df_brief['ts'].min()
        actual_max = df_brief['ts'].max()
        
        # 逻辑 1：如果数据太新（说明缺历史数据），从 target_start 开始补
        if actual_min > target_start:
            print(f"?? 历史数据不足，将从 {target_start.strftime('%Y-%m-%d')} 开始补全...")
            return target_start
        
        # 逻辑 2：如果有历史数据，但最近有断档，从最后一条数据开始续下
        print(f"?? 历史数据充足 (起始于 {actual_min.strftime('%Y-%m-%d')})，将从最新点续传...")
        return actual_max
        
    except Exception as e:
        print(f"?? 检查文件失败 ({e})，使用默认回溯...")
        return target_start

def main_update():
    print(f"?? --- 太阳耀斑数据增量补全 (方案 B) ---")
    print(f"?? 当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = get_start_time_with_backfill()
    now_time = datetime.utcnow()
    
    if (now_time - start_time).total_seconds() < 720:
        print("? 数据已是最新，无需补全。")
        return

    print(f"?? 补全区间: {start_time} --> {now_time}")

    all_chunks = []
    curr_start = start_time
    
    # 分段下载，每段 6 小时，提高成功率
    while curr_start < now_time:
        curr_end = min(curr_start + timedelta(hours=6), now_time)
        df_chunk = fetch_jsoc_data(curr_start, curr_end)
        
        if not df_chunk.empty:
            all_chunks.append(df_chunk)
            print(f"     -> 成功下载 {len(df_chunk)} 行")
        
        curr_start = curr_end + timedelta(seconds=1)

    if all_chunks:
        new_data = pd.concat(all_chunks, ignore_index=True)
        
        if os.path.exists(MASTER_FILE):
            old_data = pd.read_csv(MASTER_FILE)
            final_df = pd.concat([old_data, new_data], ignore_index=True)
        else:
            final_df = new_data
            
        # 关键：彻底去重并按时间排序
        final_df = final_df.drop_duplicates(subset=['T_REC', 'HARPNUM']).sort_values('T_REC')
        final_df.to_csv(MASTER_FILE, index=False)
        print(f"?? 补全成功！当前主文件总行数: {len(final_df)}")
    else:
        print("?? 未能获取到任何新数据。")

if __name__ == "__main__":
    main_update()