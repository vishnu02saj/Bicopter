from pymavlink import mavutil
import pandas as pd
import numpy as np
from collections import Counter

file_name = "Flight_Data/manual"
output_freq = 300.0   # Hz (user-defined save frequency)

log = mavutil.mavlink_connection(file_name+".BIN")

imu_data = []
att_data = []
rate_data = []
xkf1_data = []
rpm1_data = []
rpm2_data = []
primary_core_votes = []

while True:
    msg = log.recv_match()
    if msg is None:
        break

    msg_type = msg.get_type()

    if msg_type == 'IMU' and msg.I == 0:
        imu_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'AccX': msg.AccX,
            'AccY': msg.AccY,
            'AccZ': msg.AccZ,
            'GyrX': msg.GyrX,
            'GyrY': msg.GyrY,
            'GyrZ': msg.GyrZ
        })

    elif msg_type == 'ATT':
        att_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'Roll': msg.Roll,
            'Pitch': msg.Pitch,
            'Yaw': msg.Yaw
        })

    elif msg_type == 'RATE':
        rate_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'P': msg.R,
            'Q': msg.P,
            'R': msg.Y
        })


    # Keep the core ID for now. XKF4 identifies which EKF core was primary.
    elif msg_type == 'XKF1':
        xkf1_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'C': msg.C,
            'PN': msg.PN,
            'PE': msg.PE,
            'PD': msg.PD,
            'VN': msg.VN,
            'VE': msg.VE,
            'VD': msg.VD
        })

    elif msg_type == 'XKF4':
        primary_core_votes.append(msg.PI)

    elif msg_type == 'RPM'and msg.I == 0:
        rpm1_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'rpm1': msg.RPM
        })

    elif msg_type == 'RPM'and msg.I == 1:
        rpm2_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'rpm2': msg.RPM
        })    
                              

if not xkf1_data:
    raise RuntimeError("No XKF1 estimator data found in the log")

if primary_core_votes:
    primary_core = Counter(primary_core_votes).most_common(1)[0][0]
else:
    primary_core = xkf1_data[0]['C']

xkf1_df = pd.DataFrame(xkf1_data)
xkf1_df = xkf1_df[xkf1_df['C'] == primary_core].drop(columns='C')
print(f"Using primary EKF core: {primary_core}")

dfs = {
    'xkf1': xkf1_df,
    'att': pd.DataFrame(att_data),
    'rate': pd.DataFrame(rate_data),
    'imu': pd.DataFrame(imu_data),
    'rpm1': pd.DataFrame(rpm1_data),
    'rpm2': pd.DataFrame(rpm2_data),
}

for key in dfs:
    dfs[key] = (dfs[key]
                .sort_values('time_s')
                .drop_duplicates(subset='time_s', keep='last'))

t_start = max(df['time_s'].min() for df in dfs.values() if not df.empty)
t_end   = min(df['time_s'].max() for df in dfs.values() if not df.empty)

dt = 1.0 / output_freq
common_time = np.arange(t_start, t_end, dt)
merged = pd.DataFrame({'time_s': common_time})

for key, df in dfs.items():

    if df.empty:
        continue
    for col in df.columns:
        if col == 'time_s':
            continue
        merged[col] = np.interp(
            common_time,
            df['time_s'],
            df[col]
        )

csv_name = file_name + ".csv"
merged.to_csv(csv_name, index=False)

print(f"Saved: {csv_name}")
print(merged.head())
