from pymavlink import mavutil
import pandas as pd
import numpy as np

file_name = "00000070"
output_freq = 300.0   # Hz (user-defined save frequency)

log = mavutil.mavlink_connection(file_name+".BIN")

imu_data = []
att_data = []
rate_data = []
xkf1_data = []
rpm1_data = []
rpm2_data = []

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


    elif msg_type == 'XKF1':
        xkf1_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'PN': msg.PN,
            'PE': msg.PE,
            'PD': msg.PD,
            'VN': msg.VN,
            'VE': msg.VE,
            'VD': msg.VD
        })  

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
                              

dfs = {
    'xkf1': pd.DataFrame(xkf1_data),
    'att': pd.DataFrame(att_data),
    'rate': pd.DataFrame(rate_data),
    'imu': pd.DataFrame(imu_data),
    'rpm1': pd.DataFrame(rpm1_data),
    'rpm2': pd.DataFrame(rpm2_data),
}

for key in dfs:
    dfs[key] = dfs[key].sort_values('time_s')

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