from pymavlink import mavutil
import pandas as pd
import numpy as np

file_name = "00000050"
output_freq = 300.0   # Hz (user-defined save frequency)

log = mavutil.mavlink_connection(file_name+".BIN")

imu_data = []
att_data = []
rate_data = []
quat_data = []
xkf1_data = []
arsp_data = []
rpm1_data = []
rpm2_data = []
rpm3_data = []
rpm4_data = []
deflection_data = []

while True:
    msg = log.recv_match()
    if msg is None:
        break

    msg_type = msg.get_type()

    if msg_type == 'IMU' and msg.I == 0:
        imu_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'AccX': msg.AccZ,
            'AccY': msg.AccY,
            'AccZ': -msg.AccX,
            'GyrX': msg.GyrZ,
            'GyrY': msg.GyrY,
            'GyrZ': -msg.GyrX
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

    elif msg_type == 'QUAT':
        quat_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'qb0': msg.qb0,
            'qb1': msg.qb1,
            'qb2': msg.qb2,
            'qb3': msg.qb3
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

    elif msg_type == 'ARSP' and msg.I == 0:
        arsp_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'Airspeed': msg.Airspeed
        })    

    elif msg_type == 'ESC':

        row = {
            'time_s': msg.TimeUS * 1e-6,
            'RPM': msg.RPM
        }
        if msg.Instance == 7:        #bottom right
            rpm2_data.append(row)                  
        elif msg.Instance == 6:      #top left
            rpm3_data.append(row)                  
        elif msg.Instance == 5:      #bottom left
            rpm1_data.append(row)                  
        elif msg.Instance == 4:      #top right
            rpm4_data.append(row)                  
    elif msg_type == 'RCOU':
        deflection_data.append({
            'time_s': msg.TimeUS * 1e-6,
            'D1': msg.C2,  #bottom left C2
            'D2': msg.C4,  #bottom right C4
            'D3': msg.C3,  #top left  C3
            'D4': msg.C1   #top right C1
        })                       

dfs = {
    'xkf1': pd.DataFrame(xkf1_data),
    'att': pd.DataFrame(att_data),
    'quat': pd.DataFrame(quat_data),
    'rate': pd.DataFrame(rate_data),
    'imu': pd.DataFrame(imu_data),
    'arsp': pd.DataFrame(arsp_data),
    'rpm1': pd.DataFrame(rpm1_data).rename(columns={'RPM':'RPM1'}),
    'rpm2': pd.DataFrame(rpm2_data).rename(columns={'RPM':'RPM2'}),
    'rpm3': pd.DataFrame(rpm3_data).rename(columns={'RPM':'RPM3'}),
    'rpm4': pd.DataFrame(rpm4_data).rename(columns={'RPM':'RPM4'}),
    'DEFL': pd.DataFrame(deflection_data)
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