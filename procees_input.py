import pandas as pd
import numpy as np
import pybullet as p
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

def pwm_to_rad(pwm, pwm_0):
    normalized = -0.1 * (pwm - pwm_0)
    return normalized

def process_flight_data(input_csv, output_csv, fs=200.0, target_fs = 50, fc=5.0):
    df = pd.read_csv(input_csv)
    dt = 1.0 / fs
    
    sensor_cols = ['AccX', 'AccY', 'AccZ', 'GyrX', 'GyrY', 'GyrZ', 'VN', 'VE', 'VD', 
                   'qb0', 'qb1', 'qb2', 'qb3', 'RPM1', 'RPM2', 'RPM3', 'RPM4',
                   'D1', 'D2', 'D3', 'D4', 'Roll', 'Pitch', 'Yaw', 'Airspeed']
    for col in sensor_cols:
        df[col] = butter_lowpass_filter(df[col].values, fc, fs)

    t_start = df['time_s'].min()
    t_end = df['time_s'].max()
    new_time = np.arange(t_start, t_end, 1.0 / target_fs)
    
    resampled_data = {'time_s': new_time}
    for col in df.columns:
        if col == 'time_s': continue
        resampled_data[col] = np.interp(new_time, df['time_s'], df[col])
    
    df_resampled = pd.DataFrame(resampled_data)
    dt_new = 1.0 / target_fs  

    q_frd_to_flu = p.getQuaternionFromEuler([np.pi, 0, 0])
    q_flu_to_frd = q_frd_to_flu
    q_ned_to_nwu = q_frd_to_flu
    processed_list = []

    sum_wind_ned = np.array([0.0, 0.0, 0.0])
    valid_wind_count = 0
    airspeed_threshold = 12.0

    for _, row in df_resampled.iterrows():
        if abs(row.Pitch) > 55 and row.Airspeed > airspeed_threshold:
            q_frd_to_ned = [row.qb1, row.qb2, row.qb3, row.qb0] 
            _, q_ned_to_frd = p.invertTransform([0,0,0], q_frd_to_ned)
            
            v_ned = [row.VN, row.VE, row.VD]
            v_frd = p.rotateVector(q_ned_to_frd, v_ned)
            
            v_air_frd = [0, 0, -row.Airspeed]
            v_air_ned = p.rotateVector(q_frd_to_ned, v_air_frd)
            
            wind_ned = np.array(v_ned) - np.array(v_air_ned)
            sum_wind_ned += wind_ned
            valid_wind_count += 1

    if valid_wind_count > 0:
        avg_wind_ned = sum_wind_ned / valid_wind_count
        avg_wind_ned[2] = 0
        print(f"Calculated Average Wind (NED): {avg_wind_ned.round(2)} over {valid_wind_count} valid samples.")
    else:
        avg_wind_ned = np.array([0.0, 0.0, 0.0])
        print("Warning: No valid fixed-wing data found. Assuming zero wind.")


    for _, row in df_resampled.iterrows():
        
        q_frd_to_ned = [row.qb1, row.qb2, row.qb3, row.qb0] 
        _, q_flu_to_ned = p.multiplyTransforms([0,0,0], q_frd_to_ned, [0,0,0], q_flu_to_frd)
        _, q_ned_to_frd = p.invertTransform([0,0,0], q_frd_to_ned)
        _, q_ned_to_flu = p.multiplyTransforms([0,0,0], q_frd_to_flu, [0,0,0], q_ned_to_frd)

        _, q_temp = p.multiplyTransforms([0,0,0], q_frd_to_ned, [0,0,0], q_flu_to_frd)
        _, q_flu_to_nwu = p.multiplyTransforms([0,0,0], q_ned_to_nwu, [0,0,0], q_temp)

        v_ned = [row.VN, row.VE, row.VD]
        v_frd = p.rotateVector(q_ned_to_frd, v_ned)
        v_flu = p.rotateVector(q_ned_to_flu, v_ned)

        wind_flu = p.rotateVector(q_ned_to_flu, avg_wind_ned)

        pqr_frd = [row.P*np.pi/180, row.Q*np.pi/180, row.R*np.pi/180]
        pqr_flu = p.rotateVector(q_frd_to_flu, pqr_frd)

        acc_frd_in = [row.AccX, row.AccY, row.AccZ]

        g_frd = p.rotateVector(q_ned_to_frd, [0, 0, 9.81])
        
        ax_kin = acc_frd_in[0] + g_frd[0]
        ay_kin = acc_frd_in[1] + g_frd[1]
        az_kin = acc_frd_in[2] + g_frd[2]

        omega_x_v = np.cross(pqr_frd, v_frd)
        
        ax_frd_bf = ax_kin - omega_x_v[0]
        ay_frd_bf = ay_kin - omega_x_v[1]
        az_frd_bf = az_kin - omega_x_v[2]
        acc_flu = p.rotateVector(q_frd_to_flu, [ax_frd_bf, ay_frd_bf, az_frd_bf])

        processed_list.append({
            't': row.time_s,
            'qx': q_flu_to_nwu[0], 'qy': q_flu_to_nwu[1], 'qz': q_flu_to_nwu[2], 'qw': q_flu_to_nwu[3],
            'u': v_flu[0], 'v': v_flu[1], 'w': v_flu[2],
            'p': pqr_flu[0], 'q': pqr_flu[1], 'r': pqr_flu[2],
            'ax': acc_flu[0], 'ay': acc_flu[1], 'az': acc_flu[2],
            'omega0': row.RPM1, 'omega1': row.RPM2, 'omega2': row.RPM3, 'omega3': row.RPM4,
            'delta0': pwm_to_rad(row.D1,1390), 'delta1': pwm_to_rad(row.D2,1450), 
            'delta2': pwm_to_rad(row.D3,1370), 'delta3': pwm_to_rad(row.D4,1575),
            'Roll': row.Roll, 'Pitch': row.Pitch, 'Yaw': row.Yaw,
            'arsp': row.Airspeed,
            'wind_u': wind_flu[0], 'wind_v': wind_flu[1], 'wind_w': wind_flu[2]
        })

    res_df = pd.DataFrame(processed_list)
    
    for axis, val in [('p','alpha_p'), ('q','alpha_q'), ('r','alpha_r')]:
        res_df[val] = np.gradient(res_df[axis], dt_new)
    
    res_df['u_d'] = np.gradient(res_df['u'], dt_new)
    res_df['v_d'] = np.gradient(res_df['v'], dt_new)
    res_df['w_d'] = np.gradient(res_df['w'], dt_new)

    res_df.to_csv(output_csv, index=False)
    print(f"File saved: {output_csv}")

    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    axes_labels = [('ax', 'u_d', 'X (Forward)'), ('ay', 'v_d', 'Y (Left)'), ('az', 'w_d', 'Z (Up)')]
    
    for i, (acc, deriv, title) in enumerate(axes_labels):
        axs[i].plot(res_df['t'], res_df[acc], label=f'Calculated {acc}')
        axs[i].plot(res_df['t'], res_df[deriv], label=f'Derivative {deriv}', linestyle='--')
        axs[i].set_title(title)
        axs[i].legend()
        axs[i].grid(True)
    
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(res_df['t'], res_df['wind_u'], label='wind u (FLU)')
    plt.plot(res_df['t'], res_df['wind_v'], label='wind v (FLU)')
    plt.plot(res_df['t'], res_df['wind_w'], label='wind w (FLU)')
    plt.title("Wind Vector in Body Frame (FLU)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    process_flight_data("00000053.csv", "sim_input.csv", fs=300, target_fs=10.0)