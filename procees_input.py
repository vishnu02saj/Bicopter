import pandas as pd
import numpy as np
import pybullet as p
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    if not 0.0 < normal_cutoff < 1.0:
        raise ValueError(f"cutoff must be between 0 and Nyquist ({nyq:g} Hz)")
    # Second-order sections are better conditioned than the polynomial form,
    # especially for a low cutoff relative to the sample rate.
    sos = butter(order, normal_cutoff, btype='low', output='sos')
    return sosfiltfilt(sos, np.asarray(data, dtype=float))

def process_flight_data(input_csv, output_csv, fs=None, target_fs=50.0, fc=2.0,
                        calibrate_stationary_bias=True):
    df = pd.read_csv(input_csv)

    time = df['time_s'].to_numpy(dtype=float)
    if len(time) < 2 or np.any(np.diff(time) <= 0.0):
        raise ValueError("time_s must be strictly increasing")
    measured_fs = 1.0 / np.median(np.diff(time))
    if fs is not None and not np.isclose(fs, measured_fs, rtol=0.01):
        print(f"Warning: requested fs={fs:g} Hz, using measured {measured_fs:.3f} Hz")
    fs = measured_fs

    # Pitch, yaw, Q and R are intentionally excluded for the roll-only model.
    # Filtering yaw as a scalar would also be invalid at the 0/360-degree wrap.
    sensor_cols = ['AccY', 'AccZ', 'VN', 'VE', 'VD', 'P', 'Roll']
    for col in sensor_cols:
        df[col] = butter_lowpass_filter(df[col].values, fc, fs)

    # Rotor thrust is proportional to RPM squared. Filtering RPM first and
    # squaring later underestimates thrust during transients, so export the
    # equivalent RMS speed: sqrt(lowpass(RPM**2)).
    for col in ['rpm1', 'rpm2']:
        rpm_sq = butter_lowpass_filter(np.square(df[col].values), fc, fs)
        df[col] = np.sqrt(np.clip(rpm_sq, 0.0, None))

    t_start = df['time_s'].min()
    t_end = df['time_s'].max()
    new_time = np.arange(t_start, t_end, 1.0 / target_fs)
    
    resampled_data = {'time_s': new_time}
    for col in df.columns:
        if col == 'time_s': continue
        resampled_data[col] = np.interp(new_time, df['time_s'], df[col])
    
    df_resampled = pd.DataFrame(resampled_data)
    q_frd_to_flu = p.getQuaternionFromEuler([np.pi, 0, 0])
    q_flu_to_frd = q_frd_to_flu
    q_ned_to_nwu = q_frd_to_flu
    processed_list = []


    for _, row in df_resampled.iterrows():
        # Roll-only planar constraint: pitch and yaw are zero.
        q_frd_to_ned = p.getQuaternionFromEuler([row.Roll*np.pi/180, 0*np.pi/180,
                                                  0.0])
        _, q_flu_to_ned = p.multiplyTransforms([0,0,0], q_frd_to_ned, [0,0,0], q_flu_to_frd)
        _, q_ned_to_frd = p.invertTransform([0,0,0], q_frd_to_ned)
        _, q_ned_to_flu = p.multiplyTransforms([0,0,0], q_frd_to_flu, [0,0,0], q_ned_to_frd)

        _, q_temp = p.multiplyTransforms([0,0,0], q_frd_to_ned, [0,0,0], q_flu_to_frd)
        _, q_flu_to_nwu = p.multiplyTransforms([0,0,0], q_ned_to_nwu, [0,0,0], q_temp)

        v_ned = [row.VN, row.VE, row.VD]
        v_frd = np.asarray(p.rotateVector(q_ned_to_frd, v_ned), dtype=float)
        v_frd[0] = 0.0
        v_flu = np.asarray(p.rotateVector(q_ned_to_flu, v_ned), dtype=float)
        v_flu[0] = 0.0  # No body-X velocity (u/vx) for roll-only Y-Z motion.

        pqr_frd = [row.P*np.pi/180, 0*np.pi/180, 0*np.pi/180]
        pqr_flu = p.rotateVector(q_frd_to_flu, pqr_frd)

        acc_frd_in = [0, row.AccY, row.AccZ]

        g_frd = p.rotateVector(q_ned_to_frd, [0, 0, 9.81])
        
        ax_kin = acc_frd_in[0] + g_frd[0]
        ay_kin = acc_frd_in[1] + g_frd[1]
        az_kin = acc_frd_in[2] + g_frd[2]

        # f_specific + gravity is the inertial acceleration of the IMU,
        # expressed in the rotating body frame. Keep that meaning here; the
        # omega x V transport term is applied later only when constructing the
        # body-frame velocity derivative used for the consistency plot.
        acc_flu = p.rotateVector(q_frd_to_flu, [ax_kin, ay_kin, az_kin])

        processed_list.append({
            't': row.time_s,
            'qx': q_flu_to_nwu[0], 'qy': q_flu_to_nwu[1], 'qz': q_flu_to_nwu[2], 'qw': q_flu_to_nwu[3],
            'u': v_flu[0], 'v': v_flu[1], 'w': v_flu[2],
            'p': pqr_flu[0], 'q': pqr_flu[1], 'r': pqr_flu[2],
            'ax': acc_flu[0], 'ay': acc_flu[1], 'az': acc_flu[2],
            'omega0': row.rpm1, 'omega1': row.rpm2,
            'Roll': row.Roll, 'Pitch': 0.0, 'Yaw': 0.0,
        })

    res_df = pd.DataFrame(processed_list)
    
    for axis, val in [('p','alpha_p'), ('q','alpha_q'), ('r','alpha_r')]:
        res_df[val] = np.gradient(res_df[axis], res_df['t'])

    # The correction below is performed in FLU. An IMU 10 cm above the CG is
    # therefore at +Z (the equivalent FRD vector would have Z = -0.10 m).
    r_imu = np.array([0.0, 0.0, 0.10])

    ax_corr = []
    ay_corr = []
    az_corr = []

    for _, row in res_df.iterrows():

        omega = np.array([row.p, row.q, row.r])
        alpha = np.array([row.alpha_p, row.alpha_q, row.alpha_r])

        a_meas = np.array([row.ax, row.ay, row.az])

        # Tangential acceleration
        a_tan = np.cross(alpha, r_imu)

        # Centripetal acceleration of the IMU relative to the CG.
        a_cent = np.cross(omega, np.cross(omega, r_imu))

        # Recover inertial acceleration at the CG, expressed in body axes.
        a_cg = a_meas - a_tan - a_cent

        ax_corr.append(a_cg[0])
        ay_corr.append(a_cg[1])
        az_corr.append(a_cg[2])

    res_df['ax'] = ax_corr
    res_df['ay'] = ay_corr
    res_df['az'] = az_corr    
    
    res_df['u_d'] = np.gradient(res_df['u'], res_df['t'])
    res_df['v_d'] = np.gradient(res_df['v'], res_df['t'])
    res_df['w_d'] = np.gradient(res_df['w'], res_df['t'])

    omega = res_df[['p', 'q', 'r']].to_numpy()
    velocity = res_df[['u', 'v', 'w']].to_numpy()
    transport = np.cross(omega, velocity)

    def update_body_derivative_acceleration():
        """Convert inertial CG acceleration to d(V_body)/dt."""
        res_df['ax_body_d'] = res_df['ax'] - transport[:, 0]
        res_df['ay_body_d'] = res_df['ay'] - transport[:, 1]
        res_df['az_body_d'] = res_df['az'] - transport[:, 2]

    update_body_derivative_acceleration()

    if calibrate_stationary_bias:
        # The IMU residual changes when the rotors are running (primarily due
        # to vibration/rectification), so one motors-off bias is not valid for
        # hover. Estimate robust off and powered biases against the independent
        # EKF velocity derivative, then blend them through spool-up.
        speed_yz = np.hypot(res_df['v'], res_df['w'])
        stationary = (
            (res_df['omega0'].abs() < 50.0) &
            (res_df['omega1'].abs() < 50.0) &
            (res_df['p'].abs() < np.deg2rad(2.0)) &
            (speed_yz < 0.10)
        )
        powered = (
            (res_df['omega0'] > 3000.0) &
            (res_df['omega1'] > 3000.0)
        )
        min_samples = max(10, int(target_fs))
        if stationary.sum() >= min_samples and powered.sum() >= min_samples:
            mean_rpm = 0.5 * (res_df['omega0'] + res_df['omega1'])
            activity = np.clip((mean_rpm - 50.0) / (3000.0 - 50.0), 0.0, 1.0)
            for acc, acc_body_d, deriv in [
                ('ay', 'ay_body_d', 'v_d'),
                ('az', 'az_body_d', 'w_d'),
            ]:
                residual = res_df[acc_body_d] - res_df[deriv]
                bias_off = np.median(residual[stationary])
                bias_powered = np.median(residual[powered])
                bias = bias_off + activity * (bias_powered - bias_off)
                res_df[acc] -= bias
                print(
                    f"Removed {acc} bias: off={bias_off:+.6f}, "
                    f"powered={bias_powered:+.6f} m/s^2"
                )
        else:
            print("Warning: insufficient off/powered data for acceleration bias calibration")

    # Bias correction changes inertial and body-derivative acceleration by the
    # same additive amount, so refresh the diagnostic columns afterward.
    update_body_derivative_acceleration()

    res_df.to_csv(output_csv, index=False)
    print(f"File saved: {output_csv}")

    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    axes_labels = [
        ('ax_body_d', 'u_d', 'X (Forward)'),
        ('ay_body_d', 'v_d', 'Y (Left)'),
        ('az_body_d', 'w_d', 'Z (Up)'),
    ]
    
    for i, (acc, deriv, title) in enumerate(axes_labels):
        axs[i].plot(res_df['t'], res_df[acc], label=f'Calculated {acc}')
        axs[i].plot(res_df['t'], res_df[deriv], label=f'Derivative {deriv}', linestyle='--')
        axs[i].set_title(title)
        axs[i].legend()
        axs[i].grid(True)
    
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(res_df['t'], res_df['u'], label='u (FLU)')
    plt.plot(res_df['t'], res_df['v'], label='v (FLU)')
    plt.plot(res_df['t'], res_df['w'], label='w (FLU)')
    plt.title("Vel in Body Frame (FLU)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    process_flight_data("Flight_Data/manual.csv", "sim_input.csv", target_fs=50.0)
