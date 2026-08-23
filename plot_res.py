import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv('sim_results.csv')

t = df['t']
ax_t = df['ax_true']
ax_p = df['ax_pred']
ay_t = df['ay_true']
ay_p = df['ay_pred']
az_t = df['az_true']
az_p = df['az_pred']
pd_t = df['alpha_p_true']
pd_p = df['alpha_p_pred']
qd_t = df['alpha_q_true']
qd_p = df['alpha_q_pred']
rd_t = df['alpha_r_true']
rd_p = df['alpha_r_pred']

# plt.figure()
# plt.plot(t,ax_t,label='true')
# plt.plot(t,ax_p,label='pred')
# plt.legend()
# plt.title('ax')

plt.figure()
plt.plot(t,ay_t,label='true')
plt.plot(t,ay_p,label='pred')
plt.legend()
plt.title('ay')

plt.figure()
plt.plot(t,az_t,label='true')
plt.plot(t,az_p,label='pred')
plt.legend()
plt.title('az')

plt.figure()
plt.plot(t,pd_t,label='true')
plt.plot(t,pd_p,label='pred')
plt.legend()
plt.title('pd')

# plt.figure()
# plt.plot(t,qd_t,label='true')
# plt.plot(t,qd_p,label='pred')
# plt.legend()
# plt.title('qd')

# plt.figure()
# plt.plot(t,rd_t,label='true')
# plt.plot(t,rd_p,label='pred')
# plt.legend()
# plt.title('rd')
plt.show()