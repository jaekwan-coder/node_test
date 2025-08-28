import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# 데이터 로드 및 전처리
df = pd.read_csv('MoveAbs_Vel_Acc1000_Jerk10000_복호화_TEST.csv', skipinitialspace=True, encoding='cp949')
df.columns = df.columns.str.strip()
df = df.rename(columns={
    'CmdVel': 'T_vel',
    'Acc_T': 'T_acc',
    'Jerk_T': 'T_jerk',
    'Axis0 Cmd_Vel': 'M_vel',
    'Acc_M': 'M_acc',
    'Jerk_M': 'M_jerk'
})

print(df.head())

# 1. 시간 지연 계산 (교차 상관 분석)
correlation = signal.correlate(df['T_vel'], df['M_vel'], mode='full')
lags = signal.correlation_lags(len(df['T_vel']), len(df['M_vel']), mode='full')
lag = lags[np.argmax(correlation)]
time_delay = lag * (df.index[1] - df.index[0])  # 샘플링 간격 가정

# 2. 운동 구간 분류
conditions = [
    df['T_acc'] > 0.1,    # 가속
    df['T_acc'] < -0.1,   # 감속
    abs(df['T_acc']) <= 0.1  # 등속
]
choices = ['Accel', 'Decel', 'Constant']
df['Phase'] = np.select(conditions, choices, default='Other')

# 3. 구간별 오차 분석
results = []
for phase in ['Accel', 'Decel', 'Constant']:
    phase_df = df[df['Phase'] == phase]
    
    # 오차 계산
    vel_rmse = np.sqrt(np.mean((phase_df['T_vel'] - phase_df['M_vel'])**2))
    acc_rmse = np.sqrt(np.mean((phase_df['T_acc'] - phase_df['M_acc'])**2))
    jerk_rmse = np.sqrt(np.mean((phase_df['T_jerk'] - phase_df['M_jerk'])**2))
    
    # 상관계수
    vel_corr = phase_df['T_vel'].corr(phase_df['M_vel'])
    acc_corr = phase_df['T_acc'].corr(phase_df['M_acc'])
    
    results.append({
        'Phase': phase,
        'Duration': len(phase_df),
        'Vel_RMSE': vel_rmse,
        'Acc_RMSE': acc_rmse,
        'Jerk_RMSE': jerk_rmse,
        'Vel_Correlation': vel_corr,
        'Acc_Correlation': acc_corr
    })

# 4. 결과 요약
summary_df = pd.DataFrame(results)
print("\n" + "="*60)
print("운동 구간별 성능 비교")
print("="*60)
print(summary_df)
print("\n" + "-"*60)
print(f"시간 지연: {time_delay:.4f} 샘플")
print("-"*60)