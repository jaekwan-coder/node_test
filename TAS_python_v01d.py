import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import seaborn as sns

"""
[전체 개요]
이 코드는 모션 제어 시스템의 성능 분석을 위한 종합적인 진단 도구입니다.
목표값(T_)과 실제 모터값(M_)의 시계열 데이터를 비교하여:
1. 시스템의 시간 지연 측정
2. 운동 상태(가속/감속/등속) 자동 분류
3. 구간별 오차 및 상관관계 분석
4. 종합적인 진단 리포트 생성
"""

# ==================================================
# 1. 데이터 로드 및 전처리
# ==================================================
"""
[기능 설명]
- CSV 파일에서 원시 데이터 로드
- 컬럼명 정규화 및 의미있는 이름으로 변경
- 인코딩 문제 해결(cp949: 한글 윈도우 환경 대응)
"""
df = pd.read_csv('MoveAbs_Vel_Acc1000_Jerk10000_TEST.csv', 
                skipinitialspace=True,  # 컬럼명 앞뒤 공백 제거
                encoding='cp949')       # 한글 인코딩 처리

# 컬럼명 전처리
df.columns = df.columns.str.strip()  # 모든 컬럼명의 앞뒤 공백 제거

# 컬럼명 재정의 (의미론적 명칭 부여)
"""
[T_ 접두사] Target(목표값), [M_ 접두사] Motor(실제 출력값)
vel: 속도, acc: 가속도, jerk: 가가속도(저크)
"""
df = df.rename(columns={
    'CmdVel': 'T_vel',        # 목표 속도
    'Acc_T': 'T_acc',         # 목표 가속도
    'Jerk_T': 'T_jerk',       # 목표 저크
    'Axis0 Cmd_Vel': 'M_vel', # 모터 실제 속도
    'Acc_M': 'M_acc',         # 모터 실제 가속도
    'Jerk_M': 'M_jerk'        # 모터 실제 저크
})

# ==================================================
# 2. 시간 지연 분석 (교차 상관 함수)
# ==================================================
"""
[기술적 설명]
- signal.correlate: 두 신호의 상호상관 분석 수행
- full 모드: 모든 가능한 시프트에 대한 상관계수 계산
- 실제 지연은 최대 상관계수가 발생하는 지점에서 결정
"""
correlation = signal.correlate(df['T_vel'], df['M_vel'], mode='full')
lags = signal.correlation_lags(len(df['T_vel']), len(df['M_vel']), mode='full')
lag = lags[np.argmax(correlation)]  # 최대 상관계수의 지연 샘플 수

"""
[물리적 의미 해석]
- 샘플링 주기가 1ms일 경우 time_delay 단위는 ms
- 시스템의 응답 지연 시간을 정량화
"""
time_delay = lag * (df.index[1] - df.index[0])  # 샘플링 간격 가정

# ==================================================
# 3. 운동 상태 분류 알고리즘
# ==================================================
"""
[상태 분류 로직]
- 가속도 절대값이 0.1 이상: 가속/감속 구간
- 0.1 이하: 등속 구간으로 판정
- 임계값 0.1은 시스템 특성에 따라 조정 가능
"""
conditions = [
    df['T_acc'] > 0.1,      # 가속 구간 판별 조건
    df['T_acc'] < -0.1,     # 감속 구간 판별 조건
    abs(df['T_acc']) <= 0.1 # 등속 구간 판별 조건
]
choices = ['Accel', 'Decel', 'Constant']
df['Phase'] = np.select(conditions, choices, default='Other')

# ==================================================
# 4. 구간별 성능 분석
# ==================================================
results = []
for phase in ['Accel', 'Decel', 'Constant']:
    phase_df = df[df['Phase'] == phase]  # 각 운동 상태별 데이터 필터링
    
    # RMSE(Root Mean Square Error) 계산
    # 예측값과 실제값의 차이를 제곱하여 평균을 구한 후 제곱근을 취함
    # 예측값과 실제값 간 오차의 크기를 정량, 종합적으로 평가
    """
    [RMSE의 물리적 의미]
    - 목표값과 실제값의 표준편차 개념
    - 0에 가까울수록 추종 성능 우수
    """
    # RMSE
    vel_rmse = np.sqrt(np.mean((phase_df['T_vel'] - phase_df['M_vel'])**2))
    acc_rmse = np.sqrt(np.mean((phase_df['T_acc'] - phase_df['M_acc'])**2))
    jerk_rmse = np.sqrt(np.mean((phase_df['T_jerk'] - phase_df['M_jerk'])**2))

    # Mean Error
    vel_mean_err = np.mean(np.abs(phase_df['T_vel'] - phase_df['M_vel']))
    acc_mean_err = np.mean(np.abs(phase_df['T_acc'] - phase_df['M_acc']))
    jerk_mean_err = np.mean(np.abs(phase_df['T_jerk'] - phase_df['M_jerk']))

    # Max Error
    vel_max_err = np.max(np.abs(phase_df['T_vel'] - phase_df['M_vel']))
    acc_max_err = np.max(np.abs(phase_df['T_acc'] - phase_df['M_acc']))
    jerk_max_err = np.max(np.abs(phase_df['T_jerk'] - phase_df['M_jerk']))

    # 피어슨 상관계수 계산
    # 피어슨 상관계수란, 두 변수 간의 선형 상관관계를 나타내는 지표. 두 변수 간의 관계를 정량적으로 평가하기 위함
    # 상관계수는 -1에서 1 사이의 값을 가지며, 0에 가까울수록 두 변수 간의 관계가 약함
    # 1에 가까울수록 강한 양의 상관관계, -1에 가까울수록 강한 음의 상관관계를 의미

    vel_corr = phase_df['T_vel'].corr(phase_df['M_vel'])
    acc_corr = phase_df['T_acc'].corr(phase_df['M_acc'])

    results.append({
        'Phase': phase,
        'Duration': len(phase_df),        # 구간 지속 시간(샘플 수)
        'Vel_RMSE': vel_rmse,             # 속도 RMSE
        'Vel_MeanError': vel_mean_err,    # 속도 Mean Error
        'Vel_MaxError': vel_max_err,      # 속도 Max Error
        'Acc_RMSE': acc_rmse,             # 가속도 RMSE
        'Acc_MeanError': acc_mean_err,    # 가속도 Mean Error
        'Acc_MaxError': acc_max_err,      # 가속도 Max Error
        'Jerk_RMSE': jerk_rmse,           # 저크 RMSE
        'Jerk_MeanError': jerk_mean_err,  # 저크 Mean Error
        'Jerk_MaxError': jerk_max_err,    # 저크 Max Error
        'Vel_Correlation': vel_corr,      # 속도 상관계수
        'Acc_Correlation': acc_corr       # 가속도 상관계수
    })

# ==================================================
# 5. 분석 결과 시각화 및 리포트
# ==================================================
summary_df = pd.DataFrame(results)

# [추가] 지표(컬럼) 의미 설명 사전
METRIC_DESC = {
    'Phase': '운동 구간(Accel=가속, Decel=감속, Constant=등속)',
    'Duration': '구간 지속 길이(샘플 수). 샘플링 주기가 1 ms면 1000 샘플 ≈ 1초',
    'Vel_RMSE': '속도 추종 오차의 RMS(제곱평균제곱근). 전체적/종합적 오차 크기',
    'Vel_MeanError': '속도 절대오차의 평균. 평균적으로 얼마나 틀리는지',
    'Vel_MaxError': '속도 절대오차의 최댓값. 최악의 순간 오차',
    'Acc_RMSE': '가속도 추종 오차의 RMS',
    'Acc_MeanError': '가속도 절대오차의 평균',
    'Acc_MaxError': '가속도 절대오차의 최댓값',
    'Jerk_RMSE': '저크(가가속도) 추종 오차의 RMS',
    'Jerk_MeanError': '저크 절대오차의 평균',
    'Jerk_MaxError': '저크 절대오차의 최댓값',
    'Vel_Correlation': '목표 속도 vs 실제 속도의 피어슨 상관계수(-1~1)',
    'Acc_Correlation': '목표 가속도 vs 실제 가속도의 피어슨 상관계수(-1~1)',
}

# 콘솔 출력 포매팅
print("\n" + "="*60)
print("운동 구간별 성능 비교".center(50))
print("="*60)
print(summary_df.to_string(index=False))  # 인덱스 제외 출력

print("\n" + "-"*60)
print(f"시스템 시간 지연: {time_delay:.4f} 샘플".center(50))
print("-"*60)

# [추가] 시간 지연 의미 보조 설명
print("\n[시간 지연 해석]")
print("- time_delay는 (샘플 단위)입니다. 샘플링 주기가 1 ms라면 time_delay × 1 ms가 실제 지연 시간입니다.")
print("- 양수(+)면 목표값 대비 실제값이 뒤따라오는(지연) 경향, 음수(-)면 선행하는 경향을 의미합니다.")

# [추가] 지표 의미 설명 섹션
print("\n[지표 설명]")
for col in summary_df.columns:
    desc = METRIC_DESC.get(col, '')
    if desc:
        print(f"- {col}: {desc}")


# # ==================================================
# # 6. 시각화: 시계열 데이터 비교
# # ==================================================
# plt.figure(figsize=(12, 6))
# plt.plot(df.index, df['T_vel'], label='Target Velocity (T_vel)', color='blue', linestyle='--')
# plt.plot(df.index, df['M_vel'], label='Motor Velocity (M_vel)', color='red', alpha=0.7)
# plt.xlabel('Time (samples)')
# plt.ylabel('Velocity')
# plt.title('Target vs Motor Velocity Over Time')
# plt.legend()
# plt.grid(True)
# plt.show(block =False)  # 블록하지 않고 다음 코드 실행 가능





# # Velocity, Acceleration, Jerk 비교 (3x1 서브플롯)
# fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

# # 1. Velocity 비교
# axs[0].plot(df.index, df['T_vel'], 'b--', label='Target Velocity', linewidth=1.5)
# axs[0].plot(df.index, df['M_vel'], 'r-', label='Motor Velocity', alpha=0.8)
# axs[0].set_ylabel('Velocity')
# axs[0].set_title('Velocity Comparison')
# axs[0].grid(True)
# axs[0].legend()

# # 2. Acceleration 비교
# axs[1].plot(df.index, df['T_acc'], 'b--', label='Target Acceleration', linewidth=1.5)
# axs[1].plot(df.index, df['M_acc'], 'r-', label='Motor Acceleration', alpha=0.8)
# axs[1].set_ylabel('Acceleration')
# axs[1].set_title('Acceleration Comparison')
# axs[1].grid(True)
# axs[1].legend()

# # 3. Jerk 비교
# axs[2].plot(df.index, df['T_jerk'], 'b--', label='Target Jerk', linewidth=1.5)
# axs[2].plot(df.index, df['M_jerk'], 'r-', label='Motor Jerk', alpha=0.8)
# axs[2].set_ylabel('Jerk')
# axs[2].set_xlabel('Time (samples)')
# axs[2].set_title('Jerk Comparison')
# axs[2].grid(True)
# axs[2].legend()

# plt.tight_layout()
# plt.show(block=False)




# ==================================================
# 7. 시각화: 운동 구간별 색상 구분
# ==================================================

"""
[기능 설명]
- 운동 구간별로 색상을 다르게 하여 시각적으로 구분
- 각 구간의 지속 시간과 성능을 한눈에 파악 가능
""" 

# 운동 구간 색상 매핑
phase_colors = {
    'Accel': (0.9, 0.95, 0.9),    # 연한 녹색 (가속 구간)
    'Decel': (0.95, 0.9, 0.9),    # 연한 빨강 (감속 구간)
    'Constant': (0.9, 0.9, 0.95)  # 연한 파랑 (등속 구간)
}

# 3x1 서브플롯 생성
fig, axs = plt.subplots(3, 1, figsize=(14, 14), sharex=True)

# 공통 x축 설정
x = df.index

# Velocity 비교
axs[0].plot(x, df['T_vel'], 'b--', label='Target Velocity', linewidth=1.5)
axs[0].plot(x, df['M_vel'], 'r-', label='Motor Velocity', alpha=0.8)
axs[0].set_ylabel('Velocity')
axs[0].set_title('Velocity Comparison')
axs[0].grid(True, linestyle=':', alpha=0.7)
axs[0].legend()

# Acceleration 비교
axs[1].plot(x, df['T_acc'], 'b--', label='Target Acceleration', linewidth=1.5)
axs[1].plot(x, df['M_acc'], 'r-', label='Motor Acceleration', alpha=0.8)
axs[1].set_ylabel('Acceleration')
axs[1].set_title('Acceleration Comparison')
axs[1].grid(True, linestyle=':', alpha=0.7)
axs[1].legend()

# Jerk 비교
axs[2].plot(x, df['T_jerk'], 'b--', label='Target Jerk', linewidth=1.5)
axs[2].plot(x, df['M_jerk'], 'r-', label='Motor Jerk', alpha=0.8)
axs[2].set_ylabel('Jerk')
axs[2].set_xlabel('Time (samples)')
axs[2].set_title('Jerk Comparison')
axs[2].grid(True, linestyle=':', alpha=0.7)
axs[2].legend()

# 운동 구간 배경색 추가 (모든 서브플롯에 적용)
for ax in axs:
    prev_phase = None
    start_idx = x[0]
    
    for i in x:
        current_phase = df.at[i, 'Phase']
        
        if prev_phase != current_phase:
            if prev_phase:
                # 구간 종료: 이전 구간 색칠
                ax.axvspan(start_idx, i-1, alpha=0.6, color=phase_colors[prev_phase])
            # 새 구간 시작
            start_idx = i
            prev_phase = current_phase
    
    # 마지막 구간 색칠
    if prev_phase:
        ax.axvspan(start_idx, x[-1], alpha=0.6, color=phase_colors[prev_phase])
    
    # 범례 추가
    # handles = [plt.Rectangle((0,0), 1, 1, color=phase_colors[p], alpha=0.3) for p in phase_colors]
    # labels = [f'{p} Phase' for p in phase_colors]
    # ax.legend(handles=handles, labels=labels, loc='upper right')

# 기존 plot의 라벨(선 범례) + 운동 구간 색상 범례 모두 표시
    line_handles, line_labels = ax.get_legend_handles_labels()
    phase_handles = [plt.Rectangle((0,0), 1, 1, color=phase_colors[p], alpha=0.8) for p in phase_colors]
    phase_labels = [f'{p} Phase' for p in phase_colors]
    ax.legend(handles=line_handles + phase_handles, labels=line_labels + phase_labels, loc='upper right')

plt.tight_layout()
plt.show()




