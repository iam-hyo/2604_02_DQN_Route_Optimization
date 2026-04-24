
# 도로 교통 환경 변수 설정
TRAFFIC_PARAMS = {
    "speed": {
        "mean_base": 40.0,  # 기본 평균 속도 (km/h)
        "std_dev": 5.0,      # 속도 변동 표준편차
    },
    "signal": {
        "cycle_length": 60, # 전체 신호 주기 (초)
        "green_ratio": 0.5, # 직진 신호 비율
        "yellow_time": 5    # 황색/좌회전 전환 시간 (초)
    }
}
