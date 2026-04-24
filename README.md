
# DQN 기반 가변 속도 및 신호등 최적 경로 학습

## 1. 프로젝트 목적
산업공학적 관점에서 실시간 교통 상황(변동 속도, 신호 대기)을 반영하여 시간과 연료 소모를 최소화하는 네비게이션 경로를 학습합니다.

## 2. 핵심 로직
- **State**: `[현재 노드, 누적 시간, 신호 잔여 시간]`. 단순히 위치만 아는 것이 아니라 '시각'에 따른 환경 변화를 인지합니다.
- **Reward**: `Time_Penalty + Fuel_Penalty(Acceleration) + Signal_Wait_Penalty`.
- **DQN Update**: Bellman Equation을 기반으로 MSE Loss를 계산하여 신경망 가중치를 업데이트합니다.

## 3. 확장 가이드
- `data/topology.json`: 동작구 등 실제 GIS 데이터를 노드/링크 형태로 변환하여 교체 가능합니다.
- `environment.py`: `get_link_speed` 메서드 내부에 실제 교통 API 호출 로직을 삽입할 수 있습니다.
- `main_dqn.py`: `calculate_reward` 함수 내에 구체적인 탄소 배출량이나 연료 소모 수식을 적용하십시오.
