# tools/generate_signals.py
import json
import random

def create_signal_json():
    signals = {}
    for i in range(1, 26):
        # 1. 좌회전 가능 여부 랜덤 부여 (약 70% 확률로 가능)
        allow_left = random.random() > 0.3 
        
        # 2. 현실적인 신호등화순서 및 시간 할당 (단위: 초)
        if allow_left:
            # 예: 녹색(직진) -> 좌회전 -> 황색 -> 적색
            sequence = ["green", "left", "yellow", "red"]
            durations = [random.randint(30, 50), random.randint(10, 20), 5, random.randint(30, 40)]
        else:
            # 예: 녹색(직진) -> 황색 -> 적색 (좌회전 불가 교차로)
            sequence = ["green", "yellow", "red"]
            durations = [random.randint(40, 60), 5, random.randint(30, 40)]
            
        cycle_len = sum(durations)
        
        signals[str(i)] = {
            "allow_left_turn": allow_left,
            "sequence": sequence,
            "durations": durations,
            "cycle_length": cycle_len,
            "offset": random.randint(0, cycle_len - 1) # 랜덤 오프셋
        }

    with open('data/node_signals.json', 'w') as f:
        json.dump(signals, f, indent=4)
    print("node_signals.json 생성 완료!")

if __name__ == "__main__":
    create_signal_json()