# tools/generate_csv.py (한 번만 실행해서 CSV를 만드세요)
import csv
import random

def create_speed_csv():
    # 5x5 격자의 모든 링크(상/하/좌/우 양방향) 생성 로직
    links = []
    for i in range(1, 26):
        # 상(Up), 하(Down), 좌(Left), 우(Right)
        if i > 5: links.append(f"{i}_{i-5}")     # Up
        if i <= 20: links.append(f"{i}_{i+5}")   # Down
        if i % 5 != 1: links.append(f"{i}_{i-1}") # Left
        if i % 5 != 0: links.append(f"{i}_{i+1}") # Right

    with open('data/speed_data.csv', 'w', newline='') as f:
        # 헤더: 링크명, t_0(07:00) ~ t_11(07:55)
        headers = ['link_id'] + [f't_{j}' for j in range(12)]
        writer = csv.writer(f)
        writer.writerow(headers)
        
        for link in links:
            # 기본속도 30~50 사이에서 시간대별로 변하는 가상의 교통 흐름 생성
            base = random.uniform(30, 50)
            # 출근 시간(t_3 ~ t_6)에 속도가 떨어지는 현상 반영
            speeds = [round(base - (15 if 3 <= t <= 6 else random.uniform(0, 5)), 1) for t in range(12)]
            # 속도가 5 이하로 떨어지지 않게 방어
            speeds = [max(5.0, s) for s in speeds] 
            writer.writerow([link] + speeds)

if __name__ == "__main__":
    create_speed_csv()
    print("speed_data.csv 생성 완료!")