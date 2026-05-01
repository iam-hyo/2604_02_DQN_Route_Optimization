import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from environment import RoadNetworkEnv
from model import QNetwork

def generate_simulation_data(env, model):
    """DQN 모델로 경로를 추론하고, 애니메이션용 초단위 시계열 데이터를 생성합니다."""
    state = env.reset()
    env.current_time = 0.0 # 시각화용 시간 고정
    done = False
    
    # 🌟 [필수] 문자열 노드('01a')를 인덱스로 바꾸는 번역기 생성
    node_list = sorted(list(env.nodes.keys()))
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}
    
    history = {
        'time': [], 'x': [], 'y': [], 'reward': [], 
        'wait': [], 'fuel': [], 'event': []
    }
    
    current_time = 0.0
    total_reward = 0.0
    total_fuel = 0.0
    
    curr_node = env.current_node
    curr_pos = np.array(env.nodes[curr_node])
    
    while not done:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            print("⚠️ 시뮬레이션 중 막다른 길 도달! (학습 부족 또는 경로 없음)")
            break
            
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = model(state_tensor)[0]
        
        valid_q = {node: q_values[node_to_idx[node]].item() for node in valid_actions}
        action = max(valid_q, key=valid_q.get)
        
        next_pos = np.array(env.nodes[action])
        next_state, reward, done, info = env.step(action)
        
        t_time = info.get('travel_time', 1.0)
        w_time = info.get('wait_time', 0.0)
        fuel = info.get('fuel_cost', 0.0)
        
        # 1. 주행 구간 보간 (1초 단위 프레임)
        steps = max(int(t_time), 1)
        for i in range(steps):
            ratio = i / steps
            pos = curr_pos + (next_pos - curr_pos) * ratio
            current_time += (t_time / steps)
            
            history['time'].append(current_time)
            history['x'].append(pos[0])
            history['y'].append(pos[1])
            history['wait'].append(0)
            history['fuel'].append(total_fuel)
            history['reward'].append(total_reward)
            history['event'].append('Driving')

        # 2. 대기 구간 보간 (신호등 대기)
        if w_time > 0:
            wait_steps = int(w_time)
            for i in range(wait_steps):
                current_time += 1
                history['time'].append(current_time)
                history['x'].append(next_pos[0])
                history['y'].append(next_pos[1])
                history['wait'].append(w_time - i)
                history['fuel'].append(total_fuel)
                history['reward'].append(total_reward)
                history['event'].append('Waiting')

        curr_node = action
        curr_pos = next_pos
        total_reward += reward
        total_fuel += fuel
        state = next_state
        
    return history


def run_simulation():
    with open('data/topology.json', 'r') as f:
        topology = json.load(f)
        
    env = RoadNetworkEnv(topology, start_hour=7.0)
    
    # 🌟 모델 로드 시 번역기 적용
    model = QNetwork(env.state_size, env.action_size)
    try:
        model.load_state_dict(torch.load("model.pth"))
        model.eval()
    except FileNotFoundError:
        print("❌ model.pth 파일이 없습니다. 학습을 먼저 진행해주세요.")
        return

    hist = generate_simulation_data(env, model)
    if not hist['time']: return

    # --- 시각화 설정 ---
    fig, ax = plt.subplots(figsize=(14, 12)) # 64개 노드이므로 창 크기를 키움
    
    # 상단 HUD (정보창)
    txt_header = ax.text(0.02, 0.98, "", transform=ax.transAxes, fontsize=12, 
                         va='top', bbox=dict(facecolor='white', alpha=0.9, edgecolor='black'))

    speed_texts = {}
    
    # 1. 링크(도로) 그리기 및 평균 속도 텍스트 배치
    for link_id, link in env.links.items():
        p1 = env.nodes[link['src']]
        p2 = env.nodes[link['dst']]
        
        # 화살표로 통행 방향 표시
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", color="gray", lw=1.5, alpha=0.6))
        
        # 교차로 내부 링크(10m)가 아닌, 외부 연결 도로(100m)에만 속도 표시 (가시성 확보)
        if link['len'] > 20:
            mid_x = (p1[0] + p2[0]) / 2
            mid_y = (p1[1] + p2[1]) / 2
            # 흰색 배경박스(bbox)를 씌워 선과 겹쳐도 글씨가 잘 보이게 함
            txt = ax.text(mid_x, mid_y, "00", fontsize=9, color='darkblue', fontweight='bold', 
                          ha='center', va='center', bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
            speed_texts[link_id] = txt

    # 2. 노드 그리기 및 노드 번호(ID) 표시
    node_scatters = {}
    for nid, pos in env.nodes.items():
        sc = ax.scatter(pos[0], pos[1], s=180, zorder=3, edgecolors='black', facecolors='lightgray')
        node_scatters[nid] = sc
        # 노드 번호를 노드 바로 위에 표시
        ax.text(pos[0], pos[1] + 15, nid, fontsize=8, ha='center', fontweight='bold', zorder=4)
        
    # 출발지 / 도착지 별도 표시
    ax.scatter(env.nodes[env.start_node][0], env.nodes[env.start_node][1], s=300, facecolors='none', edgecolors='lime', lw=3, zorder=2)
    for g in env.goal_nodes:
        if g in env.nodes:
            ax.scatter(env.nodes[g][0], env.nodes[g][1], s=300, facecolors='none', edgecolors='gold', lw=3, zorder=2)

    # 3. 에이전트 차량 마커 (가장 위에 그려지도록 zorder=5)
    car_marker, = ax.plot([], [], 'ro', markersize=14, zorder=5, label="Agent Car")

    def update(frame):
        t = hist['time'][frame]
        abs_time = env.start_time_sec + t
        
        # 헤더 업데이트
        header_text = (f"⏱ Time: 07:{int(t//60):02d}:{int(t%60):02d} ({hist['event'][frame]})\n"
                       f"⛽ Fuel: {hist['fuel'][frame]:.1f} L\n"
                       f"⏳ Wait: {hist['wait'][frame]:.0f} s\n"
                       f"💰 Reward: {hist['reward'][frame]:.0f}")
        txt_header.set_text(header_text)
        
        car_marker.set_data([hist['x'][frame]], [hist['y'][frame]])
        
        # [기능 1] 외부 도로 실시간 속도 업데이트 (5분 단위 갱신 반영)
        time_index = max(0, min(int((abs_time - 7*3600) // 300), 11))
        for link_id, txt in speed_texts.items():
            speeds = env.speed_db.get(link_id, [35.0]*12)
            current_speed = speeds[time_index]
            txt.set_text(f"{current_speed:.0f}km")

        # [기능 2] 교차로 신호등 페이즈 실시간 업데이트
        for inter_id, sig in env.signal_db.items():
            cycle = sig['cycle_length']
            local_time = (abs_time + sig['offset']) % cycle
            
            passed = 0
            current_phase = 'green'
            for phase, dur in zip(sig['sequence'], sig['durations']):
                if passed <= local_time < passed + dur:
                    current_phase = phase
                    break
                passed += dur
                
            # NS(남북 - b, c 노드)와 EW(동서 - a, d 노드)의 색상을 교차 적용
            if current_phase == 'green':      ns_color, ew_color = 'limegreen', 'tomato'
            elif current_phase == 'left':     ns_color, ew_color = 'dodgerblue', 'tomato'
            elif current_phase == 'yellow':   ns_color, ew_color = 'gold', 'tomato'
            else:                             ns_color, ew_color = 'tomato', 'limegreen'
            
            # 노드 색상 적용
            for suffix in ['b', 'c']: # 남/북 노드
                if f"{inter_id}{suffix}" in node_scatters:
                    node_scatters[f"{inter_id}{suffix}"].set_facecolors(ns_color)
            for suffix in ['a', 'd']: # 동/서 노드
                if f"{inter_id}{suffix}" in node_scatters:
                    node_scatters[f"{inter_id}{suffix}"].set_facecolors(ew_color)

        return [car_marker, txt_header]

    ani = animation.FuncAnimation(fig, update, frames=len(hist['time']), interval=80, blit=False)
    
    plt.title("4x4 Traffic Routing Simulation (Signals & Speeds)", fontsize=14, fontweight='bold')
    plt.axis('equal') # 비율 유지
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_simulation()