import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
from environment import RoadNetworkEnv
from model import QNetwork

def generate_simulation_data(env, model):
    """DQN 모델로 경로를 추론하고, 애니메이션용 초단위 시계열 데이터를 생성합니다."""
    state = env.reset()
    env.current_time = 0.0 # 시각화용 시간 고정
    done = False
    
    # 🌟 [여기에 추가하세요!] 노드 번역기 생성
    node_list = sorted(list(env.nodes.keys()))
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    history = {
        'time': [], 'x': [], 'y': [], 'reward': [], 
        'wait': [], 'fuel': [], 'event': []
    }
    
    current_time = 0.0
    total_reward = 0.0
    total_fuel = 0.0
    
    curr_node = env.start_node
    curr_pos = np.array(env.nodes[curr_node])
    
    while not done:
        adj_nodes = env.get_valid_actions()
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = model(state_tensor)
        
        valid_q = {node: q_values[0][node_to_idx[node]].item() for node in adj_nodes}
        action = max(valid_q, key=valid_q.get)
        next_pos = np.array(env.nodes[action])
        
        next_state, reward, done, info = env.step(action)
        
        t_time = info.get('travel_time', 0)
        w_time = info.get('wait_time', 0)
        fuel = info.get('fuel_cost', 0)
        
        # 1. 주행 구간 보간 (1초 단위 프레임 생성)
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
                history['wait'].append(w_time - i) # 남은 대기 시간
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
    model = QNetwork(env.state_size, env.action_size)
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    hist = generate_simulation_data(env, model)
    if not hist['time']: return

    # --- 시각화 설정 ---
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 도로망 그리기
    for link in topology['links']:
        p1, p2 = env.nodes[str(link['src'])], env.nodes[str(link['dst'])]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'gray', lw=2, zorder=1)

    # 교차로(노드)를 그릴 Scatter 준비
    node_x = [pos[0] for pos in env.nodes.values()]
    node_y = [pos[1] for pos in env.nodes.values()]
    node_ids = list(env.nodes.keys())
    
    # 신호등 상태를 보여줄 노드 산점도
    nodes_scatter = ax.scatter(node_x, node_y, s=300, c='gray', zorder=2, edgecolors='black')
    
    # 자동차 마커
    car_marker, = ax.plot([], [], 'ro', markersize=12, zorder=3, label="Agent Car")
    
    # 상단 정보 텍스트 (시간, 연료, 보상)
    txt_header = ax.text(0.05, 0.95, "", transform=ax.transAxes, fontsize=12, 
                         bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

    def _get_signal_color(node_id, abs_time):
        """현재 시간에 해당 노드의 신호등이 무슨 색인지 계산"""
        sig = env.signal_db.get(node_id)
        if not sig: return 'gray'
        
        cycle = sig['cycle_length']
        local_time = (abs_time + sig['offset']) % cycle
        
        passed_time = 0
        for phase, duration in zip(sig['sequence'], sig['durations']):
            if passed_time <= local_time < passed_time + duration:
                if phase == 'green': return 'limegreen' # 직진
                if phase == 'left': return 'dodgerblue' # 좌회전 (파란색)
                if phase == 'yellow': return 'gold'     # 황색
                if phase == 'red': return 'tomato'      # 적색
            passed_time += duration
        return 'gray'

    def update(frame):
        t = hist['time'][frame]
        abs_time = env.start_time_sec + t
        
        # 헤더 업데이트
        header_text = (f"⏱ Time: 07:{int(t//60):02d}:{int(t%60):02d} ({hist['event'][frame]})\n"
                       f"⛽ Fuel Used: {hist['fuel'][frame]:.1f} L\n"
                       f"⏳ Wait Left: {hist['wait'][frame]:.0f} s\n"
                       f"💰 Reward: {hist['reward'][frame]:.0f}")
        txt_header.set_text(header_text)
        
        # 차량 이동
        car_marker.set_data([hist['x'][frame]], [hist['y'][frame]])
        
        # 전체 교차로 신호등 색상 실시간 업데이트
        colors = [_get_signal_color(nid, abs_time) for nid in node_ids]
        nodes_scatter.set_color(colors)
        nodes_scatter.set_edgecolors('black')
        
        return car_marker, nodes_scatter, txt_header

    ani = animation.FuncAnimation(fig, update, frames=len(hist['time']), interval=100, blit=False)

    # ==========================================
    # 🌟 [추가된 부분] GIF로 저장하는 코드
    # ==========================================
    # print("🎬 GIF 파일로 저장 중입니다. (약 10~30초 정도 소요됩니다...)")
    # # fps=15 정도면 용량과 부드러움이 PPT에 딱 적당합니다.
    # ani.save("traffic_simulation.gif", writer="pillow", fps=15) 
    # print("✅ 'traffic_simulation.gif' 저장 완료! (PPT에 바로 드래그해서 넣으세요)")
    # ==========================================
    
    plt.title("Traffic Signal & Routing Simulation")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    run_simulation()