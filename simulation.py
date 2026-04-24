import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
from environment import RoadNetworkEnv
from model import QNetwork
from data.traffic_config import TRAFFIC_PARAMS

def generate_simulation_data(env, model):
    """DQN 모델로 경로를 추론하고, 애니메이션을 위한 초단위(Time-Series) 데이터를 생성합니다."""
    state = env.reset()
    done = False
    
    # 애니메이션 기록용 데이터
    history = {
        'time': [], 'x': [], 'y': [], 'speed': [], 
        'reward': [], 'wait': [], 'accel': [], 'distance': []
    }
    
    current_time = 0.0
    total_reward = 0.0
    total_distance = 0.0
    
    path_nodes = [env.start_node]
    curr_pos = np.array(env.nodes[env.start_node])
    
    while not done:
        adj_nodes = env.adj[env.current_node]
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = model(state_tensor)
        
        valid_q = {node: q_values[0][node-1].item() for node in adj_nodes}
        action = max(valid_q, key=valid_q.get)
        
        # 스텝 실행
        next_state, reward, done, info = env.step(action)
        path_nodes.append(action)
        
        target_pos = np.array(env.nodes[action])
        travel_time = info['travel_time']
        wait_time = info['wait_time']
        
        # 1. 대기 시간(Red Light) 기록
        if wait_time > 0:
            for t in np.linspace(0, wait_time, int(wait_time)):
                current_time += 1
                history['time'].append(current_time)
                history['x'].append(curr_pos[0])
                history['y'].append(curr_pos[1])
                history['speed'].append(0) # 정지
                history['wait'].append(wait_time)
                history['accel'].append(0)
                history['reward'].append(total_reward)
                history['distance'].append(total_distance)
        
        # 2. 이동 시간(Green Light) 기록
        speed_mps = 100 / travel_time # m/s
        for t in np.linspace(0, travel_time, int(travel_time)):
            current_time += 1
            ratio = t / travel_time
            interp_pos = curr_pos + (target_pos - curr_pos) * ratio
            
            history['time'].append(current_time)
            history['x'].append(interp_pos[0])
            history['y'].append(interp_pos[1])
            history['speed'].append(speed_mps * 3.6) # km/h 변환
            history['wait'].append(0)
            history['accel'].append(2.0 if t < 2 else 0.0) # 출발 시 가속도 묘사
            
            # 보상은 도착 시점에 반영
            history['reward'].append(total_reward + (reward * ratio)) 
            history['distance'].append(total_distance + (100 * ratio))
            
        curr_pos = target_pos
        total_reward += reward
        total_distance += 100
        state = next_state
        
        if len(path_nodes) > 40: break
        
    return history, path_nodes

def run_dashboard():
    # 1. 환경 및 모델 로드
    with open('data/topology.json', 'r') as f:
        topology = json.load(f)
    env = RoadNetworkEnv(topology)
    model = QNetwork(state_size=env.state_size, action_size=env.action_size)
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    # 2. 시뮬레이션 데이터 생성
    hist, path = generate_simulation_data(env, model)
    if not hist['time']:
        print("데이터 생성 실패. 모델이 학습되지 않았습니다.")
        return

    # 3. UI 레이아웃 설정 (GridSpec)
    fig = plt.figure(figsize=(14, 9))
    fig.canvas.manager.set_window_title("DQN Autonomous Navigation Dashboard")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 4, 3])

    # [영역 1] 상단 헤더 (텍스트 정보)
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis('off')
    txt_header = ax_header.text(0.5, 0.5, "", fontsize=14, ha='center', va='center', weight='bold', 
                                bbox=dict(facecolor='black', alpha=0.8, edgecolor='none', pad=10), color='cyan')

    # [영역 2] 2D 시뮬레이션 맵 (좌측)
    ax_map = fig.add_subplot(gs[1:, 0])
    ax_map.set_title("2D Grid Simulation & Traffic Lights")
    ax_map.set_xlim(-0.5, 4.5)
    ax_map.set_ylim(-0.5, 4.5)
    ax_map.grid(True, linestyle='--', alpha=0.5)
    
    # 노드 및 링크 그리기
    for link in topology['links']:
        p1 = env.nodes[link['src']]
        p2 = env.nodes[link['dst']]
        ax_map.plot([p1[0], p2[0]], [p1[1], p2[1]], color='gray', alpha=0.3, lw=2)
    
    # 노드(신호등) 스캐터
    node_x = [pos[0] for pos in env.nodes.values()]
    node_y = [pos[1] for pos in env.nodes.values()]
    scat_lights = ax_map.scatter(node_x, node_y, s=300, c='green', edgecolors='black', zorder=2)
    
    # 에이전트(차량) 마커
    car_marker, = ax_map.plot([], [], marker='s', color='blue', markersize=12, zorder=3)

    # [영역 3] 시간-거리 그래프 (우측 하단)
    ax_graph = fig.add_subplot(gs[1:, 1])
    ax_graph.set_title("Time-Distance Realtime Plot")
    ax_graph.set_xlabel("Time (sec)")
    ax_graph.set_ylabel("Distance (m)")
    ax_graph.set_xlim(0, max(hist['time']) + 10)
    ax_graph.set_ylim(0, max(hist['distance']) + 100)
    ax_graph.grid(True)
    
    line_dist, = ax_graph.plot([], [], color='orange', lw=2, label="Travel Distance")
    
    # 정지 구간(Red Light) 하이라이트용
    red_zones = []

    # 4. 애니메이션 업데이트 함수
    def update(frame):
        t = hist['time'][frame]
        
        # 헤더 업데이트
        header_text = (f"⏱ Time: {t:0.1f}s  |  🏎 Speed: {hist['speed'][frame]:0.1f} km/h  |  "
                       f"🚀 Accel: {hist['accel'][frame]:0.1f} m/s²\n"
                       f"⏳ Wait: {hist['wait'][frame]:0.1f}s  |  💰 Reward: {hist['reward'][frame]:0.1f}")
        txt_header.set_text(header_text)
        
        # 차량 이동 업데이트
        car_marker.set_data([hist['x'][frame]], [hist['y'][frame]])
        
        # 신호등 상태 업데이트 (주기 계산)
        cycle = TRAFFIC_PARAMS['signal']['cycle_length']
        colors = []
        for i, (nx, ny) in enumerate(env.nodes.values()):
            # 간단한 2D 신호 로직 시각화 (가로세로 위상 교차)
            # x, y 좌표를 활용해 오프셋을 다르게 줌
            offset = (nx + ny) * 5 
            is_green = ((t + offset) % cycle) < (cycle * 0.5)
            colors.append('limegreen' if is_green else 'crimson')
        scat_lights.set_color(colors)
        
        # 그래프 업데이트
        line_dist.set_data(hist['time'][:frame], hist['distance'][:frame])
        
        return txt_header, car_marker, scat_lights, line_dist

    # 애니메이션 실행 (interval=50은 재생 속도 조절)
    ani = animation.FuncAnimation(fig, update, frames=len(hist['time']), interval=30, blit=False)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_dashboard()