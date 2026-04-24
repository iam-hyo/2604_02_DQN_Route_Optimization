import torch
import json
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from environment import RoadNetworkEnv
from model import QNetwork

def run_visualization():
    # 1. 환경 및 데이터 로드 (topology.json 기반)
    with open('data/topology.json', 'r') as f:
        topology = json.load(f)
    
    # 이제 환경이 스스로 사이즈(state_size, action_size)를 계산합니다.
    env = RoadNetworkEnv(topology)
    
    # 2. 학습된 모델 불러오기
    # 하드코딩된 9 대신 env.action_size를 사용하세요!
    model = QNetwork(state_size=env.state_size, action_size=env.action_size)
    
    try:
        # 가중치 로드
        model.load_state_dict(torch.load("model.pth"))
        model.eval()
        print(f"성공: {env.action_size} 노드 대응 모델 가중치를 로드했습니다.")
    except RuntimeError as e:
        print(f"오류: 모델 구조가 일치하지 않습니다. 다시 학습이 필요할 수 있습니다.\n{e}")
        return
    except FileNotFoundError:
        print("오류: model.pth 파일이 없습니다.")
        return

    # 3. 최적 경로 추론 (Epsilon = 0)
    state = env.reset()
    path = [env.start_node]
    done = False
    
    print("\n--- [결과 분석] 에이전트의 최적 경로 추론 ---")
    while not done:
        adj_nodes = env.adj[env.current_node]
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            q_values = model(state_tensor)
        
        # 유효한 액션 중 최적 선택
        valid_q = {node: q_values[0][node-1].item() for node in adj_nodes}
        action = max(valid_q, key=valid_q.get)
        
        state, reward, done, info = env.step(action)
        path.append(action)
        
        print(f"노드 {path[-2]} -> {action} 이동 (소요시간: {info['travel_time']:.2f}s, 대기: {info['wait_time']:.2f}s)")
        
        if len(path) > 20: # 무한 루프 방지
            print("경로가 너무 깁니다. 학습이 덜 되었을 수 있습니다.")
            break

    print(f"\n최종 추천 경로: {' -> '.join(map(str, path))}")

    # 4. 시각화 (NetworkX)
    G = nx.DiGraph()
    pos = {node['id']: (node['pos'][0], node['pos'][1]) for node in topology['nodes']}
    
    for link in topology['links']:
        G.add_edge(link['src'], link['dst'])

    plt.figure(figsize=(10, 8))
    
    # 배경 노드/링크
    nx.draw_networkx_nodes(G, pos, node_size=800, node_color='lightgray')
    nx.draw_networkx_edges(G, pos, edge_color='gray', alpha=0.3, arrows=True)
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold')

    # 에이전트 경로 강조
    path_edges = list(zip(path, path[1:]))
    nx.draw_networkx_nodes(G, pos, nodelist=path, node_color='orange', node_size=900)
    nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color='red', width=3, arrows=True)

    plt.title(f"DQN Navigation Result: {' -> '.join(map(str, path))}")
    plt.show()

if __name__ == "__main__":
    run_visualization()