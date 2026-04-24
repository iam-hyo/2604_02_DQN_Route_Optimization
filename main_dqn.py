import torch
import torch.nn as nn
import torch.optim as optim
import random
import json
import numpy as np
import copy
from collections import deque
from environment import RoadNetworkEnv
from model import QNetwork

# 1. 보상 함수: '상대적 거리 변화'와 '시간/신호 비용'을 결합
def calculate_reward(action, info, prev_dist, visited_nodes, node_pos, goal_id=5):
    next_node = action
    curr_pos = node_pos[next_node]
    goal_pos = node_pos[goal_id] # 목표 노드(5번)의 좌표 자동 추출
    
    # 현재 목적지까지의 Manhattan 거리 계산
    new_dist = abs(goal_pos[0] - curr_pos[0]) + abs(goal_pos[1] - curr_pos[1])
    
    reward = -10 # 기본 스텝 패널티
    
    # 재방문 벌점
    if next_node in visited_nodes:
        reward -= 80
    
    # 거리 변화량 보상
    dist_diff = prev_dist - new_dist
    reward += (dist_diff * 50)
    
    # 물리 비용
    reward -= (info['travel_time'] * 0.5 + info['wait_time'] * 1.5)
    
    if info['is_goal']:
        reward += 2000
        
    return reward, new_dist


# 2. DQN 에이전트 (Target Network 적용 버전)
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000) # 저장되는 데이터 길이, 랜덤으로 뽑아서 재사용
        self.gamma = 0.95    # 할인율
        self.epsilon = 1.0   # 탐험율
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.990
        
        # 메인 모델과 타겟 모델 분리 (학습 안정화)
        self.model = QNetwork(state_size, action_size)
        self.target_model = copy.deepcopy(self.model)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def update_target_network(self):
        # 타겟 모델의 가중치를 메인 모델과 동기화
        self.target_model.load_state_dict(self.model.state_dict())

    def act(self, state, adj_nodes):
        if np.random.rand() <= self.epsilon:
            return random.choice(adj_nodes)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        
        # 유효한 인접 노드 중 최적값 선택
        valid_q = {node: q_values[0][node-1].item() for node in adj_nodes}
        return max(valid_q, key=valid_q.get)

    def replay(self, batch_size):
        if len(self.memory) < batch_size: return
        minibatch = random.sample(self.memory, batch_size)
        
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
                # 타겟 모델로 미래 가치 예측 (학습 안정성의 핵심)
                target = (reward + self.gamma * torch.max(self.target_model(next_state_tensor)).item())
            
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            target_f = self.model(state_tensor)
            # 텐서 인덱스는 0부터 시작하므로 노드 번호 - 1
            target_f[0][action-1] = target
            
            self.optimizer.zero_grad()
            loss = nn.MSELoss()(self.model(state_tensor), target_f)
            loss.backward()
            self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# 3. 메인 실행 루프
if __name__ == "__main__":
    episodes = 8000
    batch_size = 64
    
    with open('data/topology.json', 'r') as f:
        topology = json.load(f)
    
    env = RoadNetworkEnv(topology)
    # env에서 직접 사이즈를 가져옴으로써 하드코딩 제거
    agent = DQNAgent(state_size=env.state_size, action_size=env.action_size)
    
    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        
        while True:
            # 환경에서 가능한 행동들만 선택하도록 제약
            valid_actions = env.get_valid_actions()
            action = agent.act(state, valid_actions)
            
            # 환경은 이제 reward를 직접 줍니다.
            next_state, reward, done, _ = env.step(action)
            
            agent.memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        agent.replay(batch_size)
        
        # 15 에피소드마다 타겟 네트워크 업데이트
        if (e + 1) % 15 == 0:
            agent.update_target_network()
            
        if (e + 1) % 50 == 0:
            print(f"Episode: {e+1}/{episodes}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.2f}")

    # 모델 저장
    torch.save(agent.model.state_dict(), "model.pth")
    print("\n학습 완료 및 model.pth 저장됨.")