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

class DQNAgent:
    # [수정 1] 초기화 시 전체 노드 리스트(node_list)를 받아 번역기를 만듭니다.
    def __init__(self, state_size, action_size, node_list):
        self.state_size = state_size
        self.action_size = action_size
        
        # 🌟 핵심: 문자열 노드('01a') <-> 숫자 인덱스(0~63) 번역기 생성
        self.node_to_idx = {node: idx for idx, node in enumerate(node_list)}
        self.idx_to_node = {idx: node for idx, node in enumerate(node_list)}
        
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95    
        self.epsilon = 1.0   
        self.epsilon_min = 0.05
        # [팁] 노드가 64개로 늘어났으므로 탐험을 더 길게 하도록 decay 값을 올렸습니다 (0.990 -> 0.995)
        self.epsilon_decay = 0.995 
        
        self.model = QNetwork(state_size, action_size)
        self.target_model = copy.deepcopy(self.model)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def act(self, state, valid_actions):
        if np.random.rand() <= self.epsilon:
            return random.choice(valid_actions)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        
        # [수정 2] int(node)-1 대신 번역기(node_to_idx)를 사용해 인덱스를 찾습니다.
        valid_q = {node: q_values[0][self.node_to_idx[node]].item() for node in valid_actions}
        
        return max(valid_q, key=valid_q.get)

    def replay(self, batch_size):
        if len(self.memory) < batch_size: return
        minibatch = random.sample(self.memory, batch_size)
        
        # [핵심 수정 2] 저장했던 next_valid를 꺼내옵니다.
        for state, action, reward, next_state, done, next_valid in minibatch:
            target = reward
            if not done:
                next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
                
                # 64개 전체에서 max를 찾는게 아니라, '실제로 갈 수 있는 길' 중에서만 max를 찾습니다.
                with torch.no_grad():
                    next_q_values = self.target_model(next_state_tensor)[0]
                
                if next_valid: # 갈 수 있는 길이 있다면
                    valid_next_q = [next_q_values[self.node_to_idx[n]].item() for n in next_valid]
                    max_next_q = max(valid_next_q)
                else:
                    max_next_q = 0.0
                    
                target = reward + self.gamma * max_next_q
            
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            target_f = self.model(state_tensor)
            
            action_idx = self.node_to_idx[action]
            target_f[0][action_idx] = target
            
            self.optimizer.zero_grad()
            loss = nn.MSELoss()(self.model(state_tensor), target_f)
            loss.backward()
            self.optimizer.step()
            
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

if __name__ == "__main__":
    episodes = 500
    batch_size = 64
    
    with open('data/topology.json', 'r') as f:
        topology = json.load(f)
    
    env = RoadNetworkEnv(topology, start_hour=7.0)
    
    # [수정 4] 환경에서 모든 노드의 이름을 가져와 정렬한 뒤 리스트로 만듭니다.
    # 정렬(sorted)을 해야 매번 실행할 때마다 번역기 인덱스가 뒤죽박죽 섞이지 않습니다.
    node_list = sorted(list(env.nodes.keys()))
    
    # 에이전트를 만들 때 번역기 재료(node_list)를 같이 넘겨줍니다.
    agent = DQNAgent(state_size=env.state_size, action_size=env.action_size, node_list=node_list)
    
    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        total_fuel = 0.0 
        
        while True:
            valid_actions = env.get_valid_actions()
            
            if not valid_actions:
                total_reward -= 500
                print(f"⚠️ [막다른 길 사고] 노드 {env.current_node}에서 더 이상 갈 곳이 없습니다.")
                break
                
            action = agent.act(state, valid_actions)
            next_state, reward, done, info = env.step(action)
            
            # [핵심 수정 1] next_state에서 갈 수 있는 '합법적인 다음 길'을 미리 구해서 같이 저장합니다!
            next_valid_actions = env.get_valid_actions() 
            
            # memory에 next_valid_actions를 추가로 append 합니다.
            agent.memory.append((state, action, reward, next_state, done, next_valid_actions))
            
            state = next_state
            total_reward += reward
            
            if 'fuel_cost' in info:
                total_fuel += info['fuel_cost']
            
            if done:
                death_reason = info.get("msg", "")
                if death_reason == "Illegal Left Turn":
                    print(f"⚠️ [불법 좌회전 사고] 노드: {env.current_node}")
                break
        
        agent.replay(batch_size)
        
        if (e + 1) % 15 == 0:
            agent.update_target_network()
            
        if (e + 1) % 50 == 0:
            print(f"Episode: {e+1}/{episodes}, Reward: {total_reward:.2f}, Fuel: {total_fuel:.2f}, Epsilon: {agent.epsilon:.3f}")

    torch.save(agent.model.state_dict(), "model.pth")
    print("\n학습 완료 및 model.pth 저장됨.")