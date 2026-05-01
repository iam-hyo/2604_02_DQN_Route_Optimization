import numpy as np
import random
import json
import csv

class RoadNetworkEnv:
    def __init__(self, topology, start_hour=7.0):
        self.meta = topology['metadata']
        self.nodes = {str(n['id']): n['pos'] for n in topology['nodes']}
        self.links = {str(l['id']): l for l in topology['links']}
        
        self.adj = {}
        for l in topology['links']:
            src, dst = str(l['src']), str(l['dst'])
            if src not in self.adj: self.adj[src] = []
            self.adj[src].append(dst)
            
        self.start_node = str(self.meta['start_node'])
        self.goal_nodes = [str(g) for g in self.meta['goal_nodes']]
        self.max_steps = self.meta['max_steps']
        
        # 데이터 로드
        self.speed_db = {}
        self._load_csv_data()
        with open('data/node_signals.json', 'r') as f:
            self.signal_db = json.load(f)
            
        self.start_time_sec = int(start_hour * 3600)
        self.state_size = 10 # 확장된 State 유지
        self.action_size = 64 # 64개 노드 대응
        self.reset()

    def _load_csv_data(self):
        with open('data/speed_data.csv', 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.speed_db[row['link_id']] = [float(row[f't_{i}']) for i in range(12)]

    def reset(self):
        self.current_node = self.start_node
        self.previous_node = self.start_node
        self.current_time = 0.0
        self.steps = 0
        self.visited_nodes = [self.start_node]
        return self._get_state()

    def _get_link_speed(self, link_id):
        abs_time = self.start_time_sec + self.current_time
        time_index = min(int((abs_time - 7*3600) // 300), 11)
        speeds = self.speed_db.get(link_id, [35.0]*12)
        return max(5.0, random.gauss(speeds[time_index], 3.0))

    def _get_state(self):
        # 교차로 ID 추출 (앞의 두 글자, 예: '01a' -> '01')
        intersection_id = self.current_node[:2]
        
        # 신호 정보 계산
        sig = self.signal_db.get(intersection_id, {"cycle_length": 60, "offset": 0, "sequence": [], "durations": []})
        abs_time = self.start_time_sec + self.current_time
        local_time = (abs_time + sig['offset']) % sig['cycle_length']
        
        # 현재 페이즈 계산 (단순화)
        s_rem = (sig['cycle_length'] - local_time) / sig['cycle_length']
        
        state = [
            0.0, # previous_node 인덱스 (DQN 내부 매핑 필요)
            0.0, # current_node 인덱스
            self.current_time / 3600.0,
            s_rem, 0.0, # 신호 정보
            1.0 if sig.get('allow_left_turn') else 0.0,
            0.5, 0.5, 0.5, 0.5 # 주변 속도 (샘플)
        ]
        return np.array(state, dtype=np.float32)

    def step(self, action):
        action_str = str(action)
        link_id = f"{self.current_node}_{action_str}"
        
        if link_id not in self.links:
            return self._get_state(), -100, True, {"msg": "No Link"}

        link = self.links[link_id]
        speed = self._get_link_speed(link_id)
        travel_time = link['len'] / (speed / 3.6)
        
        self.current_time += travel_time
        self.previous_node = self.current_node
        self.current_node = action_str
        self.steps += 1
        
        is_goal = self.current_node in self.goal_nodes
        is_timeout = self.steps >= self.max_steps
        
        reward = -1 # 타임 패널티
        if is_goal: reward += 5000
        
        return self._get_state(), reward, is_goal or is_timeout, {"travel_time": travel_time, "fuel_cost": travel_time*0.1}

    def get_valid_actions(self):
        """현재 노드에서 갈 수 있는 합법적인 노드 리스트 반환"""
        raw_actions = self.adj.get(str(self.current_node), [])
        legal_actions = []
        
        curr_intersection = str(self.current_node)[:2] # 예: '09a' -> '09'
        prev_intersection = str(self.previous_node)[:2]
        
        for action in raw_actions:
            next_node = str(action)
            next_intersection = next_node[:2]
            
            # [핵심 방어막] 교차로 내부 무한 뺑뺑이 금지
            # 방금 교차로 내부에서 움직였는데(예: 09d -> 09a), 또 내부로 가려 한다면?
            if curr_intersection == prev_intersection and curr_intersection == next_intersection:
                if self.previous_node != self.current_node: # 처음 출발할 때가 아니라면
                    continue # 불법입니다! (교차로를 빠져나가야 함)
                    
            # U턴 방지 (방금 온 길로 즉시 되돌아가기)
            if next_node == self.previous_node:
                continue
                
            legal_actions.append(next_node)
            
        return legal_actions
    
    def _calculate_fuel(self, travel_time, wait_time, speed):
        """[핵심 추가] 향후 VT-macro 교체를 위한 임시 연료 모델"""
        idle_fuel_rate = 0.5  # 초당 대기 연료 (공회전)
        drive_fuel_rate = 0.1 # 주행 연료 가중치
        return (wait_time * idle_fuel_rate) + (travel_time * speed * drive_fuel_rate)

    def _calculate_reward(self, action, t_time, w_time, speed):
        reward = 0 
        
        total_time = t_time + w_time
        reward -= total_time * 5.0 
        
        fuel_cost = self._calculate_fuel(t_time, w_time, speed)
        reward -= fuel_cost * 10.0  
        
        is_goal = (action in self.goal_nodes)
        is_timeout = (self.steps >= self.max_steps)
        done = is_goal or is_timeout
        
        if is_goal:
            # 3. 도착 보너스 하향 (5000 -> 1000)
            # 이제 목적지 보상이 너무 크지 않으므로, 뺑뺑이 돌며 깎이는 패널티가 무서워서 무조건 최단거리로 달립니다.
            reward += 1000
            
        return reward, done