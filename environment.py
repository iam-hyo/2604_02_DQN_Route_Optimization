import numpy as np
import random
from data.traffic_config import TRAFFIC_PARAMS

class RoadNetworkEnv:
    def __init__(self, topology):
        # 1. 토폴로지 데이터 로드
        self.meta = topology['metadata']
        self.nodes = {n['id']: n['pos'] for n in topology['nodes']}
        self.links = {link['id']: link for link in topology['links']}
        
        # 2. 인접 리스트 (가갈 수 있는 노드 목록) 구성
        self.adj = {}
        for link in topology['links']:
            if link['src'] not in self.adj: self.adj[link['src']] = []
            self.adj[link['src']].append(link['dst'])
        
        # 3. 메타데이터 설정
        self.start_node = self.meta['start_node']
        self.goal_node = self.meta['goal_node']
        self.max_steps = self.meta['max_steps']
        
        # 4. DQN 에이전트가 참고할 정보
        self.state_size = 3  # [현재노드, 시간, 신호잔여]
        self.action_size = 25 # 5x5 격자이므로 25 (또는 max(nodes.keys()))
        
        # 초기화 호출
        self.reset()

    def reset(self):
        """에피소드 시작 시 환경 초기화"""
        self.current_node = self.start_node
        self.current_time = 0.0
        self.steps = 0
        self.visited_nodes = [] # 방문 기록 초기화
        
        # 목표 지점까지의 초기 거리 계산
        self.prev_dist = self._get_manhattan_dist(self.start_node, self.goal_node)
        return self._get_state()

    def _get_state(self):
        """현재 상태를 벡터(numpy array)로 반환"""
        cycle_len = TRAFFIC_PARAMS['signal']['cycle_length']
        rem_signal = cycle_len - (self.current_time % cycle_len)
        
        # State: [현재노드, 현재시간(정규화), 신호잔여(정규화)]
        return np.array([
            self.current_node, 
            self.current_time / 500.0, 
            rem_signal / float(cycle_len)
        ], dtype=np.float32)

    def _get_manhattan_dist(self, n1, n2):
        """두 노드 간의 맨해튼 거리 계산"""
        p1, p2 = self.nodes[n1], self.nodes[n2]
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def get_valid_actions(self):
        """현재 노드에서 갈 수 있는 노드 리스트 반환"""
        return self.adj.get(self.current_node, [])

    def step(self, action):
        """에이전트의 행동을 받아 환경을 한 스텝 진행"""
        link_id = f"{self.current_node}_{action}"
        if link_id not in self.links:
            # 갈 수 없는 길을 가려 할 때 (비정상 상황) 강제 종료 및 벌점
            return self._get_state(), -500, True, {}

        link = self.links[link_id]
        
        # 1. 주행 시뮬레이션 (속도 및 신호 반영)
        speed = max(5, random.gauss(TRAFFIC_PARAMS['speed']['mean_base'], TRAFFIC_PARAMS['speed']['std_dev']))
        travel_time = (link['len'] / (speed / 3.6))
        
        wait_time = 0
        cycle = TRAFFIC_PARAMS['signal']['cycle_length']
        # 빨간불 구간이면 대기 시간 발생
        if (self.current_time % cycle) > (cycle * TRAFFIC_PARAMS['signal']['green_ratio']):
            wait_time = cycle - (self.current_time % cycle)
            
        self.current_time += (travel_time + wait_time)
        
        # 2. 이동 기록 및 노드 업데이트
        self.visited_nodes.append(self.current_node)
        self.current_node = action
        self.steps += 1
        
        # 3. 보상 및 종료 여부 계산
        reward, done = self._calculate_reward(action, travel_time, wait_time)
        
        return self._get_state(), reward, done, {
            "travel_time": travel_time,
            "wait_time": wait_time
        }
        
        
    def _calculate_reward(self, action, t_time, w_time):
        """보상 함수 (Reward Shaping 포함)"""
        reward = -10 # 매 스텝 소모되는 기본 패널티
       
        
        # [Penalty] 재방문(루프) 방지
        if action in self.visited_nodes:
            reward -= 50
            
            
        # [Reward] 목적지와의 거리 변화량 (Delta Distance)
        curr_dist = self._get_manhattan_dist(action, self.goal_node)
        
        # [핵심] 가까워지면 큰 보상, 멀어지면 큰 벌점을 주어 확실한 방향성을 제시
        if curr_dist < self.prev_dist:
            reward += 30 # 올바른 방향으로 전진
        elif curr_dist > self.prev_dist:
            reward -= 30 # 반대 방향으로 후퇴
            
        self.prev_dist = curr_dist
        
        # [Penalty] 물리적 시간 비용
        reward -= (t_time * 1.5 + w_time * 4.0)
        
        # 종료 조건 (목표 도착 또는 최대 스텝 초과)
        is_goal = (action == self.goal_node)
        is_timeout = (self.steps >= self.max_steps)
        done = is_goal or is_timeout
        
        if is_goal:
            reward += 3000 # 도착 보너스 상향 (반드시 도착해야 한다는 강력한 동기 부여)
            
        return reward, done