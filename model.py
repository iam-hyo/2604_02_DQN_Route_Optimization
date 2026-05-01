import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        # 1. 공통 특성 추출기 (상황 파악)
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 128)

        # [Dueling 핵심 1] Value Stream: "현재 내가 있는 교차로 자체의 가치(점수)는 얼마인가?"
        self.value_stream = nn.Linear(128, 64)
        self.value_out = nn.Linear(64, 1) # 결과값 1개

        # [Dueling 핵심 2] Advantage Stream: "여기서 각각의 행동(방향)을 취하면 얼마나 이득/손해인가?"
        self.advantage_stream = nn.Linear(128, 64)
        self.advantage_out = nn.Linear(64, action_size) # 결과값 25개

    def forward(self, state):
        # 공통 특성 추출
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))

        # Value 계산
        val = F.relu(self.value_stream(x))
        val = self.value_out(val)

        # Advantage 계산
        adv = F.relu(self.advantage_stream(x))
        adv = self.advantage_out(adv)

        # 두 값을 합쳐서 최종 Q-Value 산출 (평균을 빼주어 수렴 속도를 높이는 수학적 트릭)
        # Q(s, a) = V(s) + (A(s, a) - mean(A))
        q_values = val + (adv - adv.mean(dim=1, keepdim=True))
        
        return q_values