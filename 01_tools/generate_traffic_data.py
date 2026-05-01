import json
import csv
import random

def generate_all():
    nodes, links = [], []
    intersections = [f"{i:02d}" for i in range(1, 17)]
    
    for r in range(4):
        for c in range(4):
            idx = r * 4 + c
            base_id = intersections[idx]
            base_x, base_y = c * 200, r * 200 
            
            # 사각형(Box) 노드 배치: a(좌상), b(우상), c(좌하), d(우하)
            node_map = {
                'a': [base_x - 10, base_y - 10], 
                'b': [base_x + 10, base_y - 10], 
                'c': [base_x - 10, base_y + 10], 
                'd': [base_x + 10, base_y + 10]  
            }
            for suffix, pos in node_map.items():
                nodes.append({"id": f"{base_id}{suffix}", "pos": pos})
            
            # [핵심] 우측통행 기준의 합법적인 교차로 내부 궤적 (직진, 좌회전)
            # - 서쪽 진입(c): 직진(d), 좌회전(b)
            # - 남쪽 진입(d): 직진(b), 좌회전(a) -> 질문자님의 09d -> 09a 매칭!
            # - 동쪽 진입(b): 직진(a), 좌회전(c)
            # - 북쪽 진입(a): 직진(c), 좌회전(d)
            valid_internal_moves = [
                ('c', 'd'), ('c', 'b'), 
                ('d', 'b'), ('d', 'a'), 
                ('b', 'a'), ('b', 'c'), 
                ('a', 'c'), ('a', 'd')  
            ]
            for src, dst in valid_internal_moves:
                links.append({"id": f"{base_id}{src}_{base_id}{dst}", "src": f"{base_id}{src}", "dst": f"{base_id}{dst}", "len": 10})

    # [핵심] 우측통행 기준 교차로 외부 연결 (차선 분리)
    for r in range(4):
        for c in range(4):
            curr_id = intersections[r * 4 + c]
            # 동행 (상행/우측차선): d에서 나와서 다음 교차로 c로 진입
            if c < 3: links.append({"id": f"{curr_id}d_{intersections[r * 4 + c + 1]}c", "src": f"{curr_id}d", "dst": f"{intersections[r * 4 + c + 1]}c", "len": 100})
            # 서행 (하행/우측차선): a에서 나와서 이전 교차로 b로 진입
            if c > 0: links.append({"id": f"{curr_id}a_{intersections[r * 4 + c - 1]}b", "src": f"{curr_id}a", "dst": f"{intersections[r * 4 + c - 1]}b", "len": 100})
            # 남행 (하행/우측차선): c에서 나와서 아래 교차로 a로 진입
            if r < 3: links.append({"id": f"{curr_id}c_{intersections[(r + 1) * 4 + c]}a", "src": f"{curr_id}c", "dst": f"{intersections[(r + 1) * 4 + c]}a", "len": 100})
            # 북행 (상행/우측차선): b에서 나와서 위 교차로 d로 진입
            if r > 0: links.append({"id": f"{curr_id}b_{intersections[(r - 1) * 4 + c]}d", "src": f"{curr_id}b", "dst": f"{intersections[(r - 1) * 4 + c]}d", "len": 100})

    # ---------------------------------------------------------
    # 🌟 [신규 추가] 낭떠러지(Dead End) 필터링 로직
    # ---------------------------------------------------------
    has_external_exit = {n['id']: False for n in nodes}
    
    # 1. 어떤 노드에서 나가는 '외부 링크(다른 교차로로 가는 길)'가 있는지 검사
    for l in links:
        if l['src'][:2] != l['dst'][:2]: 
            has_external_exit[l['src']] = True

    # 2. 목표 지점(Goal Nodes)은 외부로 나갈 필요 없이 도착하면 끝이므로 예외 처리
    # (주의: 사용하시는 목표 지점 리스트와 동일하게 맞춰주세요!)
    goal_nodes = ["16a", "16b", "16c", "16d"] 
    for g in goal_nodes:
        if g in has_external_exit:
            has_external_exit[g] = True

    # 3. 내부 링크 필터링: 목적지가 낭떠러지(출구 없음)라면 그 길은 생성하지 않음
    final_links = []
    for l in links:
        # 만약 교차로 내부 링크인데...
        if l['src'][:2] == l['dst'][:2]: 
            # 그 도착지가 외부 출구가 없는 낭떠러지라면 지워버립니다!
            if not has_external_exit[l['dst']]:
                continue 
        final_links.append(l)

    # ---------------------------------------------------------

    topology = {"metadata": {"start_node": "01a", "goal_nodes": ["16a", "16b", "16c", "16d"], "max_steps": 200}, "nodes": nodes, "links": final_links}
    with open('data/topology.json', 'w') as f: json.dump(topology, f, indent=2)

if __name__ == "__main__":
    generate_all()
    print("우측통행이 완벽히 적용된 topology 생성 완료!")