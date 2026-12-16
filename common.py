# =============================================================================
# common.py
# 모든 단계 노트북(01~06)에서 같이 쓰는 기능을 모아 둔 파일입니다.
# (노트북끼리는 서로 import 할 수 없어서, 공통 기능은 이 .py 파일에 두고 노트북에서 불러옵니다.)
#   - 파일 경로
#   - 이벤트 로그 읽기, variant(같은 순서를 가진 케이스 묶음) 세기
#   - 모델 저장 / 읽기
#   - 그래프 그리기
# 알고리즘(Heuristic Miner, Genetic Miner, Token-based Replay)은 여기 없고
# 각 단계 노트북(03, 04, 05)에 통째로 들어 있습니다.
# =============================================================================

import os
import sys
import json

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
import networkx as nx


# -----------------------------------------------------------------------------
# 1. 파일 경로
# -----------------------------------------------------------------------------
# 이 파일이 있는 폴더를 기준으로 경로를 만듭니다.
# 이렇게 하면 어느 폴더에서 실행해도 데이터 파일을 찾을 수 있습니다.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 원본 데이터 (UCI에서 받은 incident_event_log.csv 를 gzip 으로 압축한 파일)
RAW_DATA_FILE = os.path.join(BASE_DIR, "data", "incident_event_log.csv.gz")

# 결과물(이벤트 로그, 그림, 모델)을 저장할 폴더
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)  # 폴더가 없으면 만듭니다.

# 01 단계에서 만드는 파일 두 개
EVENT_LOG_FILE = os.path.join(OUTPUT_DIR, "event_log.csv")    # 이벤트 한 줄 = 한 행
CASE_TABLE_FILE = os.path.join(OUTPUT_DIR, "case_table.csv")  # 장애 한 건 = 한 행

# 모든 케이스의 맨 앞과 맨 뒤에 붙이는 가상의 활동 이름
# (시작과 끝을 하나로 모아야 Genetic Miner 와 Petri net 이 깔끔해집니다)
START = "START"
END = "END"

# (.py 로 실행할 때만 쓰는 옵션) "--no-show" 를 붙이면 그림 창 없이 파일로만 저장합니다.
# 노트북에서는 그림이 셀 아래에 바로 나오므로 신경 쓰지 않아도 됩니다.
SHOW_FIGURES = "--no-show" not in sys.argv


# -----------------------------------------------------------------------------
# 2. 화면 출력 도우미
# -----------------------------------------------------------------------------
def print_title(text):
    """구분선과 함께 제목을 출력합니다. (스크린샷에서 단계가 잘 보이도록)"""
    line = "=" * 80
    print()
    print(line)
    print(" " + text)
    print(line)


def setup_korean_font():
    """그래프에 한글이 깨지지 않도록 글꼴을 지정합니다.
    아래 후보 중 이 컴퓨터에 설치된 첫 번째 글꼴을 사용합니다.
    (윈도우: 맑은 고딕, 맥: 애플고딕, 리눅스: Noto Sans CJK / 나눔고딕)"""
    candidates = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]

    # 컴퓨터에 설치된 글꼴 이름 목록을 만듭니다.
    installed = set()
    for font in font_manager.fontManager.ttflist:
        installed.add(font.name)

    for name in candidates:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            break

    # 한글 글꼴에서 마이너스(-) 기호가 네모로 깨지는 문제를 막습니다.
    matplotlib.rcParams["axes.unicode_minus"] = False


def finish_figure(file_name):
    """그림을 outputs 폴더에 저장합니다. 화면에 띄우는 것은 각 단계 파일 끝에서 한꺼번에 합니다."""
    path = os.path.join(OUTPUT_DIR, file_name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("  그림 저장:", path)


# -----------------------------------------------------------------------------
# 3. 이벤트 로그 읽기
# -----------------------------------------------------------------------------
def load_traces():
    """01 단계에서 만든 event_log.csv 를 읽어서
    { 장애번호: [활동1, 활동2, ...] } 형태의 딕셔너리로 돌려줍니다.
    활동 순서는 event_index(케이스 안에서 몇 번째 이벤트인지) 순서입니다."""
    log = pd.read_csv(EVENT_LOG_FILE)

    # 케이스 번호 → 그 다음 이벤트 순번 순서로 정렬합니다.
    # timestamp 로 정렬하지 않는 이유: 같은 분(minute)에 찍힌 이벤트가 많아서
    # timestamp 만으로는 순서가 정해지지 않기 때문입니다.
    # 01 단계에서 이미 올바른 순서로 event_index 를 매겨 두었습니다.
    log = log.sort_values(["case_id", "event_index"])

    traces = {}
    for case_id, activity in zip(log["case_id"], log["activity"]):
        if case_id not in traces:
            traces[case_id] = []          # 처음 보는 케이스면 빈 목록을 만들고
        traces[case_id].append(activity)  # 활동을 순서대로 붙입니다.
    return traces


def load_case_table():
    """장애별 속성(우선순위, 처리기한 준수 여부 등)을 { 장애번호: {속성: 값} } 으로 돌려줍니다."""
    table = pd.read_csv(CASE_TABLE_FILE)
    cases = {}
    for row in table.to_dict("records"):
        cases[row["case_id"]] = row
    return cases


def count_variants(traces, add_start_end=True):
    """같은 활동 순서를 가진 케이스들을 하나로 묶어 개수를 셉니다.
    결과: { (활동1, 활동2, ...): 케이스 수 }  -- 많은 것부터 정렬

    왜 묶나요? 24,916건을 하나씩 처리하는 대신 순서가 같은 것끼리 한 번만
    계산하고 개수를 곱하면 결과는 같고 속도는 훨씬 빠릅니다."""
    counts = {}
    for activities in traces.values():
        if add_start_end:
            variant = tuple([START] + activities + [END])
        else:
            variant = tuple(activities)
        counts[variant] = counts.get(variant, 0) + 1

    # 개수가 많은 순서로 정렬해서 돌려줍니다.
    # key=lambda item: item[1] → (경로, 개수) 중 '개수'를 기준으로, reverse=True → 큰 것부터
    sorted_items = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return dict(sorted_items)


# -----------------------------------------------------------------------------
# 4. 모델(causal matrix) 저장 / 읽기
# -----------------------------------------------------------------------------
# Heuristic Miner 와 Genetic Miner 는 둘 다 결과를 "causal matrix(인과 행렬)"로 냅니다.
#   model[활동] = {"inputs": [집합, 집합, ...], "outputs": [집합, 집합, ...]}
#   - 바깥 목록의 집합들끼리는 AND (모두 필요 / 모두 실행)
#   - 한 집합 안의 활동들끼리는 XOR (그중 하나)
# 예) model["A"]["outputs"] = [{"B"}, {"C", "D"}]
#     → A 가 끝나면 B 를 하고, 그리고(AND) C 와 D 중 하나(XOR)를 한다.
# JSON 은 집합(set)을 저장할 수 없어서 리스트로 바꿔서 저장합니다.

def save_model(model, file_name):
    data = {}
    for activity in model:
        data[activity] = {
            "inputs": [sorted(group) for group in model[activity]["inputs"]],
            "outputs": [sorted(group) for group in model[activity]["outputs"]],
        }
    path = os.path.join(OUTPUT_DIR, file_name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("  모델 저장:", path)


def load_model(file_name):
    path = os.path.join(OUTPUT_DIR, file_name)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    model = {}
    for activity in data:
        model[activity] = {
            "inputs": [set(group) for group in data[activity]["inputs"]],
            "outputs": [set(group) for group in data[activity]["outputs"]],
        }
    return model


def model_arcs(model):
    """모델에 있는 모든 화살표 (a, b) 를 집합으로 돌려줍니다."""
    arcs = set()
    for a in model:
        for group in model[a]["outputs"]:
            for b in group:
                arcs.add((a, b))
    return arcs


def print_model(model, activity_order):
    """causal matrix 를 사람이 읽기 쉬운 글로 출력합니다.
    예)  Active   들어옴: New XOR Reassigned   나감: Resolved XOR Reassigned"""
    for activity in activity_order:
        print(f"  {activity:<20} 들어옴: {groups_to_text(model[activity]['inputs'])}")
        print(f"  {'':<20} 나감  : {groups_to_text(model[activity]['outputs'])}")


def groups_to_text(groups):
    if len(groups) == 0:
        return "-"
    parts = []
    for group in groups:
        names = sorted(group)
        if len(names) == 1:
            parts.append(names[0])
        else:
            parts.append("(" + " XOR ".join(names) + ")")
    return " AND ".join(parts)


# -----------------------------------------------------------------------------
# 5. 그래프 그리기 (networkx + matplotlib)
# -----------------------------------------------------------------------------
def average_positions(variants):
    """활동마다 '케이스 안에서 평균적으로 어느 위치에 나오는지'를 0~1 사이 값으로 계산합니다.
    (맨 앞 = 0, 맨 뒤 = 1. 케이스 길이가 달라도 비교할 수 있도록 길이로 나눕니다.)
    그림을 그릴 때 위(먼저 일어나는 활동)에서 아래(나중 활동)로 배치하는 기준이 됩니다."""
    position_sum = {}
    count = {}
    for variant, n_cases in variants.items():
        last_index = len(variant) - 1
        for index, activity in enumerate(variant):
            relative = index / last_index          # 0(맨 앞) ~ 1(맨 뒤)
            position_sum[activity] = position_sum.get(activity, 0) + relative * n_cases
            count[activity] = count.get(activity, 0) + n_cases
    result = {}
    for activity in position_sum:
        result[activity] = position_sum[activity] / count[activity]
    return result


def compute_layers(nodes, edges, rank):
    """그래프를 위에서 아래로 그리기 위해 각 노드의 '층(layer)'을 정합니다.
    rank : 노드별 평균 위치 (작을수록 먼저 일어남). rank 가 없는 노드(Petri net 의 place 등)는
           연결된 노드들의 평균값을 물려받습니다.
    1) rank 가 더 작은(=앞쪽) 노드로 가는 화살표는 '되돌아가는 화살표(반복)'로 봅니다.
    2) 나머지 화살표를 따라 '가장 긴 경로'로 층을 정합니다.
    돌려주는 값: (노드별 층 딕셔너리, 되돌아가는 화살표 집합)"""
    rank = dict(rank)

    # rank 가 없는 노드는 이웃 노드 rank 의 평균을 씁니다. (모두 채워질 때까지 반복)
    for _ in range(len(nodes)):
        for n in nodes:
            if n in rank:
                continue
            neighbor_ranks = []
            for a, b in edges:
                if a == n and b in rank:
                    neighbor_ranks.append(rank[b])
                if b == n and a in rank:
                    neighbor_ranks.append(rank[a])
            if len(neighbor_ranks) > 0:
                rank[n] = sum(neighbor_ranks) / len(neighbor_ranks)
    for n in nodes:
        if n not in rank:
            rank[n] = 0

    # 1) 되돌아가는 화살표
    back_edges = set()
    for a, b in edges:
        if a != b and rank[b] <= rank[a]:
            back_edges.add((a, b))

    # 2) 가장 긴 경로로 층 정하기 (값이 더 이상 바뀌지 않을 때까지 반복)
    layer = {}
    for n in nodes:
        layer[n] = 0
    changed = True
    while changed:
        changed = False
        for a, b in edges:
            if a == b or (a, b) in back_edges:
                continue
            if layer[b] < layer[a] + 1:
                layer[b] = layer[a] + 1
                changed = True
    return layer, back_edges


def layout_positions(nodes, edges, rank):
    """노드마다 그림 위의 좌표 (x, y) 를 정합니다.
    층(layer)을 계산한 뒤 networkx 의 층 배치 기능(multipartite_layout)으로 자리를 잡습니다.
    돌려주는 값: ({노드: (x, y)}, 되돌아가는 화살표 집합)"""
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    layer, back_edges = compute_layers(nodes, edges, rank)
    for n in nodes:
        graph.nodes[n]["layer"] = layer[n]
    position = nx.multipartite_layout(graph, subset_key="layer", align="horizontal")
    # multipartite_layout 은 층 0 을 아래에 놓으므로, 위아래를 뒤집어 START 를 맨 위로 보냅니다.
    for n in position:
        x, y = position[n]
        position[n] = (float(x), float(-y))
    return position, back_edges


def draw_graph(nodes, edges, title, file_name, rank, edge_labels=None, edge_widths=None,
               node_labels=None, place_nodes=(), silent_nodes=(),
               highlight_nodes=None, fig_size=(13, 11)):
    """노드와 화살표 목록을 받아 위에서 아래로 흐르는 그림을 그립니다.
    - rank        : {노드: 평균 위치}  위아래 배치 기준 (average_positions 의 결과)
    - edge_labels : {(a, b): "글자"}  화살표 위에 쓸 글자
    - edge_widths : {(a, b): 굵기}     화살표 굵기 (빈도가 높을수록 굵게)
    - place_nodes : Petri net 의 place(동그라미)로 그릴 노드
    - silent_nodes: Petri net 의 silent transition(검은 막대)으로 그릴 노드
    - highlight_nodes: {노드: "설명"}  빨갛게 강조할 노드"""
    setup_korean_font()
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    position, back_edges = layout_positions(nodes, edges, rank)

    fig, ax = plt.subplots(figsize=fig_size)
    # 그림 범위를 먼저 정해 둡니다. (자기 자신으로 돌아오는 화살표의 크기가 이 범위를 기준으로 정해짐)
    xs = [position[n][0] for n in nodes]
    ys = [position[n][1] for n in nodes]
    ax.set_xlim(min(xs) - 0.15, max(xs) + 0.15)
    ax.set_ylim(min(ys) - 0.08, max(ys) + 0.08)

    # (1) 화살표: 앞으로 가는 화살표는 회색, 되돌아가는 화살표(반복)는 빨간색
    #     여러 층을 건너뛰는 화살표는 중간 노드와 겹치지 않도록 더 크게 휘게 그립니다.
    all_y = sorted(set(round(position[n][1], 6) for n in nodes))
    layer_height = (all_y[-1] - all_y[0]) / max(len(all_y) - 1, 1)
    for index, (a, b) in enumerate(edges):
        if a == b:
            # 자기 자신으로 돌아오는 화살표(1칸 반복)는 노드 오른쪽에 작은 고리로 직접 그립니다.
            x, y = position[a]
            loop = FancyArrowPatch((x + 0.065, y + 0.025), (x + 0.065, y - 0.025),
                                   connectionstyle="arc3,rad=-1.8", arrowstyle="-|>",
                                   mutation_scale=12, color="#c0392b", lw=1.5)
            ax.add_patch(loop)
            if edge_labels and (a, b) in edge_labels:
                ax.text(x + 0.1, y, edge_labels[(a, b)], fontsize=7, color="#c0392b", va="center")
            continue
        if (a, b) in back_edges:
            color = "#c0392b"
            curve = 0.35
        else:
            color = "#555555"
            skipped_layers = abs(position[a][1] - position[b][1]) / layer_height
            if skipped_layers <= 1.2:
                curve = 0.08                      # 바로 아래 층: 거의 곧게
            else:
                curve = min(0.12 * skipped_layers, 0.6)
                if index % 2 == 1:
                    curve = -curve                # 번갈아 반대쪽으로 휘어 겹침을 줄임
        width = edge_widths.get((a, b), 1.0) if edge_widths else 1.2
        nx.draw_networkx_edges(graph, position, edgelist=[(a, b)], ax=ax, edge_color=color,
                               width=width, arrowsize=14, node_size=2600,
                               connectionstyle=f"arc3,rad={curve}")
        if edge_labels and (a, b) in edge_labels:
            nx.draw_networkx_edge_labels(graph, position, edge_labels={(a, b): edge_labels[(a, b)]}, ax=ax,
                                         font_size=7, font_color=color,
                                         connectionstyle=f"arc3,rad={curve}",
                                         bbox=dict(fc="white", ec="none", alpha=0.8))

    # (2) 노드: 활동은 네모 상자, place 는 동그라미, silent transition 은 검은 막대
    for n in nodes:
        x, y = position[n]
        if n in place_nodes:
            color = "#fadbd8" if (highlight_nodes and n in highlight_nodes) else "white"
            ax.scatter([x], [y], s=500, c=color, edgecolors="#2c3e50", zorder=3)
            ax.text(x, y, n, ha="center", va="center", fontsize=6, zorder=4)
        elif n in silent_nodes:
            ax.scatter([x], [y], s=300, c="black", marker="s", zorder=3)
        else:
            if n in (START, END):
                box_color = "#d5f5e3"
            else:
                box_color = "#d6eaf8"
            label = node_labels[n] if node_labels and n in node_labels else n
            ax.text(x, y, label, ha="center", va="center", fontsize=9, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.4", fc=box_color, ec="#2c3e50"))
        if highlight_nodes and n in highlight_nodes:
            ax.text(x + 0.03, y + 0.025, highlight_nodes[n], fontsize=7, color="#c0392b", zorder=5)

    ax.set_title(title, fontsize=13)
    ax.axis("off")
    finish_figure(file_name)
    return fig
