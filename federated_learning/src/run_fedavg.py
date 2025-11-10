"""
Minimal Federated Learning (FedAvg) simulation with PyTorch.

3개의 클라이언트가 각자 로컬 데이터로 모델을 학습하고,
서버가 클라이언트 모델 파라미터를 평균(FedAvg)하여
글로벌 모델을 갱신하는 구조를 단일 파일로 구현한 개념 예제입니다.
"""

from __future__ import annotations
import argparse
import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim


# -------------------------------------------------------------------------
# 실험 재현성 확보용 시드 설정
# -------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """랜덤 시드를 고정해 실험 재현성을 확보합니다.

    Args:
        seed (int): 설정할 시드 값.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------------------------------------------------------
# 간단한 MLP 모델
# -------------------------------------------------------------------------
class SimpleMLP(nn.Module):
    """간단한 MLP 기반 이진 분류 모델.

    입력 벡터 → 은닉층 → 출력 로짓을 생성하는 구조로,
    Federated Learning 개념 실험에 적합한 작은 네트워크입니다.

    Args:
        in_dim (int): 입력 차원.
        hidden (int): 은닉층 뉴런 수.
    """

    def __init__(self, in_dim: int = 20, hidden: int = 32):
        super().__init__()
        # 간단한 2-layer MLP
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """전방향 계산을 수행합니다.

        Args:
            x (Tensor): 입력 텐서.

        Returns:
            Tensor: 출력 로짓(logit).
        """
        return self.net(x).squeeze(-1)


# -------------------------------------------------------------------------
# 합성 Non-IID 데이터 생성
# -------------------------------------------------------------------------
def generate_synthetic(n: int, in_dim: int, bias: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """클라이언트마다 다른 분포를 갖는 Non-IID synthetic 데이터 생성.

    Args:
        n (int): 샘플 수.
        in_dim (int): 입력 차원.
        bias (float): 데이터 분포 이동값.

    Returns:
        Tuple[Tensor, Tensor]: (x, y)
    """
    # 입력 특징을 bias 만큼 이동시켜 Non-IID 형성
    x = torch.randn(n, in_dim) + bias
    # 선형 조합 기반 이진 레이블 생성
    y = (x.sum(dim=1) + 0.5 * torch.randn(n) > 0).float()
    return x, y


# -------------------------------------------------------------------------
# 로컬 학습(클라이언트 측)
# -------------------------------------------------------------------------
def local_train(
    model: nn.Module,
    data: Tuple[torch.Tensor, torch.Tensor],
    epochs: int,
    lr: float,
    device: torch.device,
) -> float:
    """클라이언트가 로컬 데이터로 모델을 학습합니다.

    Args:
        model (nn.Module): 학습할 모델.
        data (Tuple[Tensor, Tensor]): (x, y) 데이터.
        epochs (int): 로컬 에폭 수.
        lr (float): 학습률.
        device (torch.device): 실행 장치.

    Returns:
        float: 최종 로컬 손실값.
    """
    model.train()
    model.to(device)

    x, y = data[0].to(device), data[1].to(device)

    opt = optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    # 로컬 학습 반복
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

    # 최종 로컬 손실 반환
    with torch.no_grad():
        logits = model(x)
        loss = loss_fn(logits, y).item()

    return loss


# -------------------------------------------------------------------------
# 모델 평가(서버 측 테스트 데이터)
# -------------------------------------------------------------------------
def evaluate(model: nn.Module, data: Tuple[torch.Tensor, torch.Tensor], device: torch.device) -> Dict[str, float]:
    """글로벌 모델의 성능을 평가합니다.

    Args:
        model (nn.Module): 평가할 모델.
        data (Tuple[Tensor, Tensor]): 평가 데이터 (x, y).
        device (torch.device): 실행 장치.

    Returns:
        Dict[str, float]: loss 및 accuracy 정보.
    """
    model.eval()
    model.to(device)

    x, y = data[0].to(device), data[1].to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        loss = nn.BCEWithLogitsLoss()(logits, y).item()
        acc = (preds == y).float().mean().item()

    return {"loss": loss, "acc": acc}


# -------------------------------------------------------------------------
# 모델 파라미터 복사/적용
# -------------------------------------------------------------------------
def get_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """모델 state_dict를 CPU로 복사해 반환합니다."""
    return {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}


def set_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    """모델에 state_dict를 로드합니다."""
    model.load_state_dict(state, strict=True)


# -------------------------------------------------------------------------
# FedAvg: 클라이언트 state 평균
# -------------------------------------------------------------------------
def average_states(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """여러 클라이언트의 모델 state를 평균(FedAvg)합니다.

    Args:
        states (List[Dict]): 클라이언트 state_dict 목록.

    Returns:
        Dict[str, Tensor]: 평균된 글로벌 가중치.
    """
    avg = copy.deepcopy(states[0])
    # 모든 key에 대해 값 평균
    for k in avg.keys():
        for s in states[1:]:
            avg[k] += s[k]
        avg[k] /= len(states)
    return avg


# -------------------------------------------------------------------------
# Federated Client
# -------------------------------------------------------------------------
@dataclass
class Client:
    """Federated Learning의 클라이언트.

    각 클라이언트는 로컬 데이터로 학습후,
    학습된 모델 파라미터(state_dict)만 서버에 전달합니다.

    Args:
        id (int): 클라이언트 ID.
        data (Tuple[Tensor, Tensor]): 로컬 데이터셋.
    """

    id: int
    data: Tuple[torch.Tensor, torch.Tensor]

    def train(self, global_state: Dict[str, torch.Tensor], epochs: int, lr: float, device: torch.device) -> Dict[str, torch.Tensor]:
        """글로벌 가중치를 초기값으로 로컬 학습을 수행합니다."""
        model = SimpleMLP()
        set_state(model, global_state)

        # 로컬 학습 진행
        _loss = local_train(model, self.data, epochs=epochs, lr=lr, device=device)

        # 학습된 로컬 가중치 반환
        return get_state(model)


# -------------------------------------------------------------------------
# Main Orchestration (FL 전체 흐름)
# -------------------------------------------------------------------------
def main():
    """FedAvg 기반 Federated Learning 실험을 실행합니다.

    - Non-IID synthetic 데이터 생성
    - 클라이언트 로컬 학습
    - 서버의 FedAvg 기반 파라미터 집계
    - 글로벌 모델 성능 평가
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--in-dim", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    # cuda 사용 가능하면 cuda로
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # 1) 클라이언트 데이터 생성(Non-IID)
    # -----------------------------
    clients: List[Client] = []
    for cid in range(args.clients):
        # 각 클라이언트마다 다른 bias 적용 → 각자 다른 분포
        bias = (cid - (args.clients - 1) / 2) * 0.75
        x, y = generate_synthetic(n=256, in_dim=args.in_dim, bias=bias)
        clients.append(Client(id=cid, data=(x, y)))

    # -----------------------------
    # 2) 글로벌 모델 초기화
    # -----------------------------
    global_model = SimpleMLP(in_dim=args.in_dim, hidden=args.hidden)
    global_state = get_state(global_model)

    # 검증 데이터 (global distribution)
    val_x, val_y = generate_synthetic(n=512, in_dim=args.in_dim, bias=0.0)
    val_data = (val_x, val_y)

    print("[Init] val ->", evaluate(global_model, val_data, device))

    # -----------------------------
    # 3) Federated Learning 라운드 반복
    # -----------------------------
    for r in range(1, args.rounds + 1):
        client_states = []

        # (A) 모든 클라이언트 로컬 학습
        for c in clients:
            s = c.train(global_state, epochs=args.local_epochs, lr=args.lr, device=device)
            client_states.append(s)

        # (B) 서버에서 FedAvg 수행
        global_state = average_states(client_states)
        set_state(global_model, global_state)

        # (C) 글로벌 모델 평가
        metrics = evaluate(global_model, val_data, device)
        print(f"[Round {r:02d}] val -> {metrics}")

    print("Done!")


if __name__ == "__main__":
    main()

