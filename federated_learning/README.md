# Federated Learning (FedAvg Minimal)

- 목적: 중앙집중형 데이터 수집 없이, 각 클라이언트가 로컬 학습 후 서버가 가중치를 평균(FedAvg)하여 글로벌 모델을 갱신하는 과정을 시뮬레이션합니다.
- 특징: PyTorch 단일 파일, 합성 비정상(non-iid-ish) 데이터, CPU 동작.

## 실행
```bash
python federated_learning/src/run_fedavg.py --rounds 5 --clients 3 --local-epochs 2