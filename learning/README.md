# learning

VLA 학습·데이터 변환 코드. 학습 프레임워크(PyTorch/LeRobot) 때문에 이 폴더만 Python을 사용합니다.
학습한 모델은 ONNX로 내보내고, 로봇에서는 `factrio_policy`(C++, ONNX Runtime)가 추론합니다.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

데이터셋·체크포인트는 git에 넣지 않고 링크만 남깁니다.
