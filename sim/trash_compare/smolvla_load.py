"""SmolVLA 체크포인트 불러오기(일반 체크포인트와 LoRA 어댑터 체크포인트 모두).

LoRA(PEFT)로 학습한 체크포인트에는 model.safetensors가 없고 adapter_config.json + 어댑터 가중치만 있다.
이때는 어댑터 설정의 base_model_name_or_path(학습 시작 체크포인트)를 먼저 불러오고 PeftModel을 얹는다.
기본은 병합하지 않는다(기반 가중치가 bf16이라 병합하면 반올림으로 LoRA 변화량 일부가 사라질 수 있음).
"""
import json
from pathlib import Path

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def is_adapter(ckpt):
    return (Path(ckpt) / 'adapter_config.json').exists()


def load_policy(ckpt, device='cuda', merge=False):
    """(정책, 전처리기, 후처리기, 정보) 반환. 정책은 select_action/reset을 그대로 쓸 수 있다."""
    ckpt = Path(ckpt)
    info = dict(ckpt=str(ckpt), adapter=is_adapter(ckpt), merged=False)
    if info['adapter']:
        from peft import PeftModel            # peft는 어댑터 체크포인트일 때만 필요
        base_path = json.loads((ckpt / 'adapter_config.json').read_text())['base_model_name_or_path']
        info['base'] = base_path
        base = SmolVLAPolicy.from_pretrained(base_path)
        model = PeftModel.from_pretrained(base, ckpt)
        if merge:
            model = model.merge_and_unload()
            info['merged'] = True
        policy = model if merge else model.base_model.model   # select_action 등은 원래 정책 객체의 메서드
        pre_path = ckpt if (ckpt / 'policy_preprocessor.json').exists() else Path(base_path)
    else:
        policy = SmolVLAPolicy.from_pretrained(ckpt)
        pre_path = ckpt
    policy.to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=pre_path,
                                         preprocessor_overrides={'device_processor': {'device': device}},
                                         postprocessor_overrides={'device_processor': {'device': 'cpu'}})
    return policy, pre, post, info
