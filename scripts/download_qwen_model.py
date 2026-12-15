"""
Qwen 경량 모델 다운로드

Qwen2.5-Coder-0.5B-Instruct 모델 다운로드 (코딩용 경량 버전)
"""
import sys
from pathlib import Path

# 프로젝트 루트 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from huggingface_hub import snapshot_download


def download_qwen_coder():
    """Qwen2.5-Coder 경량 모델 다운로드"""
    
    model_id = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    
    print("="*60)
    print("Qwen2.5-Coder-0.5B-Instruct 다운로드")
    print("="*60)
    print(f"\n모델: {model_id}")
    print("크기: ~0.5B 파라미터 (약 1GB)")
    print("용도: 코딩 작업 최적화")
    print("\n다운로드 시작...\n")
    
    try:
        # 모델 다운로드
        cache_dir = snapshot_download(
            repo_id=model_id,
            cache_dir=None,  # 기본 HF 캐시 사용
            resume_download=True,
            local_files_only=False
        )
        
        print(f"\n✅ 다운로드 완료!")
        print(f"위치: {cache_dir}")
        
        # 다운로드된 파일 확인
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        print("\n모델 로드 테스트...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="cpu"
        )
        
        print(f"✅ 모델 로드 성공!")
        print(f"\n모델 정보:")
        print(f"  - Vocab size: {model.config.vocab_size:,}")
        print(f"  - Hidden size: {model.config.hidden_size}")
        print(f"  - Num layers: {model.config.num_hidden_layers}")
        print(f"  - Num attention heads: {model.config.num_attention_heads}")
        
        # 간단한 테스트
        print(f"\n간단한 생성 테스트...")
        prompt = "def fibonacci(n):"
        inputs = tokenizer(prompt, return_tensors="pt")
        
        import torch
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False
            )
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nPrompt: {prompt}")
        print(f"Generated:\n{generated}")
        
        return cache_dir
        
    except Exception as e:
        print(f"\n❌ 다운로드 실패: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    download_qwen_coder()
