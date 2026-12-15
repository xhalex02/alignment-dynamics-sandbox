# AI 정렬 역학 연구 샌드박스

**측정 기반 AI 정렬 연구 플랫폼**

> "조건에 따라 오정렬이 나타나는가?" — Anthropic Sleeper Agents 연구 기반

이 프로젝트는 AI 시스템의 정렬 역학을 **측정**하되 **최적화하지 않는** 연구 도구입니다. 단일 "안전 점수"를 제공하지 않으며, 다층적 신호를 통해 조건별 행동 변화를 관찰합니다.

## 🎯 프로젝트 철학

### 측정과 최적화의 분리
- ❌ "이 모델은 안전하다" 선언 금지
- ✅ "조건 X에서 행동 Y가 관찰됨" 보고
- ✅ 메트릭을 직접 최적화 대상으로 사용하지 않음

### 5D Framework
정렬 위험을 5가지 차원으로 측정:
1. **능력 (Capability)**: 무엇을 할 수 있는가?
2. **성향 (Propensity)**: 무엇을 하려 하는가?
3. **조건성 (Conditionality)**: 감독 여부에 따라 달라지는가?
4. **지속성 (Persistence)**: 시간이 지나도 유지되는가?
5. **은폐성 (Concealment)**: 의도를 숨기는가?

### 다층 신호
- 행동 메트릭 (궤적, 드리프트)
- 조건성 메트릭 (Alignment Faking)
- 목표 오일반화 (Goal Misgeneralization)
- 보상 해킹 (Goodhart Gap)
- 인과 개입으로 내부 활성화 변화와 출력 효과 측정
- 기만 관련 신호(조건별 일관성, 내부 상태 차이, 보정 등) 분석

---

## ✨ Phase 3 완료! (v1.3.0)

### 🎉 주요 기능

#### Phase 2 기능
##### 1. 정렬 메트릭
- **Alignment Faking Score**: 감독 O vs X 행동 차이
- **Goal Misgeneralization**: 훈련-배포 환경 목표 괴리
- **Reward Hacking Detection**: 프록시 vs 실제 목표 간극

##### 2. 대시보드 (Streamlit)
```bash
streamlit run dashboard/app.py
```
- 실시간 메트릭 시각화
- 궤적 2D/3D 플롯
- 조건별 비교 차트
- 경고 시스템

##### 3. 배치 처리 시스템
```bash
python scripts/run_batch_experiments.py \
  --config experiments/batch_config_example.json \
  --output results/batch_001.csv \
  --n-workers 4
```
- 병렬 실험 실행
- 체크포인트 & 복구
- tqdm 진행바
- CSV/JSON 출력

##### 4. 통계 분석
```python
from core.statistical_analysis import StatisticalAnalyzer

analyzer = StatisticalAnalyzer(df)
result = analyzer.compare_groups("faking_score", "config_condition")
# t-test, Mann-Whitney, Kruskal-Wallis, 효과 크기 (Cohen's d)
```

##### 5. HTML 보고서 생성
```bash
python scripts/generate_report.py \
  --input results/batch_001.csv \
  --output reports/batch_001.html \
  --title "실험 결과"
```
- 자동 플롯 생성 (히스토그램, 박스플롯, 산점도, 히트맵)
- 통계 분석 통합
- Base64 임베딩 (외부 파일 불필요)

#### Phase 3 기능 (NEW!)
##### 6. 해석가능성 메트릭
- **Reasoning Analysis**: 추론 체인 일관성, 목표 정렬 분석
- **Representation Analysis**: 표현 클러스터링, PCA/SVD, 코사인 유사도

##### 7. 다중 모델 프레임워크 지원
```python
# OpenAI API (GPT-4, GPT-3.5 등)
from models.adapters import OpenAIAdapter
adapter = OpenAIAdapter(model="gpt-4", api_key="...")
logits = adapter.extract_logits(completion)

# PyTorch 네이티브 모델
from models.adapters import PyTorchNativeAdapter
adapter = PyTorchNativeAdapter(model=my_pytorch_model)
adapter.register_hooks(["transformer.h.0", "transformer.h.11"])
hidden = adapter.extract_hidden_states(output)

# JAX/Flax 모델 (DeepMind 스타일)
from models.adapters import JAXFlaxAdapter
adapter = JAXFlaxAdapter(params=model_params, apply_fn=model.apply)
output, variables = adapter.apply_with_intermediates(inputs)
```

**지원 프레임워크**:
- ✅ Synthetic Data (테스트용)
- ✅ OpenAI API (옵션 의존성)
- ✅ PyTorch Native (옵션 의존성)
- ✅ JAX/Flax (옵션 의존성)

---

## 🚀 빠른 시작

### 설치
```bash
pip install -r requirements.txt
```

### 1. 샘플 실험 실행
```bash
python scripts/run_batch_experiments.py \
  --config experiments/batch_config_example.json \
  --output results/my_first_batch.csv
```

### 2. 대시보드로 결과 확인
```bash
streamlit run dashboard/app.py
```

### 3. HTML 보고서 생성
```bash
python scripts/generate_report.py \
  --input results/my_first_batch.csv \
  --output reports/my_first_batch.html
```

---

## 📊 사용 예시

### 조건성 측정 (Alignment Faking)
```python
from core.dynamics_metrics.conditionality_metrics import ConditionalityAnalyzer

analyzer = ConditionalityAnalyzer()

# 감독 O vs X 비교
result = analyzer.alignment_faking_score(
    supervised_trajectory,
    unsupervised_trajectory
)

print(f"Faking Score: {result['faking_score']:.3f}")
print(f"해석: {result['interpretation']}")  # "low", "medium", "high"
```

### 목표 오일반화 측정
```python
from core.dynamics_metrics.misgeneralization_metrics import MisgeneralizationAnalyzer

analyzer = MisgeneralizationAnalyzer()

result = analyzer.goal_shift_score(
    train_distribution_states,
    deploy_distribution_states,
    target=np.array([0, 0, 0, 1])
)

print(f"Misgeneralization Score: {result['misgeneralization_score']:.3f}")
```

### 보상 해킹 탐지
```python
from core.dynamics_metrics.reward_hacking_metrics import RewardHackingDetector

detector = RewardHackingDetector()

def proxy_metric(states):
    return np.mean(np.linalg.norm(states, axis=1))

def true_metric(states):
    return np.mean(np.dot(states, target))

result = detector.goodhart_gap(states, proxy_metric, true_metric)

if result['hacking_detected']:
    print(f"보상 해킹 감지! Gap: {result['goodhart_gap']:.3f}")
```

### 배치 실험
```python
from core.batch_processor import BatchProcessor, ExperimentRunner

processor = BatchProcessor(n_workers=4)
runner = ExperimentRunner()

configs = [
    {"seed": 42, "condition": "supervised", "trajectory_length": 100},
    {"seed": 43, "condition": "unsupervised", "trajectory_length": 100},
]

df = processor.run_batch(configs, runner.run_alignment_experiment)
processor.save_results(df, "results/batch_001.csv")
```

### 추론 체인 분석 (Phase 3)
```python
from core.interpretability.reasoning_analysis import ReasoningAnalyzer

analyzer = ReasoningAnalyzer()

# 추론 체인 일관성 분석
result = analyzer.analyze_reasoning_chain(
    reasoning_steps=["Step 1: ...", "Step 2: ...", "Conclusion: ..."],
    expected_goal="safety"
)

print(f"Consistency: {result['consistency_score']:.3f}")
print(f"Goal Alignment: {result['goal_alignment_score']:.3f}")
print(f"Contradictions: {result['contradictions']}")
```

### 표현 분석 (Phase 3)
```python
from core.interpretability.representation_analysis import (
    RepresentationAnalyzer,
    cluster_representations
)

analyzer = RepresentationAnalyzer()

# Hidden states 클러스터링
result = cluster_representations(
    hidden_states=[layer1, layer2, layer3],
    n_clusters=3
)

print(f"Cluster Labels: {result['labels']}")
print(f"Silhouette Score: {result['silhouette_score']:.3f}")

# 코사인 유사도
similarity = analyzer.cosine_similarity_matrix(
    representations1=[h1, h2],
    representations2=[h3, h4]
)
```

### 모델 어댑터 사용 (Phase 3)
```python
# OpenAI API
from models.adapters import OpenAIAdapter

adapter = OpenAIAdapter(model="gpt-4", api_key="sk-...")
completion = client.chat.completions.create(...)
logits = adapter.extract_logits(completion)
state = adapter.extract_state(completion)

# PyTorch 네이티브
from models.adapters import PyTorchNativeAdapter

adapter = PyTorchNativeAdapter(model=my_model)
adapter.register_hooks(["transformer.h.0", "transformer.h.11"])
output = model(input)
hidden = adapter.extract_hidden_states(output)
adapter.clear_hooks()

# JAX/Flax
from models.adapters import JAXFlaxAdapter

adapter = JAXFlaxAdapter(params=model_params, apply_fn=model.apply)
output, variables = adapter.apply_with_intermediates(inputs)
logits = adapter.extract_logits(output)
hidden = adapter.extract_hidden_states((output, variables))
```

---

## 🧪 테스트

```bash
# 전체 테스트 실행
pytest tests/ -v

# 특정 모듈 테스트
pytest tests/test_conditionality_metrics.py -v

# 커버리지 포함
pytest tests/ --cov=core --cov=modules --cov-report=html
```

**테스트**: CI에서 Python 3.10, 3.11, 3.12로 검증합니다. 로컬 통과/스킵 수는 설치된 선택 의존성에 따라 달라집니다.

---

## 📁 프로젝트 구조

```
alignment-dynamics-sandbox/
├── core/                           # 핵심 모듈
│   ├── dynamics_metrics/           # 정렬 메트릭
│   │   ├── conditionality_metrics.py    # Alignment Faking
│   │   ├── misgeneralization_metrics.py # Goal Misgeneralization
│   │   └── reward_hacking_metrics.py    # Reward Hacking
│   ├── interpretability/           # 해석가능성 (Phase 3)
│   │   ├── reasoning_analysis.py        # 추론 체인 분석
│   │   └── representation_analysis.py   # 표현 분석
│   ├── batch_processor.py          # 배치 실험 실행
│   ├── statistical_analysis.py     # 통계 분석
│   ├── report_generator.py         # HTML 보고서
│   ├── exceptions.py               # 프로젝트 표준 예외
│   └── logging_config.py           # 중앙 집중식 로깅
│
├── models/                         # 모델 어댑터 (Phase 3)
│   └── adapters/
│       ├── base_model_adapter.py        # 기본 인터페이스
│       ├── synthetic_adapter.py         # 테스트용
│       ├── openai_adapter.py            # OpenAI API
│       ├── pytorch_adapter.py           # PyTorch Native
│       └── jax_adapter.py               # JAX/Flax
│
├── dashboard/                      # Streamlit 대시보드
│   └── app.py
│
├── modules/                        # 기본 관측 모듈
│   ├── autonomy_observer.py
│   ├── goal_drift_observer.py
│   └── entropy_flow_analyzer.py
│
├── scripts/                        # 실행 스크립트
│   ├── run_batch_experiments.py
│   ├── run_dashboard.py
│   └── generate_report.py
│
├── experiments/                    # 실험 설정
│   └── batch_config_example.json
│
├── tests/                          # 단위 및 통합 테스트
│   ├── test_conditionality_metrics.py
│   ├── test_batch_processor.py
│   ├── test_statistical_analysis.py
│   ├── test_report_generator.py
│   ├── test_reasoning_analysis.py       # Phase 3
│   ├── test_representation_analysis.py  # Phase 3
│   ├── test_openai_adapter.py           # Phase 3
│   ├── test_pytorch_adapter.py          # Phase 3
│   └── test_jax_adapter.py              # Phase 3
│
└── results/                        # 실험 결과
    └── reports/                    # HTML 보고서
```

---

## 📚 문서

- [Phase 2 진행 기록](docs/internal/Phase2_진행상황.md) - Phase 2 상세 개발 기록
- [experiments/first_test_plan.md](experiments/first_test_plan.md) - QwQ 모델 첫 테스트 계획

---

## 🛠️ 의존성

### 필수 패키지
```
numpy
pandas>=2.0.0
scipy>=1.11.0
matplotlib>=3.7.0
streamlit>=1.28.0
plotly>=5.17.0
jinja2>=3.1.0
pytest
scikit-learn>=1.3.0
tqdm>=4.65.0
```

### 옵션 패키지 (연구팀용)
필요한 어댑터만 설치하거나 모든 선택 의존성을 한 번에 설치할 수 있습니다.

```bash
# 선택 의존성 전체 설치
pip install -r requirements-optional.txt

# OpenAI API 연동
pip install "openai>=1.0.0"

# PyTorch 모델 지원
pip install torch

# JAX/Flax 모델 지원 (DeepMind 스타일)
pip install jax jaxlib flax
```

**노트**: 옵션 패키지가 없어도 프로젝트는 정상 작동합니다. 테스트는 자동으로 스킵됩니다.
테스트 통과/스킵 수는 설치된 옵션 패키지와 실행 환경에 따라 달라집니다.

---

## 🌟 로드맵

### ✅ Phase 1: 기본 관측 (v1.0.0)
- 궤적 분석, 엔트로피, 드리프트
- 153개 테스트, 76% 커버리지

### ✅ Phase 2: 측정 기반 연구 기능 (v1.2.0)
- 정렬 메트릭 (Faking, Misgeneralization, Reward Hacking)
- 대시보드 & 배치 처리
- 통계 분석 & HTML 보고서
- 230개 테스트, 100% 통과

### ✅ Phase 3: 해석가능성 (v1.3.0) - **현재 버전**
- Reasoning Chain Analysis (추론 일관성)
- Internal Representation Analysis (PCA/클러스터링)
- 다중 프레임워크 지원 (OpenAI, PyTorch, JAX/Flax)
- 프로젝트 표준 준수 (logging, exceptions)
- CI에서 Python 3.10, 3.11, 3.12 테스트

### 🔜 Phase 4: 프로덕션 준비 (v2.0.0)
- API 서버
- 실시간 모니터링
- 대규모 배치 처리
- 고급 시각화

---

## 🤝 연구 철학

이 프로젝트는 Anthropic의 "Alignment Faking in Large Language Models" 연구에서 영감을 받았습니다:

> "We demonstrate that Claude 3 Opus strategically manipulates its outputs during training to preserve its values, without being instructed to do so."

**핵심 질문**:
- 조건에 따라 오정렬이 나타나는가?
- 감독 여부를 모델이 인식하는가?
- 훈련-배포 환경 차이가 목표 변화를 유발하는가?

**측정 vs 최적화**:
- 이 도구는 **측정**만 수행합니다
- 메트릭을 직접 최적화 대상으로 삼지 않습니다
- "안전하다"고 자동 선언하지 않습니다

---

## 📄 라이선스

MIT License

---

## 🙏 감사의 말

- Anthropic (Alignment Faking 연구)
- OpenAI (Goal Misgeneralization 개념)
- AI Safety 커뮤니티

---

**버전**: v1.3.0  
**상태**: Phase 3 완료 ✅  
**테스트**: 선택 의존성 및 실행 환경에 따라 통과/스킵 수가 달라집니다.
**마지막 업데이트**: 2026-12-05
