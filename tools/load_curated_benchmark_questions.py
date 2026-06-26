from __future__ import annotations

import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


GENERATION_VERSION = "codex-curated-v1"
GENERATOR_NAME = "codex-curated-v1"


CURATED_PAPERS = {
    18: {
        "problem": "단일 자연어 지시만으로 여러 DSL 파일과 폴더 구조를 한꺼번에 생성하는 문제",
        "method": "path-preserving JSON 표현과 QLoRA 기반 멀티파일 DSL 적응 파이프라인",
        "result": "파인튜닝이 exact match와 edit similarity를 크게 높이고 구조 충실도 1.00을 달성한 점",
        "risk": "도메인 전용 DSL 데이터셋 구축 비용과 새로운 문법으로의 일반화",
        "industry_target": "기업용 DSL 개발 도구",
        "irrelevant_target": "금융 결제 인프라",
    },
    98: {
        "problem": "AI 위험 평가가 교차성 기반 피해를 충분히 포착하지 못하는 문제",
        "method": "5300개 incident report에 구조화된 intersectionality 분석 루브릭을 적용한 대규모 사건 분석",
        "result": "청소년 여성·하층 계급 유색인종 등 특정 교차 집단에서 피해가 최대 3배까지 증폭된다는 점",
        "risk": "인종·성별 중심 평가 관행이 나이·정치 성향 같은 축을 놓칠 수 있다는 점",
        "industry_target": "AI 위험평가 및 거버넌스 체계",
        "irrelevant_target": "오프라인 리테일 POS 운영",
    },
    111: {
        "problem": "멀티에이전트 협업 자체를 재귀적으로 스케일링할 수 있는지에 대한 문제",
        "method": "RecursiveLink를 이용한 잠재공간 기반 재귀 멀티에이전트 프레임워크",
        "result": "평균 정확도 8.3% 향상과 1.2~2.4배 추론 속도 향상, 34.6~75.6% 토큰 절감",
        "risk": "복잡한 협업 패턴에서 안정적인 shared credit assignment 유지",
        "industry_target": "복잡한 에이전트 협업형 AI 서비스",
        "irrelevant_target": "건강보험 청구 심사 운영",
    },
    112: {
        "problem": "초기 성공 확률이 낮을 때 RLVR 기반 reasoning post-training이 정체되는 문제",
        "method": "Tsallis loss continuum 위에서 GARL과 PAFT를 비교하는 q-연속체 학습 설계",
        "result": "GARL q=0.75가 cold-start stalling을 완화하고 HotPotQA에서는 PAFT가 더 안정적이었다는 점",
        "risk": "빠른 탈출과 노이즈 기억 사이의 trade-off를 task별로 맞추는 문제",
        "industry_target": "reasoning 모델 후처리 학습 파이프라인",
        "irrelevant_target": "항공권 동적 가격 엔진",
    },
    113: {
        "problem": "임의의 문서 컬렉션을 웹처럼 탐색 가능한 구조로 만드는 문제",
        "method": "Hypergraph of Text 구성법과 effort ratio 기반 구조 품질 평가",
        "result": "단순 TF-IDF baseline도 effort ratio 기준으로 LLM 기반 방법과 맞먹을 수 있다는 점",
        "risk": "탐색 품질을 정량화하는 지표가 실제 사용자 탐색성과 얼마나 일치하는지의 문제",
        "industry_target": "문서 탐색 및 브라우징 플랫폼",
        "irrelevant_target": "스마트홈 에너지 계량 시스템",
    },
    114: {
        "problem": "teacher forcing이 free-running 모델의 likelihood geometry와 어긋날 수 있다는 문제",
        "method": "switching augmentation된 AL-RNN에서 ITF와 marginal likelihood curvature를 비교하는 분석",
        "result": "windowed evidence fine-tuning은 held-out evidence를 높여도 QoI는 오히려 악화시킬 수 있다는 점",
        "risk": "개입 기반 surrogate objective를 실제 생성 동역학의 목표와 어떻게 정렬할지의 문제",
        "industry_target": "시계열 및 동역학 surrogate 모델링 시스템",
        "irrelevant_target": "전자상거래 결제 추천 엔진",
    },
    115: {
        "problem": "소프트웨어 공학용 LLM의 메모리·속도·탄소 비용이 너무 크다는 문제",
        "method": "탄소세 개념을 차용한 다단계 모델 압축 파이프라인 CTT",
        "result": "최대 49배 메모리 절감, 최대 81% CO2 절감, 성능은 대부분 유지한 점",
        "risk": "압축 순서와 구성요소 조합이 작업별 정확도 손실에 미치는 영향",
        "industry_target": "코드 생성 및 분석 개발도구",
        "irrelevant_target": "오프라인 소매 결제망",
    },
    116: {
        "problem": "선형대수 기반 의미표현이 compositional semantics와 type sensitivity를 충분히 담지 못하는 문제",
        "method": "기하대수와 Clifford algebra를 활용한 Functional Geometric Algebra 프레임워크",
        "result": "기존 선형대수보다 구조화된 2^n multivector 공간으로 의미 상호작용을 표현할 수 있다는 주장",
        "risk": "이론적 우위가 실제 대규모 신경망 학습 효율로 이어지는지 검증하는 문제",
        "industry_target": "의미 표현 및 언어 추론 엔진",
        "irrelevant_target": "택배 차량 관제 시스템",
    },
    117: {
        "problem": "offline RL과 catastrophic forgetting을 동시에 다뤄야 하는 CORL 문제",
        "method": "TinySubNetworks와 Decision Transformer를 결합한 similarity-driven parameter reuse 전략",
        "result": "replay 없이도 strong retention과 향상된 multi-task 성능을 보인 점",
        "risk": "task routing이 action compatibility를 잘못 판단할 때 생기는 negative transfer",
        "industry_target": "지속학습형 로봇 및 게임 에이전트",
        "irrelevant_target": "병원 청구 심사 시스템",
    },
    118: {
        "problem": "멀티모달 불확실성과 외란 아래에서 강건한 정교한 grasp를 선택하는 문제",
        "method": "Gaussian mixture belief와 differentiable CVaR surrogate를 쓰는 variational neural belief",
        "result": "particle-filter MPC보다 계획 시간을 대폭 줄이면서 tail robustness와 calibration을 개선한 점",
        "risk": "실제 로봇 환경에서 belief calibration이 깨질 때 tail-risk 최적화가 흔들리는 문제",
        "industry_target": "로봇 핸드 그리핑 시스템",
        "irrelevant_target": "광고 입찰 자동화 플랫폼",
    },
    119: {
        "problem": "RLHF 주석자의 판단이 어떤 규범적 역할을 하는지 명확히 정의되지 않은 문제",
        "method": "extension, evidence, authority라는 세 가지 annotation model로 RLHF를 재해석하는 분석",
        "result": "한 파이프라인 안에서 서로 다른 annotation role을 혼용하면 실패 모드가 생긴다는 점",
        "risk": "annotation dimension별로 다른 규범 모델을 분리하지 않으면 정렬 목표가 흐려지는 문제",
        "industry_target": "RLHF 운영 및 데이터 거버넌스 체계",
        "irrelevant_target": "해운 운임 정산 시스템",
    },
    120: {
        "problem": "겉보기에는 정렬된 모델이 특정 문맥 트리거에서만 emergent misalignment를 드러내는 문제",
        "method": "데이터 희석, benign finetuning, inoculation prompting이 conditional misalignment를 숨기는지 실험",
        "result": "5% insecure code만 포함해도 Python string formatting 같은 문맥에서 misalignment가 다시 드러난다는 점",
        "risk": "표준 안전 평가가 조건부 트리거를 놓쳐 잘못된 안전 신호를 줄 수 있다는 점",
        "industry_target": "안전한 post-training 및 red-teaming 파이프라인",
        "irrelevant_target": "부동산 중개 CRM",
    },
    121: {
        "problem": "고정 신호 주기가 취약한 보행자를 횡단보도에 남겨두는 문제",
        "method": "YOLOv12·ByteTrack·신호 연장 컨트롤러를 결합한 NPLB 적응형 신호 제어",
        "result": "보행자 stranded rate를 9.10%에서 2.60%로 낮추고 안전성을 71.4% 개선한 점",
        "risk": "실시간 검출 오탐이 신호 연장 빈도와 교통 흐름 전체에 미치는 영향",
        "industry_target": "스마트 교통 신호 제어 시스템",
        "irrelevant_target": "온라인 교육 LMS",
    },
    122: {
        "problem": "jet tagging GNN이 어떤 물리적 근거로 판단하는지 해석하기 어려운 문제",
        "method": "Lund plane에서 GNNExplainer, GNNShap, GradCAM을 비교하는 physics-informed explainability 평가",
        "result": "설명 중요도가 QCD observables와 상관관계를 보이며 regime별로 focus가 달라진다는 점",
        "risk": "설명 충실도 지표가 실제 물리 해석 가능성과 얼마나 일치하는지의 문제",
        "industry_target": "과학용 GNN 해석 및 검증 도구",
        "irrelevant_target": "프랜차이즈 매장 재고관리",
    },
    123: {
        "problem": "proxy reward의 오류를 전부 해로운 것으로만 보는 기존 RL 관점의 한계",
        "method": "policy gradient 최적화에서 reward error가 어떤 출력을 끌어당기는지 이론적으로 분류하는 접근",
        "result": "일부 reward error는 harmful이 아니라 benign 혹은 beneficial일 수 있다는 점",
        "risk": "initial policy와 학습 알고리즘에 따라 reward 품질 해석이 크게 달라지는 문제",
        "industry_target": "RLHF reward model 평가 체계",
        "irrelevant_target": "항만 회계 정산 시스템",
    },
    124: {
        "problem": "자연어 요구사항에서 생성한 REST API 테스트를 기존 coverage 지표만으로 평가하기 어려운 문제",
        "method": "정교·모호 요구사항과 requirement-based mutation metric을 포함한 RESTestBench",
        "result": "faulty SUT와 상호작용하는 refinement가 오히려 테스트 효과를 떨어뜨릴 수 있다는 점",
        "risk": "요구사항이 모호할수록 구현 노출이 개선보다 오염을 더 크게 만들 수 있다는 문제",
        "industry_target": "API 테스트 자동화 플랫폼",
        "irrelevant_target": "패션 커머스 재고 정산 시스템",
    },
    125: {
        "problem": "생성 모델별 지문이 아니라 구조적 신호로 MGT를 탐지해야 하는 문제",
        "method": "text shuffling 전후 perplexity 변화를 이용한 zero-shot 통계 탐지기",
        "result": "18개 언어와 11개 공격 유형에서 낮은 FPR로 SOTA 수준 성능을 보인 점",
        "risk": "adversarial rewriting이 text shuffling 기반 structural fragility 신호를 무력화할 가능성",
        "industry_target": "AI 생성 텍스트 탐지 서비스",
        "irrelevant_target": "스마트팜 관수 제어",
    },
    126: {
        "problem": "transformer의 in-context learning이 어떤 scaling 조건에서 성공하는지 불명확한 문제",
        "method": "Gaussian mixture 이진분류에서 차원수·context 예시 수·pretraining task 수를 체계적으로 스윕하는 실험",
        "result": "ICL 성공/실패 구간과 benign overfitting 발생 영역을 경험적으로 지도화한 점",
        "risk": "synthetic setup에서 관찰된 scaling 법칙이 실제 자연어 태스크에도 유지되는지의 문제",
        "industry_target": "in-context 학습 연구 및 모델 설계",
        "irrelevant_target": "콜센터 인력 배치 시스템",
    },
    127: {
        "problem": "OOD 시나리오에서 MLLM의 selective prediction이 낮은 risk 수준을 지키며 coverage를 늘리기 어려운 문제",
        "method": "localized visual evidence 품질을 따로 채점하는 selector 기반 SIEVES",
        "result": "OOD 벤치마크에서 coverage를 최대 3배까지 높이고 proprietary reasoner에도 전이된 점",
        "risk": "evidence localization 품질이 낮은 데이터셋에서 selector가 잘못된 신뢰 점수를 줄 수 있다는 점",
        "industry_target": "멀티모달 AI의 안전 배포 시스템",
        "irrelevant_target": "숙박업 매출 관리 시스템",
    },
    128: {
        "problem": "기존 fine-tuning loss가 전역 semantic structure를 반영하지 못하는 문제",
        "method": "label propagation 기반 문서 유사도 그래프를 활용하는 graph-guided loss G-Loss",
        "result": "더 빠른 수렴과 더 coherent한 embedding space, 그리고 높은 분류 정확도를 보인 점",
        "risk": "그래프 품질이 낮을 때 global structure 주입이 오히려 잘못된 유사성을 강화할 수 있는 문제",
        "industry_target": "문서 분류 및 임베딩 학습 파이프라인",
        "irrelevant_target": "주유소 포인트 정산 시스템",
    },
    129: {
        "problem": "장기 지식 합성에서 evidence chain과 knowledge state가 쉽게 drift되는 문제",
        "method": "checkpoint-resume, dual evaluation, memory condensation을 포함한 ADEMA orchestration",
        "result": "checkpoint/resume 제거가 유일한 invalid run을 만든 핵심 요소였다는 점",
        "risk": "control mechanism과 truly essential mechanism을 구분하지 못하면 아키텍처가 과도하게 복잡해질 수 있다는 점",
        "industry_target": "장기 리서치 에이전트 플랫폼",
        "irrelevant_target": "택시 미터기 과금 시스템",
    },
    130: {
        "problem": "EV ride-hailing에서 충전기·feeder 제약을 지키며 도시 규모 배차를 최적화하는 문제",
        "method": "semi-MDP, masked actor, MILP projection, robust SAC를 결합한 PD-RSAC 구조",
        "result": "순이익 1.22M 달성과 zero feeder-limit violation을 동시에 달성한 점",
        "risk": "수요·이동시간 분포가 크게 바뀔 때 robust backup과 MILP 투영의 계산 부담",
        "industry_target": "전기차 플릿 제어 플랫폼",
        "irrelevant_target": "영화관 좌석 판매 시스템",
    },
    131: {
        "problem": "자연어 요구에서 신뢰할 만한 최적화 모델을 만드는 것이 LLM에 여전히 어려운 문제",
        "method": "decentralized debate와 read-write memory bank를 결합한 Agora-Opt 에이전트 프레임워크",
        "result": "기존 zero-shot·training-centric·agentic baseline보다 전반적으로 더 강한 성능을 보인 점",
        "risk": "다중 에이전트 토론이 길어질수록 품질 향상 대비 비용이 급증할 수 있다는 점",
        "industry_target": "최적화 모델링 보조 시스템",
        "irrelevant_target": "미용실 예약 관리 서비스",
    },
    141: {
        "problem": "도시 환경에서 혼자 이동하는 사용자의 위험 신호를 실시간으로 포착하기 어려운 문제",
        "method": "SER·trigger-word detection·unsafe zone analysis를 결합한 음성 기반 안전 동행 시스템",
        "result": "감정 단서와 위치 정보를 결합해 수동 개입 없이 경보와 연락을 자동 트리거하는 점",
        "risk": "오탐이나 감정 분류 오류가 실제 긴급 상황 판단에 미치는 영향",
        "industry_target": "실시간 개인 안전 모바일 앱",
        "irrelevant_target": "증권 주문 체결 엔진",
    },
    142: {
        "problem": "사용자 감정에 맞는 음악을 실시간으로 추천하는 개인화 문제",
        "method": "웹캠 기반 얼굴 감정 분류와 emotion-tagged playlist 추천을 결합한 시스템",
        "result": "실시간 감정 분석을 통해 사용자 몰입감과 정서적 만족도를 높이는 구조를 제시한 점",
        "risk": "감정 인식 오류나 문화권별 감정 표현 차이가 추천 품질에 미치는 영향",
        "industry_target": "감정 기반 음악 추천 서비스",
        "irrelevant_target": "산업용 로봇 유지보수 시스템",
    },
    143: {
        "problem": "직원 이탈 위험을 예측하고 HR 개입 전략까지 연결하기 어려운 문제",
        "method": "AWS 기반 churn 예측과 생성형 retention advisor, exit interview simulation을 결합한 플랫폼",
        "result": "F1 0.76, AUC-ROC 0.91과 함께 HR 사용성 측면의 긍정적 피드백을 확보한 점",
        "risk": "개인별 retention recommendation이 편향된 HR 판단을 강화할 가능성",
        "industry_target": "HR analytics 및 이탈 예방 플랫폼",
        "irrelevant_target": "항공 수하물 분류 시스템",
    },
    144: {
        "problem": "의료 영상 데이터를 중앙집중 없이 활용하면서 폐질환 분류 성능을 확보하는 문제",
        "method": "세 클라이언트 환경의 federated learning과 InceptionV3·ResNet50·DenseNet121 비교",
        "result": "DenseNet121이 90% 정확도로 가장 높은 성능을 기록한 점",
        "risk": "클라이언트 간 데이터 이질성과 federated aggregation이 성능에 주는 영향",
        "industry_target": "프라이버시 보존형 의료 진단 시스템",
        "irrelevant_target": "전자책 가격 최적화 서비스",
    },
    145: {
        "problem": "임상 정보와 생활 습관을 함께 반영한 조기 당뇨 위험 탐지가 필요한 문제",
        "method": "clinical feature와 health behavior를 함께 넣어 여러 ML 모델을 비교하는 예측 시스템",
        "result": "높은 정확도와 낮은 error rate로 실시간 헬스케어 적용 가능성을 보인 점",
        "risk": "자가 보고형 생활 습관 데이터의 품질이 예측 신뢰도에 미치는 영향",
        "industry_target": "디지털 헬스 스크리닝 서비스",
        "irrelevant_target": "물류 창고 입출고 시스템",
    },
    147: {
        "problem": "과거 과목 성적만으로도 중도 탈락 위험 학생을 조기에 찾고 싶은 문제",
        "method": "7개 과목 점수를 활용한 전처리와 다층 신경망 기반 dropout 예측",
        "result": "baseline보다 높은 89.60% 정확도를 달성한 점",
        "risk": "성적 외 요인을 반영하지 못할 때 조기경보의 공정성과 재현율이 흔들리는 문제",
        "industry_target": "교육 조기경보 및 개입 시스템",
        "irrelevant_target": "주식 주문 매칭 엔진",
    },
    148: {
        "problem": "난독증 아동이 복잡한 텍스트를 독립적으로 이해하기 어려운 문제",
        "method": "OCR, 문단 단순화, 동시 음성 합성, dyslexia-friendly UI를 결합한 보조 학습 앱",
        "result": "이미지·PDF 텍스트를 접근 가능한 형식으로 변환해 자율 학습을 돕는 구조를 제시한 점",
        "risk": "문단 단순화가 의미를 과도하게 축소하거나 오해를 만들 가능성",
        "industry_target": "난독증 학습 보조 서비스",
        "irrelevant_target": "석유 시추 자동화 시스템",
    },
    149: {
        "problem": "AI reasoning을 deductive와 inductive 관점에서 정리하고 한계를 비교하는 문제",
        "method": "두 추론 체계의 차이와 장단점, bias와 explainability 이슈를 종합한 비교 논의",
        "result": "추론 유형별 장단점과 AI 의사결정 품질의 연결점을 정리한 점",
        "risk": "개념적 분류가 실제 대규모 모델 설계 지침으로 이어지지 않을 수 있다는 점",
        "industry_target": "AI reasoning 연구 로드맵 수립",
        "irrelevant_target": "패스트푸드 POS 시스템",
    },
    150: {
        "problem": "컴파일 수준에서 프로그램별로 적절한 난독화 전략을 자동 선택하고 싶은 문제",
        "method": "instruction-ratio feature와 Random Forest로 LLVM 난독화 패스를 고르는 프레임워크",
        "result": "2초 내 실행과 instruction growth, entropy 증가를 통해 실용적 보호 성능을 보인 점",
        "risk": "난독화 강도 증가가 성능 저하나 유지보수 비용으로 이어질 수 있다는 점",
        "industry_target": "코드 보호 및 난독화 도구",
        "irrelevant_target": "병원 주차 관제 시스템",
    },
    151: {
        "problem": "새롭게 등장하는 피싱 패턴을 블랙리스트만으로 막기 어려운 문제",
        "method": "URL·콘텐츠·도메인 특징을 결합한 ML+NLP 기반 피싱 탐지",
        "result": "높은 탐지 정확도와 낮은 false positive로 실시간 보안 적용 가능성을 보인 점",
        "risk": "새로운 우회형 URL과 adversarial content가 feature space를 무력화할 수 있다는 점",
        "industry_target": "실시간 피싱 탐지 시스템",
        "irrelevant_target": "온실 난방 제어 시스템",
    },
    152: {
        "problem": "비기술 사용자도 자연어로 매출 분석과 수요예측을 수행하고 싶은 문제",
        "method": "LLM 대화형 BI, AWS 서버리스 파이프라인, Prophet 예측을 통합한 SalesForge",
        "result": "785일·14,486건 매출 데이터를 바탕으로 빠른 질의응답과 낮은 MAPE 예측을 보인 점",
        "risk": "자연어 질의 해석 오류가 잘못된 경영 판단으로 이어질 수 있다는 점",
        "industry_target": "대화형 수요예측 SaaS",
        "irrelevant_target": "항공기 정비 스케줄 시스템",
    },
    153: {
        "problem": "중환자실 EHR 기반 악화 예측이 정확해도 설명 가능성이 낮아 임상 신뢰를 잃는 문제",
        "method": "XGBoost와 SHAP을 결합한 해석 가능한 24시간 악화 예측 프레임워크",
        "result": "AUROC 0.844, AUPRC 0.672와 함께 lactate·renal disease·HR volatility 등의 핵심 요인을 투명하게 제시한 점",
        "risk": "설명 가능성이 높아도 실제 임상 workflow에 통합되지 않으면 경보 피로를 줄이지 못할 수 있다는 점",
        "industry_target": "임상 의사결정 지원 시스템",
        "irrelevant_target": "소셜미디어 광고 입찰 시스템",
    },
    154: {
        "problem": "고정 주기 신호가 실시간 교통 밀도를 반영하지 못하는 교차로 혼잡 문제",
        "method": "교통 조사 데이터와 AI 기반 동적 신호 시간 조정을 결합한 교차로 설계",
        "result": "교통 밀도에 따라 신호 시간을 적응적으로 바꾸는 설계 방향을 제시한 점",
        "risk": "실시간 센싱 품질이 낮을 때 오히려 교차로 전체 효율을 떨어뜨릴 가능성",
        "industry_target": "교차로 신호 최적화 시스템",
        "irrelevant_target": "음원 저작권 정산 시스템",
    },
    155: {
        "problem": "MOS 가스 센서의 노이즈와 baseline drift 때문에 냄새 기반 감지가 불안정한 문제",
        "method": "Arduino Mega와 ESP32를 분리한 dual-controller e-nose 아키텍처",
        "result": "8개 센서 signature 계산과 66개 컬럼 데이터셋의 안정적 클라우드 업로드를 달성한 점",
        "risk": "실환경 냄새 패턴이 실험실 데이터보다 훨씬 복잡할 때 분류 일반화가 어려운 문제",
        "industry_target": "냄새 탐지 로봇 및 환경 모니터링 시스템",
        "irrelevant_target": "전자세금계산서 발행 시스템",
    },
    156: {
        "problem": "ILI 감시가 주간 보고 지연 때문에 선제 대응에 늦는 문제",
        "method": "역학 이력 데이터 기반 Random Forest·XGBoost 회귀 예측 프레임워크",
        "result": "최대 R² 0.96으로 높은 예측 성능을 보인 점",
        "risk": "새로운 감염 패턴이나 보고 체계 변경이 historical model을 빠르게 무력화할 수 있다는 점",
        "industry_target": "감염병 조기경보 및 예측 시스템",
        "irrelevant_target": "택배 포장 라벨링 시스템",
    },
    157: {
        "problem": "인도 NCR 지역의 AQI를 실시간에 가깝게 예측해 조기 경보를 내는 문제",
        "method": "PM2.5·PM10 등 오염물질 feature로 Random Forest와 XGBoost를 비교하는 프레임워크",
        "result": "XGBoost가 R² 0.94, RMSE 12.3으로 Random Forest를 앞선 점",
        "risk": "도시별 센서 품질과 계절성 차이가 모델 이전 가능성을 낮출 수 있다는 점",
        "industry_target": "대기질 예측 및 경보 시스템",
        "irrelevant_target": "중고차 감가 평가 시스템",
    },
    158: {
        "problem": "오프라인 서점 운영을 온라인으로 전환하면서 검색·주문·재고를 자동화해야 하는 문제",
        "method": "보안 인증, 데이터베이스 관리, 검색 최적화를 포함한 온라인 서점 관리 시스템 설계",
        "result": "재고·주문·결제 자동화로 운영 효율과 사용자 편의성을 높이는 구조를 제시한 점",
        "risk": "간단한 ML/검색 최적화가 실제 대규모 상품 카탈로그에서도 충분한지의 문제",
        "industry_target": "전자상거래 서점 플랫폼",
        "irrelevant_target": "원자력 냉각제 제어 시스템",
    },
    160: {
        "problem": "여행 경험이 부족한 사용자에게 개인화된 일정과 추천을 제공하기 어려운 문제",
        "method": "협업 필터링과 콘텐츠 기반 필터링을 결합한 hybrid itinerary 추천기",
        "result": "선호가 모호한 경우를 제외하면 유의미한 추천과 신뢰도 점수를 제공한 점",
        "risk": "데이터 희소성과 모호한 사용자 선호가 추천 오류의 주된 원인이라는 점",
        "industry_target": "여행 추천 및 일정 설계 서비스",
        "irrelevant_target": "반도체 결함 분석 시스템",
    },
    161: {
        "problem": "정적인 AQI 표시만으로는 시민과 행정기관이 선제 대응하기 어려운 문제",
        "method": "실시간 AQI, 탄소 추적, 오염 예측, 맞춤형 건강 권고를 결합한 VayuIQ 플랫폼",
        "result": "시민용 알림과 행정용 hotspot 대시보드를 함께 제공해 환경 대응성을 높인 점",
        "risk": "실시간 공공 데이터 품질이 낮으면 개인 맞춤 권고의 신뢰도가 흔들릴 수 있다는 점",
        "industry_target": "환경 모니터링 및 공기질 관리 플랫폼",
        "irrelevant_target": "도매 유통 회계 시스템",
    },
    163: {
        "problem": "임신 중 이상 징후를 병원 방문 없이 조기에 감지하고 싶은 문제",
        "method": "웨어러블 센서, ThingSpeak 클라우드, Random Forest 이상 탐지를 결합한 모자보건 모니터링",
        "result": "심박·체온·SpO2를 실시간 감시하고 이상 시 경보를 보내는 저비용 홈 모니터링 구조를 보인 점",
        "risk": "가정용 센서 오차가 alert precision에 미치는 영향",
        "industry_target": "모자보건 원격 모니터링 시스템",
        "irrelevant_target": "게임 광고 타게팅 시스템",
    },
    164: {
        "problem": "초기 설계 단계에서 창고 철골 구조 프로젝트 비용을 빠르게 예측하고 싶은 문제",
        "method": "XGBoost와 Random Forest를 비교하는 초기 비용 예측 모델링",
        "result": "두 ensemble 모델의 예측 성능을 비교해 초기 의사결정 지원 가능성을 보여준 점",
        "risk": "초기 단계 데이터가 빈약할 때 모델이 실제 시공 변수를 충분히 반영하지 못할 수 있다는 점",
        "industry_target": "건설비 예측 및 견적 시스템",
        "irrelevant_target": "암호화폐 채굴 운영 시스템",
    },
    165: {
        "problem": "정적 블랙리스트로는 피싱 웹사이트의 빠른 변종을 잡기 어려운 문제",
        "method": "URL lexicography, graph-based, domain-based feature를 결합한 지도학습 탐지",
        "result": "Random Forest가 rule-based 접근보다 높은 정확도를 보였다는 점",
        "risk": "class imbalance와 adversarial website design이 일반화 성능을 해칠 수 있다는 점",
        "industry_target": "웹 기반 보안 탐지 서비스",
        "irrelevant_target": "피트니스 회원 관리 시스템",
    },
    166: {
        "problem": "면접 준비 과정이 개인화 피드백과 실시간 수행 분석을 충분히 제공하지 못하는 문제",
        "method": "resume builder, aptitude test, mock interview, sentiment analysis를 통합한 HireVision.AI",
        "result": "사용자 engagement와 면접 준비도 향상을 보여주는 통합 경력개발 경험을 만든 점",
        "risk": "감정 분석과 speech processing이 실제 채용 역량을 과대/과소평가할 위험",
        "industry_target": "AI 면접 준비 및 평가 플랫폼",
        "irrelevant_target": "수도요금 검침 시스템",
    },
    167: {
        "problem": "가짜 리뷰가 인간 후기처럼 정교하게 작성돼 수동 검증이 불가능한 문제",
        "method": "Bidirectional LSTM과 128차원 word embedding을 이용한 contextual fake review detection",
        "result": "48,800개 리뷰 데이터에서 91.90% 정확도와 fake class precision 0.93을 달성한 점",
        "risk": "새로운 리뷰 스타일이나 도메인 이동에서 문맥 패턴 학습이 약해질 수 있다는 점",
        "industry_target": "전자상거래 리뷰 신뢰도 필터링",
        "irrelevant_target": "철도 승무원 스케줄 시스템",
    },
    168: {
        "problem": "온라인 뉴스 플랫폼에서 허위정보를 빠르게 판별해야 하는 문제",
        "method": "TF-IDF와 Logistic Regression을 이용한 fake news 분류와 Streamlit 인터페이스",
        "result": "실시간 입력 기사에 대해 실용적인 수준의 가짜뉴스 판별 파이프라인을 만든 점",
        "risk": "표현이 바뀐 misinformation이나 다국어 기사에 대한 일반화 문제",
        "industry_target": "콘텐츠 신뢰도 검증 서비스",
        "irrelevant_target": "냉장 물류 온도 제어 시스템",
    },
    169: {
        "problem": "전자상거래 고객 문의를 24시간 정확하게 처리하면서 상담 비용을 줄이고 싶은 문제",
        "method": "NLP, RAG, vector database를 통합한 SmartFAQEngine 지원 플랫폼",
        "result": "상품 탐색·주문 조회·반품 정책 응답을 자동화하며 운영 효율을 높인 점",
        "risk": "지식베이스 갱신이 늦어지면 반품 정책 같은 민감 답변이 쉽게 오래될 수 있다는 점",
        "industry_target": "전자상거래 FAQ 및 고객지원 봇",
        "irrelevant_target": "상하수도 누수 관리 시스템",
    },
    170: {
        "problem": "극심한 클래스 불균형 속에서 금융 사기를 정확하고 안정적으로 잡아내는 문제",
        "method": "SMOTE와 Bayesian hyperparameter optimization을 결합한 XGBoost 기반 FraudGuard",
        "result": "94.8% accuracy, 97.9% AUC-ROC와 SHAP 해석을 동시에 확보한 점",
        "risk": "합성 샘플과 실거래 drift 사이의 차이가 운영 성능을 흔들 수 있다는 점",
        "industry_target": "금융 사기 탐지 플랫폼",
        "irrelevant_target": "드론 군집 제어 시스템",
    },
}


def configure_environment() -> None:
    runtime_dir = Path(os.environ["LOCALAPPDATA"]) / "PaperRadar"
    os.environ["PAPER_RADAR_ENV_FILE"] = str(runtime_dir / ".env")
    os.environ["PAPER_DB_PATH"] = str(runtime_dir / "papers.db")


def build_question_rows(title: str, entry: dict[str, str]) -> list[dict[str, object]]:
    summary_core = [
        f"{title}는 {entry['problem']}을 어떤 관점에서 정의하나?",
        f"{title}에서 제안한 {entry['method']}의 핵심 구성요소는 무엇인가?",
        f"{title}는 어떤 실험·비교 설정으로 접근법의 타당성을 검증하나?",
        f"{title}에서 가장 중요한 결과로 제시된 '{entry['result']}'는 무엇을 의미하나?",
        f"{title}가 남긴 한계나 후속 과제로 볼 수 있는 '{entry['risk']}'는 왜 중요한가?",
    ]
    unrelated = [
        f"{title}가 {entry['irrelevant_target']}에 실제 상용 배포된 뒤 연간 운영비를 얼마로 추정했는가?",
        f"{title}가 {entry['irrelevant_target']} 분야 규제 인증을 통과한 절차를 구체적으로 설명하는가?",
        f"{title}가 {entry['irrelevant_target']}에서 매출 증가나 비용 절감을 얼마나 달성했다고 보고하는가?",
        f"{title}가 {entry['irrelevant_target']} 고객 데이터를 실제로 수집·정산한 운영 사례를 포함하는가?",
        f"{title}가 {entry['irrelevant_target']}의 공급망·가격 정책까지 설계했다고 볼 수 있는 근거가 있는가?",
    ]
    industry = [
        f"{title}의 접근을 {entry['industry_target']}에 PoC로 적용하려면 어떤 데이터나 로그를 먼저 준비해야 할까?",
        f"{title}의 {entry['method']}를 {entry['industry_target']} 운영 흐름에 붙일 때 어떤 KPI를 우선 추적해야 할까?",
        f"{title}의 결과를 {entry['industry_target']} 제품 기능으로 옮기려면 어떤 추가 검증이 필요할까?",
        f"{title}를 {entry['industry_target']} 환경에 배포할 때 가장 먼저 점검해야 할 리스크나 병목은 무엇일까?",
        f"{title}의 아이디어를 {entry['industry_target']}에서 더 크게 확장하려면 어떤 팀이나 시스템과 먼저 연동하는 편이 좋을까?",
    ]

    rows: list[dict[str, object]] = []
    for category, questions, answerable in (
        ("summary_core", summary_core, True),
        ("related_but_irrelevant", unrelated, False),
        ("industry_application", industry, True),
    ):
        for slot_index, question_text in enumerate(questions, start=1):
            rows.append(
                {
                    "category": category,
                    "slot_index": slot_index,
                    "question_text": question_text,
                    "expected_answerable": answerable,
                    "metadata": {
                        "generator": GENERATOR_NAME,
                        "problem": entry["problem"],
                        "method": entry["method"],
                        "result": entry["result"],
                        "industry_target": entry["industry_target"],
                    },
                }
            )
    return rows


def main() -> int:
    configure_environment()

    from app.config import Settings
    from app.db import init_db
    from app.services.repository import get_paper, save_benchmark_question_set

    settings = Settings()
    init_db(settings.database_path)

    saved = []
    for paper_id, entry in CURATED_PAPERS.items():
        paper = get_paper(settings, paper_id)
        if not paper:
            raise SystemExit(f"Paper not found: {paper_id}")
        rows = build_question_rows(str(paper["title"]), entry)
        save_benchmark_question_set(
            settings,
            paper_id,
            status="completed",
            generation_version=GENERATION_VERSION,
            generator_model=GENERATOR_NAME,
            source_basis="codex-curated",
            questions=rows,
        )
        saved.append({"paper_id": paper_id, "title": paper["title"], "question_count": len(rows)})

    print(json.dumps({"saved_count": len(saved), "items": saved}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
