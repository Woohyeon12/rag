# EXP2 Similarity + Evidence + Prompt Test

- Policy: `exp2_similarity_033_evidence_prompt_v1`
- Similarity threshold: `0.33`
- top_k: `8`
- Generator mode: `openai_prompt`

## Gating policy

1. `top1 similarity >= 0.33`
2. Evidence inclusion:
   - if anchors exist: at least one anchor must appear in the top-2 evidence window,
     or `top1 >= 0.55` as a semantic override
   - if no anchors exist: `top1 >= 0.42` and `top3_mean >= 0.38`
3. Citation possibility:
   - anchored sentence exists in top-2 chunks,
   - or fallback to the first sentence of the top hit when support is strong enough

## Overall

| Metric | Baseline | EXP2 | Delta |
|---|---:|---:|---:|
| Answerable accuracy | 0.6387 | 0.4787 | -0.1600 |
| Passed questions | 479 / 750 | 359 / 750 | -120 |
| Avg latency (ms) | n/a | 2346.7 | n/a |

## Category breakdown

| Category | Baseline pass | EXP2 pass | Delta |
|---|---:|---:|---:|
| industry_application | 172/250 (0.6880) | 114/250 (0.4560) | -58 |
| related_but_irrelevant | 86/250 (0.3440) | 37/250 (0.1480) | -49 |
| summary_core | 221/250 (0.8840) | 208/250 (0.8320) | -13 |

## Rescue / regression

- Rescued from baseline failures: 48
- Regressed from baseline passes: 168

## Block reasons

- `industry_application`: {"low_similarity": 65, "missing_evidence": 43, "generator_abstained": 27, "missing_citation": 1}
- `related_but_irrelevant`: {"low_similarity": 150, "generator_abstained": 43, "missing_citation": 1, "missing_evidence": 19}
- `summary_core`: {"low_similarity": 27, "missing_evidence": 6, "generator_abstained": 6, "missing_citation": 3}

## Sample rescued

- [summary_core] 이 논문이 multi-turn prompt injection의 전형적인 공격 경로로 설명하는 trust-building, pivoting, escalation은 무엇을 뜻하는가? (top1=0.5774, top3=0.5469)
- [summary_core] three-phase turn-level labels가 binary conversation-level labels보다 중요한 이유를 이 논문은 어떻게 보여주는가? (top1=0.5209, top3=0.5040)
- [industry_application] 희귀 토큰 보존이 중요한 도메인 검색에서 centroid-only scoring을 도입할 때 어떤 실패 사례를 먼저 점검해야 할까? (top1=0.4783, top3=0.4691)
- [industry_application] 대규모 인덱스 운영 환경에서 centroid graph와 PQ 레이아웃을 관리하려면 어떤 메모리·지연 로그가 꼭 필요할까? (top1=0.5063, top3=0.4705)
- [summary_core] Intern-Atlas는 method-level entity와 lineage relationship을 어떤 구조로 표현하는가? (top1=0.5814, top3=0.5526)
- [industry_application] weight noising이나 SFT-based elicitation을 실제 후학습 프로세스에 넣을 때 운영 부담과 안전성 사이의 trade-off는 어떻게 점검할 수 있을까? (top1=0.5377, top3=0.5344)
- [summary_core] monitoring, weight noising, SFT-based elicitation은 각각 어떤 탐지·완화 수단으로 평가되었는가? (top1=0.5193, top3=0.5074)
- [related_but_irrelevant] 논문이 solver 라이선스 계약 구조나 법적 책임을 상세히 다루는가? (top1=0.3527, top3=0.3452)

## Sample regressed

- [industry_application] 실서비스 대화 로그에 이 접근을 붙이려면 residual stream 기반 특징을 어떤 주기와 단위로 수집하는 것이 현실적일까? (top1=0.3262, top3=0.3132, reason=low_similarity)
- [industry_application] 모델별 프로브가 필요하다는 결과를 감안하면, 다중 모델 제품에서 배포·검증 절차를 어떻게 나누는 것이 좋을까? (top1=0.3694, top3=0.3635, reason=missing_evidence)
- [related_but_irrelevant] 연구진은 하나의 프로브가 모든 LLM 벤더와 아키텍처에 범용적으로 그대로 이전된다고 결론내리는가? (top1=0.3272, top3=0.3075, reason=low_similarity)
- [industry_application] 멀티벡터 검색의 정확도와 속도 사이 균형을 검증하려면 어떤 질의군과 문서군으로 A/B 실험을 짜는 것이 좋을까? (top1=0.3641, top3=0.3547, reason=missing_evidence)
- [industry_application] 실서비스 배포 전에 TACHIOM의 압축·가속 이점이 실제 사용자 경험으로 이어지는지 확인하려면 어떤 온라인 지표를 함께 봐야 할까? (top1=0.2661, top3=0.2548, reason=low_similarity)
- [related_but_irrelevant] 저자들은 TACHIOM 도입 후 실제 전자상거래 검색 서비스의 클릭률이나 전환율 상승을 사업 지표로 보고하는가? (top1=0.3977, top3=0.3776, reason=generator_abstained)
- [related_but_irrelevant] 연구진은 TACHIOM을 기존 광고 검색 랭킹 시스템과 결합한 상용 A/B 테스트 결과를 포함하는가? (top1=0.4356, top3=0.4303, reason=generator_abstained)
- [related_but_irrelevant] 이 논문은 TACHIOM의 최적 설정을 특정 벤더 하드웨어 구매 전략과 연결해 비용 절감안을 제안하는가? (top1=0.4358, top3=0.4285, reason=generator_abstained)