# Phase 2 Conditional Similarity Test

- Policy: `phase2_conditional_similarity_033_v1`
- Threshold: `0.33`
- top_k: `8`

## Rule

Allow an answer when all of the following are true:
1. `top1 similarity >= 0.33`
2. Evidence inclusion: either
   - the top hits contain at least one English/alphanumeric anchor from the question, or
   - there are no such anchors and the semantic support is strong enough (`top1 >= 0.45` and `top3_mean >= 0.40`)
3. Citation possibility: either
   - a sentence in the top-2 hits contains one of the question anchors, or
   - there are no anchors and a fallback sentence can be quoted from a strong top hit

## Overall

| Metric | Baseline | Phase 2 | Delta |
|---|---:|---:|---:|
| Answerable accuracy | 0.6387 | 0.5707 | -0.0680 |
| Passed questions | 479 / 750 | 428 / 750 | -51 |

## Category breakdown

| Category | Baseline pass | Phase 2 pass | Delta |
|---|---:|---:|---:|
| industry_application | 172/250 (0.6880) | 136/250 (0.5440) | -36 |
| related_but_irrelevant | 86/250 (0.3440) | 79/250 (0.3160) | -7 |
| summary_core | 221/250 (0.8840) | 213/250 (0.8520) | -8 |

## Rescue summary

- Newly rescued from baseline failures: 111
- Baseline passes that became blocked: 162

## Sample rescued questions

- [summary_core] 이 논문이 multi-turn prompt injection의 전형적인 공격 경로로 설명하는 trust-building, pivoting, escalation은 무엇을 뜻하는가? (top1=0.5774, top3=0.5469)
- [summary_core] three-phase turn-level labels가 binary conversation-level labels보다 중요한 이유를 이 논문은 어떻게 보여주는가? (top1=0.5210, top3=0.5040)
- [industry_application] 희귀 토큰 보존이 중요한 도메인 검색에서 centroid-only scoring을 도입할 때 어떤 실패 사례를 먼저 점검해야 할까? (top1=0.4783, top3=0.4691)
- [industry_application] 대규모 인덱스 운영 환경에서 centroid graph와 PQ 레이아웃을 관리하려면 어떤 메모리·지연 로그가 꼭 필요할까? (top1=0.5063, top3=0.4705)
- [related_but_irrelevant] 이 논문은 TACHIOM을 특정 상용 벡터 DB 제품에 붙였을 때의 월간 인프라 비용을 벤더 가격표로 계산하는가? (top1=0.4697, top3=0.4485)
- [related_but_irrelevant] 이 논문은 TACHIOM이 특정 클라우드 GPU 인스턴스에서 보장해야 할 SLA 지연시간을 계약 수준으로 제시하는가? (top1=0.3341, top3=0.3174)
- [related_but_irrelevant] 이 논문은 Intern-Atlas를 기업용 유료 SaaS 제품으로 출시했을 때의 연 매출이나 가격 정책을 제시하는가? (top1=0.3532, top3=0.3498)
- [related_but_irrelevant] 저자들은 Intern-Atlas 그래프를 특허 포트폴리오 가치 평가나 M&A 실사 도구로 즉시 상용화했다고 주장하는가? (top1=0.3865, top3=0.3781)

## Sample still-blocked questions

- [industry_application] 실서비스 대화 로그에 이 접근을 붙이려면 residual stream 기반 특징을 어떤 주기와 단위로 수집하는 것이 현실적일까? (top1=0.3262, top3=0.3132, reason=low_similarity)
- [industry_application] 모델별 프로브가 필요하다는 결과를 감안하면, 다중 모델 제품에서 배포·검증 절차를 어떻게 나누는 것이 좋을까? (top1=0.3694, top3=0.3635, reason=missing_evidence)
- [related_but_irrelevant] 이 논문은 특정 상용 챗봇 서비스에 이 탐지기를 이미 배포해 실제 공격 차단률을 운영 지표로 보고하는가? (top1=0.2904, top3=0.2784, reason=low_similarity)
- [related_but_irrelevant] 이 논문은 공격 탐지기를 도입했을 때 고객 이탈 감소나 매출 보전 효과를 사업 수치로 제시하는가? (top1=0.2781, top3=0.2774, reason=low_similarity)
- [related_but_irrelevant] 연구진은 하나의 프로브가 모든 LLM 벤더와 아키텍처에 범용적으로 그대로 이전된다고 결론내리는가? (top1=0.3272, top3=0.3075, reason=low_similarity)
- [summary_core] 프로브가 24B-70B의 여러 모델 패밀리에서 재현되지만 아키텍처 간 전이되지 않는다는 결과는 무엇을 시사하는가? (top1=0.2317, top3=0.2288, reason=low_similarity)
- [industry_application] 멀티벡터 검색의 정확도와 속도 사이 균형을 검증하려면 어떤 질의군과 문서군으로 A/B 실험을 짜는 것이 좋을까? (top1=0.3641, top3=0.3547, reason=missing_evidence)
- [industry_application] 실서비스 배포 전에 TACHIOM의 압축·가속 이점이 실제 사용자 경험으로 이어지는지 확인하려면 어떤 온라인 지표를 함께 봐야 할까? (top1=0.2661, top3=0.2548, reason=low_similarity)