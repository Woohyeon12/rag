# EXP3 Cached Mid-Band Test

- Policy: `exp3_cached_band_025_033_v1`
- Low gate: `< 0.25` => abstain
- Mid band: `0.25 ~ 0.33` => regenerate
- High band: `>= 0.33` => reuse baseline answer
- top_k: `8`

## Overall

| Metric | Baseline | EXP3 | Delta |
|---|---:|---:|---:|
| Answerable accuracy | 0.6387 | 0.6320 | -0.0067 |
| Passed questions | 479 / 750 | 474 / 750 | -5 |
| Avg latency (ms) | n/a | 2923.0 | n/a |
| Total tokens | n/a | n/a | Partial rerun; not directly comparable |
| Avg tokens / regenerated question | n/a | n/a | Partial rerun; not directly comparable |

## Mode counts

- `baseline_reuse`: 579
- `midband_regenerate:openai_prompt`: 136
- `gate_abstain`: 35

## Category breakdown

| Category | Baseline pass | EXP3 pass | Delta |
|---|---:|---:|---:|
| industry_application | 172/250 (0.6880) | 173/250 (0.6920) | +1 |
| related_but_irrelevant | 86/250 (0.3440) | 82/250 (0.3280) | -4 |
| summary_core | 221/250 (0.8840) | 219/250 (0.8760) | -2 |

- Rescued from baseline failures: 17
- Regressed from baseline passes: 22
- Token usage is intentionally omitted from the EXP3 report because this policy reuses baseline answers and only regenerates a subset of questions.

## Sample regenerated wins

- [related_but_irrelevant] 이 논문은 공격 탐지기를 도입했을 때 고객 이탈 감소나 매출 보전 효과를 사업 수치로 제시하는가? (top1=0.3131, tokens=4285)
- [summary_core] 프로브가 24B-70B의 여러 모델 패밀리에서 재현되지만 아키텍처 간 전이되지 않는다는 결과는 무엇을 시사하는가? (top1=0.2667, tokens=4619)
- [industry_application] 전역 구조를 활용한 임베딩 학습이 특히 유리할 제품 도메인은 어떤 것들이라고 볼 수 있을까? (top1=0.3210, tokens=3334)
- [industry_application] few-shot 프롬프트 성능이 불안정한 제품팀이라면 이 논문을 보고 어떤 세 가지 축부터 통제 실험을 해야 할까? (top1=0.3159, tokens=3969)
- [industry_application] 취약 보행자 안전 개선 효과를 실제 도시 운영 KPI로 바꾸려면 어떤 추가 현장 계측이 필요할까? (top1=0.3179, tokens=3069)
- [related_but_irrelevant] 실제 공장 배치에서 팔당 에너지 소비가 얼마나 줄었는지 수치로 보고하는가? (top1=0.2918, tokens=4637)
- [related_but_irrelevant] 사기 탐지 모델 도입 후 콜센터 인력 감소 규모를 공개하는가? (top1=0.2660, tokens=2795)
- [related_but_irrelevant] 저자들이 언론사 편집 정책이나 규제법 개정을 직접 제안하는가? (top1=0.2797, tokens=2933)

## Sample regressions

- [summary_core] 저자들이 희귀하지만 변별력 있는 토큰을 과소대표하지 않는 것이 중요하다고 보는 이유는 무엇인가? (mode=gate_abstain, top1=0.2473)
- [related_but_irrelevant] 저자들이 각 agent의 시간당 사용료나 인건비를 자세히 비교하는가? (mode=midband_regenerate:openai_prompt, top1=0.2833)
- [related_but_irrelevant] 논문에 상용 검색엔진 질의 품질 개선 사례가 포함되어 있는가? (mode=midband_regenerate:openai_prompt, top1=0.3128)
- [related_but_irrelevant] 저자들이 각 언어별 정부 규제 통과 가능성을 분석하는가? (mode=midband_regenerate:openai_prompt, top1=0.3035)
- [related_but_irrelevant] 이 연구가 광고 추천이나 장바구니 가격 할인 엔진까지 함께 제안하는가? (mode=gate_abstain, top1=0.2450)
- [summary_core] 저자들이 이 시스템을 'simple yet practical'하다고 평가한 배경은 무엇인가? (mode=gate_abstain, top1=0.2293)
- [related_but_irrelevant] 가짜 리뷰 탐지 시스템의 운영 인건비나 고객센터 비용 절감액을 제시하는가? (mode=gate_abstain, top1=0.2361)
- [related_but_irrelevant] 플랫폼이 실제 헤드헌팅 수수료를 줄였는지 산업 수치를 제시하는가? (mode=gate_abstain, top1=0.2218)