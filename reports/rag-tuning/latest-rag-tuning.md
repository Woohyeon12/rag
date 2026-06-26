# RAG 튜닝 실험 결과

- 기준 DB: `C:\Users\서우현\AppData\Local\PaperRadar\papers.db`
- 기준 모델: `gpt-5.2`
- 스크리닝 샘플: `18문항`
- 재검증 샘플: `36문항`

## 스크리닝 순위
1. `fact_first_prompt_v1` - overall `None`, answerable `0.6111`, unanswerable `None`, grounding `0.6111`, avg latency `5029.8ms`
2. `baseline_v1` - overall `None`, answerable `0.6111`, unanswerable `None`, grounding `0.6111`, avg latency `5855.9ms`
3. `small_chunk_v2` - overall `None`, answerable `0.5556`, unanswerable `None`, grounding `0.5556`, avg latency `4208ms`
4. `strict_prompt_v2` - overall `None`, answerable `0.5556`, unanswerable `None`, grounding `0.5556`, avg latency `4232.1ms`
5. `small_chunk_top4_v2` - overall `None`, answerable `0.5`, unanswerable `None`, grounding `0.5`, avg latency `3950.1ms`

## 최종 추천
- 추천 설정: `baseline_v1` (prompt `strict_concise_v1`, chunk `1400`, overlap `220`, top_k `6`)
- 점수: overall `None`, answerable `0.6389`, unanswerable `None`, grounding `0.6389`, avg latency `6149.7ms`
