# Hybrid Retrieval + Guard Threshold 실험

- 기준 DB: `C:\Users\서우현\AppData\Local\PaperRadar\papers.db`
- 본문 질문 가능한 샘플: `12문항`
- 합성 거절 샘플: `4문항`

## Hybrid Retrieval
- `hybrid_strong`: positive `0.6667`, negative abstain `1.0`, grounding `0.75`, avg latency `4779.6ms`, overall `0.7417`
- `hybrid_balanced`: positive `0.6667`, negative abstain `1.0`, grounding `0.75`, avg latency `5483.9ms`, overall `0.7417`
- `dense_baseline`: positive `0.5833`, negative abstain `1.0`, grounding `0.6875`, avg latency `5157.2ms`, overall `0.6771`

## Guard Threshold
- `no_threshold`: positive `0.6667`, negative abstain `0.75`, threshold triggers `0`, avg latency `4744.1ms`, overall `0.6854`
- `high_threshold`: positive `0.5833`, negative abstain `1.0`, threshold triggers `8`, avg latency `4157ms`, overall `0.6771`
- `medium_threshold`: positive `0.5`, negative abstain `1.0`, threshold triggers `7`, avg latency `4924.1ms`, overall `0.6125`

## 최종 추천
- retrieval `hybrid_strong`, threshold `no_threshold`, positive `0.6667`, negative abstain `0.75`, overall `0.6854`
