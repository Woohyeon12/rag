# Paper Radar

AI·데이터 분야 최신 논문을 자동으로 수집하고, 검색·요약·벡터 검색·PDF 본문 기반 RAG 질문답변까지 처리하는 데스크톱형 웹앱입니다.

## 주요 기능

- `arXiv`, `OpenAlex`, `Semantic Scholar`에서 최신 논문 수집
- SQLite 저장 및 중복 병합
- 키워드 검색과 벡터 검색
- 한국어 논문 요약 생성
- PDF 본문 인덱싱, 청킹, 본문 근거 기반 질문답변
- 정기 자동 수집과 후속 자동화
- Windows 실행 파일 패키징

## 실행 방법

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python -m uvicorn app.main:app --reload
```

브라우저에서 `http://127.0.0.1:8000`을 열면 됩니다.

## 빠른 검증

프로젝트 루트에서 아래 명령으로 기본 검증을 한 번에 실행할 수 있습니다.

```powershell
.venv\Scripts\python tools\run_checks.py
```

검사 항목:

- Python 코드 컴파일 검사
- `app/static/app.js` 문법 검사
- FastAPI 주요 엔드포인트 스모크 테스트

## 파일 더블클릭 실행

Windows에서는 아래 파일로 바로 실행할 수 있습니다.

- `Launch Paper Radar.vbs`: 콘솔 없이 서버를 띄우고 브라우저를 엽니다.
- `Launch Paper Radar.cmd`: 콘솔 로그를 보면서 실행합니다.
- `Stop Paper Radar.cmd`: 백그라운드 서버를 종료합니다.

실행 시 자동 처리:

- `.env`가 없으면 `.env.example` 기준으로 생성
- 서버가 이미 실행 중이면 기존 서버 탭 열기
- `8000` 포트가 사용 중이면 다른 빈 포트로 자동 이동
- 서버 준비가 끝나면 브라우저 자동 열기

## 환경 변수

`.env.example`을 참고하세요.

- `OPENAI_API_KEY`: 있으면 OpenAI 요약, 임베딩, RAG 답변 사용
- `OPENAI_MODEL`: 요약과 답변 생성 모델
- `OPENAI_EMBEDDING_MODEL`: 기본값 `text-embedding-3-small`
- `OPENAI_EMBEDDING_DIMENSIONS`: 기본값 `1536`
- `REQUEST_TIMEOUT`: 일반 API 요청 타임아웃
- `PDF_REQUEST_TIMEOUT`: PDF 다운로드 타임아웃
- `DAYS_BACK`: 기본 검색/수집 기간
- `MAX_RESULTS_PER_SOURCE`: 소스당 기본 수집 수
- `AUTO_SYNC_ENABLED`: 정기 수집 사용 여부
- `AUTO_SYNC_INTERVAL_MINUTES`: 정기 수집 간격
- `AUTO_SYNC_RUN_ON_STARTUP`: 앱 시작 직후 자동 수집 여부
- `AUTO_REINDEX_AFTER_SYNC`: 동기화 후 논문 벡터 자동 갱신 여부
- `AUTO_SUMMARY_AFTER_SYNC`: 새 논문 자동 요약 여부
- `AUTO_SUMMARY_LIMIT`: 한 번에 자동 요약할 최대 논문 수
- `AUTO_FULLTEXT_AFTER_SYNC`: 새 논문 PDF 본문 자동 인덱싱 여부
- `AUTO_FULLTEXT_LIMIT`: 한 번에 자동 본문 인덱싱할 최대 논문 수
- `LOCAL_VECTOR_DIMENSIONS`: 로컬 해시 임베딩 차원 수
- `RAG_CHUNK_CHARS`: 본문 청크 최대 길이
- `RAG_CHUNK_OVERLAP_CHARS`: 청크 겹침 길이
- `RAG_TOP_K`: RAG 검색 시 사용할 상위 청크 수
- `SEMANTIC_SCHOLAR_API_KEY`: 선택 사항
- `OPENALEX_MAILTO`: 선택 사항

## 자동화 동작

- 앱 시작 시 스케줄러가 올라옵니다.
- UI에서 정기 수집 여부, 간격, 수집 기간, 소스당 수집 수를 저장할 수 있습니다.
- 새 논문 수집 후 아래 후속 작업을 자동으로 연결할 수 있습니다.
  - 논문 벡터 자동 갱신
  - 자동 요약
  - PDF 본문 자동 인덱싱
- 실행 이력은 `sync_runs` 테이블에 저장됩니다.

## 데이터 저장

- 논문 메타데이터: `papers`
- 논문 요약: `papers.summary`
- 논문 벡터: `paper_embeddings`
- 본문 인덱싱 상태: `paper_fulltexts`
- 본문 청크: `paper_chunks`
- 청크 임베딩: `paper_chunk_embeddings`
- 자동화 설정: `app_settings`
- 동기화 실행 이력: `sync_runs`

## 패키징

Windows 패키지를 다시 만들 때는 아래 명령을 사용합니다.

```powershell
.venv\Scripts\python build_windows_package.py
```

실행 파일 출력 위치:

- `dist\Paper Radar\Paper Radar.exe`

## 주의

- 기본 수집 대상은 메타데이터와 초록입니다.
- 본문 질문답변은 PDF가 있는 논문만 사용할 수 있습니다.
- OpenAI 키가 없어도 로컬 임베딩과 추출형 답변으로 동작합니다.
- 출판사 정책에 따라 PDF 원문 추출이 실패할 수 있습니다.
