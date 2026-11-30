import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from google import genai
from google.genai import types

KST = timezone(timedelta(hours=9))
DATA_PATH = Path("data.json")

INVESTORS = [
    {"rank": 1, "id": "druckenmiller", "nameKo": "스탠리 드러켄밀러", "nameEn": "Stanley Druckenmiller", "firm": "Duquesne Family Office", "strength": "유동성·금리·거시 전환"},
    {"rank": 2, "id": "marks", "nameKo": "하워드 막스", "nameEn": "Howard Marks", "firm": "Oaktree Capital", "strength": "시장 사이클(과열·공포)"},
    {"rank": 3, "id": "ptj", "nameKo": "폴 튜더 존스", "nameEn": "Paul Tudor Jones", "firm": "Tudor Investment", "strength": "거시 추세 전환"},
    {"rank": 4, "id": "tepper", "nameKo": "데이비드 테퍼", "nameEn": "David Tepper", "firm": "Appaloosa Management", "strength": "연준(Fed) 정책·바닥 포착"},
    {"rank": 5, "id": "buffett", "nameKo": "워런 버핏", "nameEn": "Warren Buffett", "firm": "Berkshire Hathaway", "strength": "밸류에이션 고점·현금 지표"},
]


def load_existing_data() -> dict:
    if DATA_PATH.exists():
        return json.loads(DATA_PATH.read_text(encoding="utf-8"))
    return {"lastUpdated": "", "investors": []}


def extract_json(text: str) -> dict:
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = match.group(1) if match else text.strip()
    return json.loads(raw)


def fetch_investor_view(client: genai.Client, investor: dict, today_str: str) -> dict:
    prompt = f"""
오늘은 {today_str}입니다.
투자 대가 {investor['nameEn']} ({investor['nameKo']}, {investor['firm']})의 가장 최근 시장 전망(인터뷰, 메모, 주주서한, 13F 공시 등)을 웹 검색으로 확인하세요.

반드시 실제 검색된 검증 정보만 사용하고, 추측하지 마세요.
아래 JSON 형식으로만 응답하세요 (코드 블록 외 불필요한 설명 금지):

```json
{{
  "stance": "bearish | neutral | bullish 중 하나",
  "stanceLabel": "약세·경고 | 중립·방어 | 선별적 강세 중 하나",
  "latestQuote": "핵심 발언 또는 포트폴리오 시그널을 한국어 1~2문장으로 요약",
  "quoteDate": "YYYY-MM-DD 형식의 실제 발언/공시 일자",
  "source": "출처 매체명 또는 문서명 (예: CNBC 인터뷰, Oaktree 메모, SEC 13F)",
  "sourceUrl": "확인된 기사 또는 원문 URL (없으면 빈 문자열)",
  "keywords": ["핵심키워드1", "핵심키워드2", "핵심키워드3"]
}}
```
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.1,
        ),
    )
    return extract_json(response.text)


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY 환경 변수가 설정되지 않았습니다.")

    client = genai.Client(api_key=api_key)
    now_kst = datetime.now(KST)
    today_str = now_kst.strftime("%Y-%m-%d")

    existing = load_existing_data()
    existing_map = {item["id"]: item for item in existing.get("investors", [])}

    updated_investors = []
    for inv in INVESTORS:
        prev_record = existing_map.get(inv["id"], {})
        try:
            fresh = fetch_investor_view(client, inv, today_str)

            previous_quote = prev_record.get("previousQuote")
            if (
                prev_record.get("quoteDate")
                and fresh.get("quoteDate")
                and fresh["quoteDate"] != prev_record["quoteDate"]
            ):
                previous_quote = {
                    "text": prev_record.get("latestQuote", ""),
                    "date": prev_record.get("quoteDate", ""),
                    "source": prev_record.get("source", ""),
                }

            updated_investors.append({
                **inv,
                **fresh,
                "previousQuote": previous_quote,
            })
            print(f"[OK] {inv['nameKo']} ({fresh.get('quoteDate')})")
        except Exception as e:
            print(f"[WARN] {inv['nameKo']} 업데이트 실패, 기존 데이터 유지: {e}")
            if prev_record:
                updated_investors.append(prev_record)

    if len(updated_investors) == len(INVESTORS):
        payload = {
            "lastUpdated": now_kst.strftime("%Y-%m-%d %H:%M KST"),
            "investors": updated_investors,
        }
        DATA_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("data.json 저장 완료")
    else:
        raise RuntimeError("일부 데이터 수집 누락으로 data.json 덮어쓰기를 중단했습니다.")


if __name__ == "__main__":
    main()
