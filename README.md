# DefenseQ MVP

방위사업청 입찰공고/입찰결과/계약정보/조달계획 API를 수집해 방산 품목 키워드와 유사한 조달 사례를 검색하고,
품질기획(CQE/QCG) 후보와 리스크 태그를 생성하는 MVP입니다.

## 실행

```bash
cd defenseq_mvp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# .env에 DAPA_SERVICE_KEY 입력

python src/00_check_dapa_apis.py
python src/run_pipeline.py --query "무인기 통신장비 RF 센서" --rows 100 --topk 10
streamlit run src/app.py
```
