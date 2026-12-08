.PHONY: install db-up migrate ingest train evaluate load api web test test-backend test-frontend e2e
install:
	cd backend && pip install -r requirements-dev.txt
	cd frontend && npm install
migrate:
	cd backend && alembic upgrade head
ingest:            ## make ingest ZIP=~/Downloads/ml-latest.zip
	cd backend && python -m cineverse_ml.cli ingest --zip $(ZIP)
train:
	cd backend && python -m cineverse_ml.cli train
evaluate:
	cd backend && python -m cineverse_ml.cli evaluate --models popularity,content,semantic,item_cf,user_cf,als,hybrid,hybrid_no_mmr,ncf
load:
	cd backend && python -m scripts.load_catalog
api:
	cd backend && uvicorn app.main:app --reload --port 8000
web:
	cd frontend && npm run dev
test: test-backend test-frontend
test-backend:
	cd backend && python -m pytest -q
test-frontend:
	cd frontend && npx vitest run
e2e:
	cd frontend && npx playwright test
