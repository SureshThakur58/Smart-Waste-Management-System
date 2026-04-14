# Smart Waste Management System (Backend + AI Service)

This repository contains a production-ready backend (Node.js + Express + MongoDB) and an AI microservice (FastAPI) for a **Smart Waste Management System** built around **Digital Twin + Virtual Bin** concepts.

## Services

- **backend-api** (Node.js + Express)
  - Auth (JWT access + rotating refresh tokens)
  - Citizen: litter reports, bulky requests, wallet, invoices
  - Ops: approve/reject cases, assign tasks, generate & publish routes, DT aggregation, reward approvals, invoice generation
  - IoT ingest: telemetry -> BinTwinLatest
  - Evidence storage: proof upload to MinIO (S3-compatible) + presigned URLs
  - Background jobs via BullMQ (aggregation, SLA escalation, daily routes, monthly invoices)

- **backend-worker** (Node.js)
  - Runs BullMQ processors for background jobs

- **ai** (Python + FastAPI)
  - Virtual bin risk scoring (`/vb/risk`)
  - Telemetry anomaly detection (`/telemetry/anomalies`)
  - Simple ETA estimator (`/routing/eta`)

## Quick start (Docker)

1. Copy env:

```bash
cp .env.example .env
```

2. Start:

```bash
docker compose up --build
```

3. Seed demo data (creates demo users, zone, bins, virtual bin, vehicles):

```bash
docker compose exec backend-api npm run seed
```

4. Open:

- API: `http://localhost:8080/health`
- Swagger UI: `http://localhost:8080/docs`
- AI: `http://localhost:8001/health`
- MinIO Console: `http://localhost:9001` (login using `S3_ACCESS_KEY` / `S3_SECRET_KEY`)

## Demo users

After seed:

- `admin@demo.local` / `Admin1234`
- `supervisor@demo.local` / `Supervisor1234`
- `crew@demo.local` / `Crew1234`
- `citizen@demo.local` / `Citizen1234`

## Local dev (without Docker)

Backend:

```bash
cd backend
cp .env.example .env
npm install
npm run dev
```

AI service:

```bash
cd ai-service
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

## Notes

- **Google Maps Distance Matrix** is used when `GOOGLE_MAPS_API_KEY` is set and `GOOGLE_MAPS_USE_DISTANCE_MATRIX=true`. Otherwise the routing engine falls back to a Haversine distance heuristic.
- During development you can feed **dummy telemetry** using:
  - `POST /api/iot/telemetry` with `{ "binId": "BIN-DEMO-1", "fillPercent": 85, "batteryPercent": 70 }`

