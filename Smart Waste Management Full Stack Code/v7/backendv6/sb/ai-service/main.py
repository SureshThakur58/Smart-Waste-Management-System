from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

import math
import re


try:
    from ortools.constraint_solver import routing_enums_pb2, pywrapcp  # type: ignore

    ORTOOLS_AVAILABLE = True
except Exception:
    ORTOOLS_AVAILABLE = False


app = FastAPI(title="Smart Waste AI Service", version="1.0.0")


class Health(BaseModel):
    status: str = "ok"


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health()



# ----------------------------
# News -> Event triage (stub)
# ----------------------------

class EventTriageRequest(BaseModel):
    title: str
    description: Optional[str] = None
    content: Optional[str] = None
    url: Optional[str] = None
    publishedAt: Optional[datetime] = None
    now: Optional[datetime] = None
    defaultDurationMinutes: int = Field(180, ge=15, le=24*60)


class EventTriageResponse(BaseModel):
    relevant: bool
    confidence: float = Field(..., ge=0, le=1)
    eventType: Literal["GENERAL", "MATCH", "CONCERT", "FESTIVAL", "RALLY", "STRIKE"]
    locationQuery: Optional[str] = None
    startAt: Optional[datetime] = None
    endAt: Optional[datetime] = None
    expectedWasteMultiplier: float = Field(0.3, ge=0, le=3)
    reasons: List[str] = []
    extractedLocations: List[str] = []


def _contains_any(text: str, terms: List[str]) -> bool:
    t = text.lower()
    return any(term in t for term in terms)


def _extract_location_candidates(text: str) -> List[str]:
    # Simple location extraction from common patterns: "at <place>", "in <place>", "near <place>"
    candidates: List[str] = []
    # Keep matches short to reduce false positives
    pat = re.compile(r"\b(?:at|in|near|around)\s+([A-Z][A-Za-z0-9&.'\- ]{2,80})(?:\.|,|\b)")
    for m in pat.finditer(text):
        cand = m.group(1).strip()
        if len(cand) < 3:
            continue
        candidates.append(cand)

    # Hard-bias known KTM valley anchor places if explicitly mentioned
    anchors = [
        "Tudikhel", "Ratnapark", "Basantapur", "Durbar Square", "Pashupatinath", "Bouddha",
        "Boudha", "Thamel", "Kirtipur", "Patan", "Lagankhel", "Jawalakhel", "Bhaktapur",
        "Suryabinayak", "Chabahil", "Baneshwor", "Koteshwor", "Kalanki", "Balaju",
        "Chandragiri", "TU Cricket Stadium", "Dasharath Stadium",
    ]
    for a in anchors:
        if a.lower() in text.lower():
            candidates.append(a)

    # De-dup (case-insensitive)
    out = []
    seen = set()
    for c in candidates:
        k = c.lower()
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out[:8]


def _event_type_and_score(text: str) -> tuple[str, float, List[str]]:
    t = text.lower()
    reasons: List[str] = []

    # Positive keywords (crowd-generating)
    kw = {
        "concert": ("CONCERT", 1.0),
        "festival": ("FESTIVAL", 1.0),
        "jatra": ("FESTIVAL", 1.0),
        "mahotsav": ("FESTIVAL", 1.0),
        "match": ("MATCH", 0.9),
        "cricket": ("MATCH", 0.9),
        "football": ("MATCH", 0.8),
        "stadium": ("MATCH", 0.7),
        "rally": ("RALLY", 0.9),
        "protest": ("RALLY", 0.7),
        "procession": ("RALLY", 0.7),
        "parade": ("RALLY", 0.7),
        "bandh": ("STRIKE", 0.9),
        "strike": ("STRIKE", 0.8),
    }

    score = 0.0
    best_type = "GENERAL"
    for k, (typ, w) in kw.items():
        if k in t:
            score += w
            reasons.append(f"keyword:{k}")
            if w > 0.9:
                best_type = typ

    # Negative keywords (likely not a crowd/event requiring cleanup)
    neg = ["bill", "parliament", "cabinet", "policy", "statement", "appointment", "budget", "passes", "na passes"]
    for n in neg:
        if n in t:
            score -= 0.6
            reasons.append(f"negative:{n}")

    # Crowd size hints
    if any(x in t for x in ["thousand", "crowd", "massive", "packed", "large gathering"]):
        score += 0.4
        reasons.append("crowd_hint")

    # Normalize score to [0,1]
    conf = max(0.0, min(1.0, score / 2.0))
    # If we didn't find a very strong type, pick the most plausible by keywords
    if best_type == "GENERAL":
        if "match" in t or "cricket" in t or "football" in t:
            best_type = "MATCH"
        elif "concert" in t:
            best_type = "CONCERT"
        elif "festival" in t or "jatra" in t or "mahotsav" in t:
            best_type = "FESTIVAL"
        elif "rally" in t or "protest" in t or "procession" in t:
            best_type = "RALLY"
        elif "bandh" in t or "strike" in t:
            best_type = "STRIKE"

    return best_type, conf, reasons


def _waste_multiplier(event_type: str, confidence: float, text: str) -> float:
    base = 0.3
    t = text.lower()
    bump = 0.0
    if event_type in ("CONCERT", "FESTIVAL"):
        bump += 0.25
    elif event_type == "MATCH":
        bump += 0.2
    elif event_type in ("RALLY", "STRIKE"):
        bump += 0.15

    if any(x in t for x in ["thousand", "tens of thousands", "massive", "packed"]):
        bump += 0.2
    if any(x in t for x in ["cleanup", "trash", "waste", "garbage", "litter"]):
        bump += 0.1

    # Confidence gates the bump to avoid overreacting to weak extraction
    m = base + bump * max(0.4, confidence)
    return max(0.0, min(3.0, round(m, 2)))


@app.post("/news/triage-event", response_model=EventTriageResponse)
def triage_event(req: EventTriageRequest) -> EventTriageResponse:
    import re

    text = " ".join([x for x in [req.title, req.description or "", req.content or ""] if x]).strip()
    text_l = text.lower()

    # Locality hints (Kathmandu Valley)
    valley_terms = [
        "kathmandu", "lalitpur", "bhaktapur", "kirtipur", "patan", "bhaktapur durbar",
        "thamel", "ratnapark", "tudikhel", "basantapur", "boudha", "bouddha", "pashupati",
        "koteshwor", "baneshwor", "kalanki", "balaju", "jawalakhel", "lagankhel",
        "bagbazar", "new road", "durbar square",
    ]
    local_hit = _contains_any(text, valley_terms) or "nepal" in text_l

    # Reject obvious non-local sports headlines unless Nepal/KTM is mentioned
    nonlocal_terms = ["usa", "japan", "england", "australia", "pakistan", "india", "europe", "africa"]
    if not local_hit and _contains_any(text, nonlocal_terms):
        return EventTriageResponse(
            relevant=False,
            confidence=0.85,
            eventType="GENERAL",
            locationQuery=None,
            expectedWasteMultiplier=0.0,
            reasons=["nonlocal_content"],
            extractedLocations=[],
        )

    event_type, conf, reasons = _event_type_and_score(text)

    locations = _extract_location_candidates(text)
    # If we have local hints, accept; else require a strong event signal
    loc_query = None
    if locations:
        # Prefer the first anchor-like candidate
        loc_query = locations[0]
        reasons.append("location_extracted")
    elif local_hit:
        # Sometimes news titles omit exact place; allow admin review
        reasons.append("local_but_no_location")

    # Decide relevance: local + crowd score or strong event score + location
    relevant = (local_hit and conf >= 0.35) or (conf >= 0.55 and loc_query is not None)

    # Confidence boost if we have both location + local hit
    final_conf = conf
    if local_hit:
        final_conf = min(1.0, final_conf + 0.15)
    if loc_query:
        final_conf = min(1.0, final_conf + 0.1)

    # Waste multiplier estimation
    mult = _waste_multiplier(event_type, final_conf, text)

    # NOTE: start/end extraction is intentionally left to the backend heuristics in this stub.
    return EventTriageResponse(
        relevant=relevant,
        confidence=round(final_conf, 3),
        eventType=event_type,
        locationQuery=loc_query,
        expectedWasteMultiplier=mult,
        reasons=reasons,
        extractedLocations=locations,
    )


# ----------------------------
# Virtual Bin Risk
# ----------------------------

class VirtualBinFeatures(BaseModel):
    vbId: Optional[str] = None
    binsCount: int = Field(..., ge=0)
    avgFill: float = Field(..., ge=0, le=100)
    maxFill: float = Field(..., ge=0, le=100)
    pctOver80: float = Field(..., ge=0, le=1)
    pctOver95: float = Field(..., ge=0, le=1)
    offlinePct: float = Field(..., ge=0, le=1)
    # Optional recent history (latest first)
    historyAvgFill: Optional[List[float]] = None


class VirtualBinRiskResponse(BaseModel):
    riskScore: int = Field(..., ge=0, le=100)
    level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommendedAction: str


def _risk_score(f: VirtualBinFeatures) -> int:
    # Heuristic risk model (replace with ML later)
    # Emphasize: >95%, >80%, offline, average fill
    score = 0.0
    score += (f.pctOver95 * 60.0)
    score += (f.pctOver80 * 25.0)
    score += (f.offlinePct * 20.0)
    score += (f.avgFill / 100.0) * 10.0
    score += (f.maxFill / 100.0) * 10.0

    # Trend boost: if last 3 avg fills are increasing
    if f.historyAvgFill and len(f.historyAvgFill) >= 3:
        h = f.historyAvgFill[:3]
        if h[0] > h[1] > h[2]:
            score += 5.0

    return max(0, min(100, int(round(score))))


@app.post("/vb/risk", response_model=VirtualBinRiskResponse)
def virtual_bin_risk(features: VirtualBinFeatures) -> VirtualBinRiskResponse:
    score = _risk_score(features)
    if score >= 90:
        level = "CRITICAL"
        action = "Dispatch truck now; prioritize bins >95% and check offline sensors."
    elif score >= 75:
        level = "HIGH"
        action = "Schedule pickup within 2-4 hours; reroute nearby vehicle if possible."
    elif score >= 45:
        level = "MEDIUM"
        action = "Monitor and plan pickup in next shift; validate sensors for anomalies."
    else:
        level = "LOW"
        action = "No action required; continue monitoring."
    return VirtualBinRiskResponse(riskScore=score, level=level, recommendedAction=action)





# ----------------------------
# Virtual Bin Forecast Advice
# ----------------------------

class VirtualBinForecastFeatures(BaseModel):
    vbId: Optional[str] = None
    binsCount: int = Field(..., ge=0)
    avgFill: float = Field(..., ge=0, le=100)
    maxFill: float = Field(..., ge=0, le=100)

    pctOver95Now: float = Field(0.0, ge=0, le=1)
    offlinePct: float = Field(0.0, ge=0, le=1)

    avgFillRatePerHour: float = Field(0.0, ge=0, le=100)
    predictedPctOver95At1h: float = Field(0.0, ge=0, le=1)
    predictedPctOver95At2h: float = Field(0.0, ge=0, le=1)

    earliestOverflowMinutes: Optional[int] = Field(None, ge=0)


class VirtualBinForecastAdvice(BaseModel):
    forecastRiskScore: int = Field(..., ge=0, le=100)
    level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommendedAction: str
    recommendedDispatchInMinutes: Optional[int] = None
    explanation: str


def _forecast_risk_score(f: VirtualBinForecastFeatures) -> int:
    # Heuristic (kept simple + deterministic; replace with ML later)
    score = 0.0
    score += f.pctOver95Now * 70.0
    score += f.predictedPctOver95At2h * 25.0
    score += f.offlinePct * 15.0
    score += (f.avgFill / 100.0) * 10.0
    score += (min(f.avgFillRatePerHour, 40.0) / 40.0) * 10.0
    score += (f.maxFill / 100.0) * 5.0
    return max(0, min(100, int(round(score))))


@app.post("/vb/forecast", response_model=VirtualBinForecastAdvice)
def virtual_bin_forecast_advice(features: VirtualBinForecastFeatures) -> VirtualBinForecastAdvice:
    score = _forecast_risk_score(features)

    if score >= 90:
        level = "CRITICAL"
    elif score >= 75:
        level = "HIGH"
    elif score >= 45:
        level = "MEDIUM"
    else:
        level = "LOW"

    # Dispatch timing suggestion
    dispatch_in: Optional[int] = None
    if features.earliestOverflowMinutes is not None:
        if features.earliestOverflowMinutes <= 60:
            dispatch_in = 0
        elif features.earliestOverflowMinutes <= 120:
            dispatch_in = 20
        elif features.earliestOverflowMinutes <= 240:
            dispatch_in = 60
        else:
            dispatch_in = 180

    if level == "CRITICAL":
        action = "Dispatch immediately; lock a pickup slot before predicted overflow."
    elif level == "HIGH":
        action = "Schedule pickup within the next 1-2 hours; prefer nearest available truck."
    elif level == "MEDIUM":
        action = "Plan pickup in the next shift and monitor trend; confirm sensors if offlinePct is high."
    else:
        action = "No dispatch required; continue monitoring."

    expl = (
        f"risk={score} nowOver95={features.pctOver95Now:.2f} "
        f"predOver95_2h={features.predictedPctOver95At2h:.2f} "
        f"rate={features.avgFillRatePerHour:.1f}%/h offline={features.offlinePct:.2f}"
    )

    return VirtualBinForecastAdvice(
        forecastRiskScore=score,
        level=level,
        recommendedAction=action,
        recommendedDispatchInMinutes=dispatch_in,
        explanation=expl,
    )


# ----------------------------
# Telemetry Anomaly Detection
# ----------------------------

class TelemetryPoint(BaseModel):
    ts: datetime
    fillPercent: float = Field(..., ge=0, le=100)
    batteryPercent: Optional[float] = Field(None, ge=0, le=100)


class Anomaly(BaseModel):
    ts: datetime
    kind: str
    detail: str


class AnomalyRequest(BaseModel):
    binId: Optional[str] = None
    points: List[TelemetryPoint]
    expectedIntervalMinutes: int = Field(10, ge=1, le=1440)


class AnomalyResponse(BaseModel):
    anomalies: List[Anomaly]


@app.post("/telemetry/anomalies", response_model=AnomalyResponse)
def detect_anomalies(req: AnomalyRequest) -> AnomalyResponse:
    pts = sorted(req.points, key=lambda p: p.ts)
    anomalies: List[Anomaly] = []
    if len(pts) < 2:
        return AnomalyResponse(anomalies=[])

    jump_threshold = 35.0
    gap_threshold = req.expectedIntervalMinutes * 3

    for i in range(1, len(pts)):
        prev, cur = pts[i - 1], pts[i]
        # sudden jumps
        if abs(cur.fillPercent - prev.fillPercent) >= jump_threshold:
            anomalies.append(
                Anomaly(
                    ts=cur.ts,
                    kind="SUDDEN_JUMP",
                    detail=f"Fill changed {prev.fillPercent:.0f}% -> {cur.fillPercent:.0f}%",
                )
            )
        # gaps
        delta_min = (cur.ts - prev.ts).total_seconds() / 60.0
        if delta_min >= gap_threshold:
            anomalies.append(
                Anomaly(
                    ts=cur.ts,
                    kind="MISSING_DATA",
                    detail=f"Gap of {delta_min:.0f} minutes",
                )
            )
        # low battery
        if cur.batteryPercent is not None and cur.batteryPercent < 20:
            anomalies.append(
                Anomaly(
                    ts=cur.ts,
                    kind="LOW_BATTERY",
                    detail=f"Battery {cur.batteryPercent:.0f}%",
                )
            )

    return AnomalyResponse(anomalies=anomalies)


# ----------------------------
# Simple ETA Estimator
# ----------------------------

class EtaRequest(BaseModel):
    distanceKm: float = Field(..., gt=0)
    vehicleType: Literal["TRUCK", "SCOOTER"] = "TRUCK"


class EtaResponse(BaseModel):
    etaMinutes: int = Field(..., ge=1)


@app.post("/routing/eta", response_model=EtaResponse)
def eta(req: EtaRequest) -> EtaResponse:
    # Urban averages (tune for your city)
    speed_kmh = 22.0 if req.vehicleType == "TRUCK" else 16.0
    minutes = int(max(1, round((req.distanceKm / speed_kmh) * 60.0)))
    return EtaResponse(etaMinutes=minutes)




# ----------------------------
# Route Re-Optimization (VRP/TSP with soft deadlines)
# ----------------------------


class GeoPoint(BaseModel):
    lng: float
    lat: float


class ReoptStop(BaseModel):
    stopId: str
    lng: float
    lat: float
    serveBy: Optional[datetime] = None
    serviceMinutes: int = Field(3, ge=0, le=120)
    priority: int = Field(1, ge=1, le=5)


class ReoptimizeRequest(BaseModel):
    vehicleType: Literal["TRUCK", "SCOOTER"] = "TRUCK"
    start: GeoPoint
    now: Optional[datetime] = None
    stops: List[ReoptStop]
    horizonMinutes: int = Field(12 * 60, ge=30, le=48 * 60)
    timeLimitSeconds: int = Field(2, ge=1, le=10)
    speedKmh: Optional[float] = Field(None, ge=5, le=80)


class ReoptimizeResponse(BaseModel):
    orderedStopIds: List[str]
    etaMinutesByStopId: dict
    totalDistanceKm: float
    totalDurationMin: int
    solver: Literal["ortools", "heuristic"]
    notes: str = ""


def _haversine_km(a_lng: float, a_lat: float, b_lng: float, b_lat: float) -> float:
    # Earth radius (km)
    r = 6371.0
    lat1 = math.radians(a_lat)
    lat2 = math.radians(b_lat)
    dlat = lat2 - lat1
    dlng = math.radians(b_lng - a_lng)
    s = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(s)))


def _speed_kmh(vehicle_type: str) -> float:
    # Tune for your city
    return 22.0 if vehicle_type == "TRUCK" else 16.0


def _heuristic_order(now: datetime, start: GeoPoint, stops: List[ReoptStop], speed_kmh: float) -> ReoptimizeResponse:
    remaining = stops[:]

    # Primary: earliest serveBy (None last), secondary: nearest neighbor
    def serve_key(s: ReoptStop):
        return (s.serveBy is None, s.serveBy or datetime.max)

    remaining.sort(key=serve_key)

    ordered: List[ReoptStop] = []
    cur_lng, cur_lat = start.lng, start.lat
    cur_min = 0
    eta_by: dict = {}
    total_km = 0.0

    while remaining:
        # pick the best among a small window of the most urgent items
        window = remaining[: min(len(remaining), 10)]
        best_i = 0
        best_score = float("inf")
        for i, s in enumerate(window):
            km = _haversine_km(cur_lng, cur_lat, s.lng, s.lat)
            travel_min = max(1, int(round((km / speed_kmh) * 60.0)))
            arrive = cur_min + travel_min
            deadline_pen = 0
            if s.serveBy is not None:
                dl_min = int(round((s.serveBy - now).total_seconds() / 60.0))
                late = max(0, arrive - max(0, dl_min))
                deadline_pen = late * (30 * s.priority)
            score = arrive + deadline_pen
            if score < best_score:
                best_score = score
                best_i = i

        s = window[best_i]
        # remove from remaining
        remaining.remove(s)

        km = _haversine_km(cur_lng, cur_lat, s.lng, s.lat)
        travel_min = max(1, int(round((km / speed_kmh) * 60.0)))
        total_km += km
        cur_min += travel_min + int(s.serviceMinutes)
        eta_by[s.stopId] = int(cur_min)
        ordered.append(s)
        cur_lng, cur_lat = s.lng, s.lat

    return ReoptimizeResponse(
        orderedStopIds=[s.stopId for s in ordered],
        etaMinutesByStopId=eta_by,
        totalDistanceKm=float(round(total_km, 3)),
        totalDurationMin=int(cur_min),
        solver="heuristic",
        notes="heuristic fallback",
    )


@app.post("/routing/reoptimize", response_model=ReoptimizeResponse)
def reoptimize(req: ReoptimizeRequest) -> ReoptimizeResponse:
    now = req.now or datetime.utcnow()
    speed = float(req.speedKmh or _speed_kmh(req.vehicleType))

    if not req.stops:
        return ReoptimizeResponse(
            orderedStopIds=[],
            etaMinutesByStopId={},
            totalDistanceKm=0.0,
            totalDurationMin=0,
            solver="heuristic",
            notes="no stops",
        )

    if not ORTOOLS_AVAILABLE:
        return _heuristic_order(now, req.start, req.stops, speed)

    # Node 0 = start, nodes 1..N = stops
    nodes = [(req.start.lng, req.start.lat)] + [(s.lng, s.lat) for s in req.stops]
    n = len(nodes)

    # Precompute travel time matrix (minutes)
    travel_min = [[0] * n for _ in range(n)]
    dist_km = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            km = _haversine_km(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1])
            dist_km[i][j] = km
            travel_min[i][j] = max(1, int(round((km / speed) * 60.0)))

    # OR-Tools routing
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    service_minutes = [0] + [int(s.serviceMinutes) for s in req.stops]

    def transit_callback(from_index: int, to_index: int) -> int:
        i = manager.IndexToNode(from_index)
        j = manager.IndexToNode(to_index)
        return int(travel_min[i][j] + service_minutes[j])

    transit_cb_idx = routing.RegisterTransitCallback(transit_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    # Time dimension
    routing.AddDimension(
        transit_cb_idx,
        0,  # slack
        int(req.horizonMinutes),
        True,  # start cumul = 0
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    # Soft deadlines: penalize being late
    # penalty per minute is scaled by priority
    for stop_idx, s in enumerate(req.stops, start=1):
        idx = manager.NodeToIndex(stop_idx)
        # Keep range within horizon
        time_dim.CumulVar(idx).SetRange(0, int(req.horizonMinutes))
        if s.serveBy is not None:
            dl = int(round((s.serveBy - now).total_seconds() / 60.0))
            dl = max(0, min(int(req.horizonMinutes), dl))
            penalty_per_min = 30 * int(s.priority)
            # Soft upper bound (late penalty)
            time_dim.SetCumulVarSoftUpperBound(idx, dl, penalty_per_min)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.FromSeconds(int(req.timeLimitSeconds))

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        return _heuristic_order(now, req.start, req.stops, speed)

    ordered_ids: List[str] = []
    eta_by: dict = {}
    total_km = 0.0

    index = routing.Start(0)
    prev_node = 0
    while not routing.IsEnd(index):
        next_index = solution.Value(routing.NextVar(index))
        node = manager.IndexToNode(next_index)
        if node == 0:
            break
        # node in 1..N
        s = req.stops[node - 1]
        ordered_ids.append(s.stopId)
        eta_min = int(solution.Value(time_dim.CumulVar(next_index)))
        eta_by[s.stopId] = eta_min
        total_km += float(dist_km[prev_node][node])
        prev_node = node
        index = next_index

    total_duration = int(solution.Value(time_dim.CumulVar(index)))

    return ReoptimizeResponse(
        orderedStopIds=ordered_ids,
        etaMinutesByStopId=eta_by,
        totalDistanceKm=float(round(total_km, 3)),
        totalDurationMin=total_duration,
        solver="ortools",
        notes="soft deadlines via Time dimension",
    )
















# from __future__ import annotations

# from datetime import datetime
# from typing import List, Optional, Literal

# from fastapi import FastAPI
# from pydantic import BaseModel, Field

# import math


# try:
#     from ortools.constraint_solver import routing_enums_pb2, pywrapcp  # type: ignore

#     ORTOOLS_AVAILABLE = True
# except Exception:
#     ORTOOLS_AVAILABLE = False


# app = FastAPI(title="Smart Waste AI Service", version="1.0.0")


# class Health(BaseModel):
#     status: str = "ok"


# @app.get("/health", response_model=Health)
# def health() -> Health:
#     return Health()


# # ----------------------------
# # Virtual Bin Risk
# # ----------------------------

# class VirtualBinFeatures(BaseModel):
#     vbId: Optional[str] = None
#     binsCount: int = Field(..., ge=0)
#     avgFill: float = Field(..., ge=0, le=100)
#     maxFill: float = Field(..., ge=0, le=100)
#     pctOver80: float = Field(..., ge=0, le=1)
#     pctOver95: float = Field(..., ge=0, le=1)
#     offlinePct: float = Field(..., ge=0, le=1)
#     # Optional recent history (latest first)
#     historyAvgFill: Optional[List[float]] = None


# class VirtualBinRiskResponse(BaseModel):
#     riskScore: int = Field(..., ge=0, le=100)
#     level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
#     recommendedAction: str


# def _risk_score(f: VirtualBinFeatures) -> int:
#     # Heuristic risk model (replace with ML later)
#     # Emphasize: >95%, >80%, offline, average fill
#     score = 0.0
#     score += (f.pctOver95 * 60.0)
#     score += (f.pctOver80 * 25.0)
#     score += (f.offlinePct * 20.0)
#     score += (f.avgFill / 100.0) * 10.0
#     score += (f.maxFill / 100.0) * 10.0

#     # Trend boost: if last 3 avg fills are increasing
#     if f.historyAvgFill and len(f.historyAvgFill) >= 3:
#         h = f.historyAvgFill[:3]
#         if h[0] > h[1] > h[2]:
#             score += 5.0

#     return max(0, min(100, int(round(score))))


# @app.post("/vb/risk", response_model=VirtualBinRiskResponse)
# def virtual_bin_risk(features: VirtualBinFeatures) -> VirtualBinRiskResponse:
#     score = _risk_score(features)
#     if score >= 90:
#         level = "CRITICAL"
#         action = "Dispatch truck now; prioritize bins >95% and check offline sensors."
#     elif score >= 75:
#         level = "HIGH"
#         action = "Schedule pickup within 2-4 hours; reroute nearby vehicle if possible."
#     elif score >= 45:
#         level = "MEDIUM"
#         action = "Monitor and plan pickup in next shift; validate sensors for anomalies."
#     else:
#         level = "LOW"
#         action = "No action required; continue monitoring."
#     return VirtualBinRiskResponse(riskScore=score, level=level, recommendedAction=action)





# # ----------------------------
# # Virtual Bin Forecast Advice
# # ----------------------------

# class VirtualBinForecastFeatures(BaseModel):
#     vbId: Optional[str] = None
#     binsCount: int = Field(..., ge=0)
#     avgFill: float = Field(..., ge=0, le=100)
#     maxFill: float = Field(..., ge=0, le=100)

#     pctOver95Now: float = Field(0.0, ge=0, le=1)
#     offlinePct: float = Field(0.0, ge=0, le=1)

#     avgFillRatePerHour: float = Field(0.0, ge=0, le=100)
#     predictedPctOver95At1h: float = Field(0.0, ge=0, le=1)
#     predictedPctOver95At2h: float = Field(0.0, ge=0, le=1)

#     earliestOverflowMinutes: Optional[int] = Field(None, ge=0)


# class VirtualBinForecastAdvice(BaseModel):
#     forecastRiskScore: int = Field(..., ge=0, le=100)
#     level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
#     recommendedAction: str
#     recommendedDispatchInMinutes: Optional[int] = None
#     explanation: str


# def _forecast_risk_score(f: VirtualBinForecastFeatures) -> int:
#     # Heuristic (kept simple + deterministic; replace with ML later)
#     score = 0.0
#     score += f.pctOver95Now * 70.0
#     score += f.predictedPctOver95At2h * 25.0
#     score += f.offlinePct * 15.0
#     score += (f.avgFill / 100.0) * 10.0
#     score += (min(f.avgFillRatePerHour, 40.0) / 40.0) * 10.0
#     score += (f.maxFill / 100.0) * 5.0
#     return max(0, min(100, int(round(score))))


# @app.post("/vb/forecast", response_model=VirtualBinForecastAdvice)
# def virtual_bin_forecast_advice(features: VirtualBinForecastFeatures) -> VirtualBinForecastAdvice:
#     score = _forecast_risk_score(features)

#     if score >= 90:
#         level = "CRITICAL"
#     elif score >= 75:
#         level = "HIGH"
#     elif score >= 45:
#         level = "MEDIUM"
#     else:
#         level = "LOW"

#     # Dispatch timing suggestion
#     dispatch_in: Optional[int] = None
#     if features.earliestOverflowMinutes is not None:
#         if features.earliestOverflowMinutes <= 60:
#             dispatch_in = 0
#         elif features.earliestOverflowMinutes <= 120:
#             dispatch_in = 20
#         elif features.earliestOverflowMinutes <= 240:
#             dispatch_in = 60
#         else:
#             dispatch_in = 180

#     if level == "CRITICAL":
#         action = "Dispatch immediately; lock a pickup slot before predicted overflow."
#     elif level == "HIGH":
#         action = "Schedule pickup within the next 1-2 hours; prefer nearest available truck."
#     elif level == "MEDIUM":
#         action = "Plan pickup in the next shift and monitor trend; confirm sensors if offlinePct is high."
#     else:
#         action = "No dispatch required; continue monitoring."

#     expl = (
#         f"risk={score} nowOver95={features.pctOver95Now:.2f} "
#         f"predOver95_2h={features.predictedPctOver95At2h:.2f} "
#         f"rate={features.avgFillRatePerHour:.1f}%/h offline={features.offlinePct:.2f}"
#     )

#     return VirtualBinForecastAdvice(
#         forecastRiskScore=score,
#         level=level,
#         recommendedAction=action,
#         recommendedDispatchInMinutes=dispatch_in,
#         explanation=expl,
#     )


# # ----------------------------
# # Telemetry Anomaly Detection
# # ----------------------------

# class TelemetryPoint(BaseModel):
#     ts: datetime
#     fillPercent: float = Field(..., ge=0, le=100)
#     batteryPercent: Optional[float] = Field(None, ge=0, le=100)


# class Anomaly(BaseModel):
#     ts: datetime
#     kind: str
#     detail: str


# class AnomalyRequest(BaseModel):
#     binId: Optional[str] = None
#     points: List[TelemetryPoint]
#     expectedIntervalMinutes: int = Field(10, ge=1, le=1440)


# class AnomalyResponse(BaseModel):
#     anomalies: List[Anomaly]


# @app.post("/telemetry/anomalies", response_model=AnomalyResponse)
# def detect_anomalies(req: AnomalyRequest) -> AnomalyResponse:
#     pts = sorted(req.points, key=lambda p: p.ts)
#     anomalies: List[Anomaly] = []
#     if len(pts) < 2:
#         return AnomalyResponse(anomalies=[])

#     jump_threshold = 35.0
#     gap_threshold = req.expectedIntervalMinutes * 3

#     for i in range(1, len(pts)):
#         prev, cur = pts[i - 1], pts[i]
#         # sudden jumps
#         if abs(cur.fillPercent - prev.fillPercent) >= jump_threshold:
#             anomalies.append(
#                 Anomaly(
#                     ts=cur.ts,
#                     kind="SUDDEN_JUMP",
#                     detail=f"Fill changed {prev.fillPercent:.0f}% -> {cur.fillPercent:.0f}%",
#                 )
#             )
#         # gaps
#         delta_min = (cur.ts - prev.ts).total_seconds() / 60.0
#         if delta_min >= gap_threshold:
#             anomalies.append(
#                 Anomaly(
#                     ts=cur.ts,
#                     kind="MISSING_DATA",
#                     detail=f"Gap of {delta_min:.0f} minutes",
#                 )
#             )
#         # low battery
#         if cur.batteryPercent is not None and cur.batteryPercent < 20:
#             anomalies.append(
#                 Anomaly(
#                     ts=cur.ts,
#                     kind="LOW_BATTERY",
#                     detail=f"Battery {cur.batteryPercent:.0f}%",
#                 )
#             )

#     return AnomalyResponse(anomalies=anomalies)


# # ----------------------------
# # Simple ETA Estimator
# # ----------------------------

# class EtaRequest(BaseModel):
#     distanceKm: float = Field(..., gt=0)
#     vehicleType: Literal["TRUCK", "SCOOTER"] = "TRUCK"


# class EtaResponse(BaseModel):
#     etaMinutes: int = Field(..., ge=1)


# @app.post("/routing/eta", response_model=EtaResponse)
# def eta(req: EtaRequest) -> EtaResponse:
#     # Urban averages (tune for your city)
#     speed_kmh = 22.0 if req.vehicleType == "TRUCK" else 16.0
#     minutes = int(max(1, round((req.distanceKm / speed_kmh) * 60.0)))
#     return EtaResponse(etaMinutes=minutes)




# # ----------------------------
# # Route Re-Optimization (VRP/TSP with soft deadlines)
# # ----------------------------


# class GeoPoint(BaseModel):
#     lng: float
#     lat: float


# class ReoptStop(BaseModel):
#     stopId: str
#     lng: float
#     lat: float
#     serveBy: Optional[datetime] = None
#     serviceMinutes: int = Field(3, ge=0, le=120)
#     priority: int = Field(1, ge=1, le=5)


# class ReoptimizeRequest(BaseModel):
#     vehicleType: Literal["TRUCK", "SCOOTER"] = "TRUCK"
#     start: GeoPoint
#     now: Optional[datetime] = None
#     stops: List[ReoptStop]
#     horizonMinutes: int = Field(12 * 60, ge=30, le=48 * 60)
#     timeLimitSeconds: int = Field(2, ge=1, le=10)
#     speedKmh: Optional[float] = Field(None, ge=5, le=80)


# class ReoptimizeResponse(BaseModel):
#     orderedStopIds: List[str]
#     etaMinutesByStopId: dict
#     totalDistanceKm: float
#     totalDurationMin: int
#     solver: Literal["ortools", "heuristic"]
#     notes: str = ""


# def _haversine_km(a_lng: float, a_lat: float, b_lng: float, b_lat: float) -> float:
#     # Earth radius (km)
#     r = 6371.0
#     lat1 = math.radians(a_lat)
#     lat2 = math.radians(b_lat)
#     dlat = lat2 - lat1
#     dlng = math.radians(b_lng - a_lng)
#     s = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2.0) ** 2
#     return 2.0 * r * math.asin(min(1.0, math.sqrt(s)))


# def _speed_kmh(vehicle_type: str) -> float:
#     # Tune for your city
#     return 22.0 if vehicle_type == "TRUCK" else 16.0


# def _heuristic_order(now: datetime, start: GeoPoint, stops: List[ReoptStop], speed_kmh: float) -> ReoptimizeResponse:
#     remaining = stops[:]

#     # Primary: earliest serveBy (None last), secondary: nearest neighbor
#     def serve_key(s: ReoptStop):
#         return (s.serveBy is None, s.serveBy or datetime.max)

#     remaining.sort(key=serve_key)

#     ordered: List[ReoptStop] = []
#     cur_lng, cur_lat = start.lng, start.lat
#     cur_min = 0
#     eta_by: dict = {}
#     total_km = 0.0

#     while remaining:
#         # pick the best among a small window of the most urgent items
#         window = remaining[: min(len(remaining), 10)]
#         best_i = 0
#         best_score = float("inf")
#         for i, s in enumerate(window):
#             km = _haversine_km(cur_lng, cur_lat, s.lng, s.lat)
#             travel_min = max(1, int(round((km / speed_kmh) * 60.0)))
#             arrive = cur_min + travel_min
#             deadline_pen = 0
#             if s.serveBy is not None:
#                 dl_min = int(round((s.serveBy - now).total_seconds() / 60.0))
#                 late = max(0, arrive - max(0, dl_min))
#                 deadline_pen = late * (30 * s.priority)
#             score = arrive + deadline_pen
#             if score < best_score:
#                 best_score = score
#                 best_i = i

#         s = window[best_i]
#         # remove from remaining
#         remaining.remove(s)

#         km = _haversine_km(cur_lng, cur_lat, s.lng, s.lat)
#         travel_min = max(1, int(round((km / speed_kmh) * 60.0)))
#         total_km += km
#         cur_min += travel_min + int(s.serviceMinutes)
#         eta_by[s.stopId] = int(cur_min)
#         ordered.append(s)
#         cur_lng, cur_lat = s.lng, s.lat

#     return ReoptimizeResponse(
#         orderedStopIds=[s.stopId for s in ordered],
#         etaMinutesByStopId=eta_by,
#         totalDistanceKm=float(round(total_km, 3)),
#         totalDurationMin=int(cur_min),
#         solver="heuristic",
#         notes="heuristic fallback",
#     )


# @app.post("/routing/reoptimize", response_model=ReoptimizeResponse)
# def reoptimize(req: ReoptimizeRequest) -> ReoptimizeResponse:
#     now = req.now or datetime.utcnow()
#     speed = float(req.speedKmh or _speed_kmh(req.vehicleType))

#     if not req.stops:
#         return ReoptimizeResponse(
#             orderedStopIds=[],
#             etaMinutesByStopId={},
#             totalDistanceKm=0.0,
#             totalDurationMin=0,
#             solver="heuristic",
#             notes="no stops",
#         )

#     if not ORTOOLS_AVAILABLE:
#         return _heuristic_order(now, req.start, req.stops, speed)

#     # Node 0 = start, nodes 1..N = stops
#     nodes = [(req.start.lng, req.start.lat)] + [(s.lng, s.lat) for s in req.stops]
#     n = len(nodes)

#     # Precompute travel time matrix (minutes)
#     travel_min = [[0] * n for _ in range(n)]
#     dist_km = [[0.0] * n for _ in range(n)]
#     for i in range(n):
#         for j in range(n):
#             if i == j:
#                 continue
#             km = _haversine_km(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1])
#             dist_km[i][j] = km
#             travel_min[i][j] = max(1, int(round((km / speed) * 60.0)))

#     # OR-Tools routing
#     manager = pywrapcp.RoutingIndexManager(n, 1, 0)
#     routing = pywrapcp.RoutingModel(manager)

#     service_minutes = [0] + [int(s.serviceMinutes) for s in req.stops]

#     def transit_callback(from_index: int, to_index: int) -> int:
#         i = manager.IndexToNode(from_index)
#         j = manager.IndexToNode(to_index)
#         return int(travel_min[i][j] + service_minutes[j])

#     transit_cb_idx = routing.RegisterTransitCallback(transit_callback)
#     routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

#     # Time dimension
#     routing.AddDimension(
#         transit_cb_idx,
#         0,  # slack
#         int(req.horizonMinutes),
#         True,  # start cumul = 0
#         "Time",
#     )
#     time_dim = routing.GetDimensionOrDie("Time")

#     # Soft deadlines: penalize being late
#     # penalty per minute is scaled by priority
#     for stop_idx, s in enumerate(req.stops, start=1):
#         idx = manager.NodeToIndex(stop_idx)
#         # Keep range within horizon
#         time_dim.CumulVar(idx).SetRange(0, int(req.horizonMinutes))
#         if s.serveBy is not None:
#             dl = int(round((s.serveBy - now).total_seconds() / 60.0))
#             dl = max(0, min(int(req.horizonMinutes), dl))
#             penalty_per_min = 30 * int(s.priority)
#             # Soft upper bound (late penalty)
#             time_dim.SetCumulVarSoftUpperBound(idx, dl, penalty_per_min)

#     search_params = pywrapcp.DefaultRoutingSearchParameters()
#     search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
#     search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
#     search_params.time_limit.FromSeconds(int(req.timeLimitSeconds))

#     solution = routing.SolveWithParameters(search_params)
#     if solution is None:
#         return _heuristic_order(now, req.start, req.stops, speed)

#     ordered_ids: List[str] = []
#     eta_by: dict = {}
#     total_km = 0.0

#     index = routing.Start(0)
#     prev_node = 0
#     while not routing.IsEnd(index):
#         next_index = solution.Value(routing.NextVar(index))
#         node = manager.IndexToNode(next_index)
#         if node == 0:
#             break
#         # node in 1..N
#         s = req.stops[node - 1]
#         ordered_ids.append(s.stopId)
#         eta_min = int(solution.Value(time_dim.CumulVar(next_index)))
#         eta_by[s.stopId] = eta_min
#         total_km += float(dist_km[prev_node][node])
#         prev_node = node
#         index = next_index

#     total_duration = int(solution.Value(time_dim.CumulVar(index)))

#     return ReoptimizeResponse(
#         orderedStopIds=ordered_ids,
#         etaMinutesByStopId=eta_by,
#         totalDistanceKm=float(round(total_km, 3)),
#         totalDurationMin=total_duration,
#         solver="ortools",
#         notes="soft deadlines via Time dimension",
#     )

