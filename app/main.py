import os
from pydantic import BaseModel, Field
from typing import Literal, Optional
# ...existing code...
DATA_DIR = os.getenv("MODEL_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(DATA_DIR, exist_ok=True)

# ...existing code...

# Place endpoint definitions after app = FastAPI()

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal, Optional
from .features import extract
from .models import OnlineLogistic
from .market import LMSR
from .execution import kelly_fraction
from .config import AppSettings
from .logging_utils import setup_logging
import logging
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uuid



settings = AppSettings()
setup_logging(settings.LOG_LEVEL)
logger = logging.getLogger("app")
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request-ID middleware
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    trace_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    request.state.trace_id = trace_id
    response = await call_next(request)
    response.headers["X-Request-Id"] = trace_id
    return response

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    trace_id = getattr(request.state, "trace_id", None) or str(uuid.uuid4())
    logger.error(f"Exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "trace_id": trace_id,
        },
    )
@app.get("/health")
def health():
    return {"status": "ok"}

feat_names = ["bias","z_surprise","stance","uncertainty","time_to_deadline"]
model = OnlineLogistic(feat_names, lr=0.05, l2=1e-4, p0=0.5)
amm = LMSR(b=settings.MARKET_B, q_yes=0.0, q_no=0.0, fee=settings.MARKET_FEE)
tau = settings.DECISION_TAU
cap = settings.DECISION_CAP
@app.get("/health")
def health():
    return {"status": "ok"}

class IngestReq(BaseModel):
    text:str
    event_type:str|None=None
    actual:float|None=None
    forecast:float|None=None
    prior:float|None=None
    deadline:str|None=None
    label:int|None=None

class PredictReq(BaseModel):
    text:str
    event_type:str|None=None
    actual:float|None=None
    forecast:float|None=None
    prior:float|None=None
    deadline:str|None=None

    side: Literal["yes", "no"] = Field(..., description="Trade side: 'yes' or 'no'")
    shares: float = Field(..., gt=0, description="Number of shares, must be > 0")
# Response models
class IngestResp(BaseModel):
    features: dict[str, float]
    p_yes: float

class PredictResp(BaseModel):
    features: dict[str, float]
    p_yes: float

class MarketPriceResp(BaseModel):
    p_market_yes: float
    q_yes: float
    q_no: float
    b: float
    fee: float

class TradeReq(BaseModel):
    side: Literal["yes", "no"]
    shares: float

class MarketTradeResp(BaseModel):
    paid: float
    p_market_yes: float
    q_yes: float
    q_no: float

class DecisionResp(BaseModel):
    action: Literal["hold", "trade_yes", "trade_no"]
    p: float
    pm: float
    kelly_fraction: Optional[float] = None
    shares: float
    paid: Optional[float] = None
    p_market_yes_after: Optional[float] = None

class ConfigResp(BaseModel):
    b: float
    fee: float
    tau: float
    cap: float

class DecisionReq(BaseModel):
    text:str
    event_type:str|None=None
    actual:float|None=None
    forecast:float|None=None
    prior:float|None=None
    deadline:str|None=None

class ConfigReq(BaseModel):
    b:float|None=None
    fee:float|None=None
    tau:float|None=None
    cap:float|None=None

@app.post("/ingest", response_model=IngestResp)
def ingest(req: IngestReq) -> IngestResp:
    """Ingest a sample and update model if label is present."""
    feats = extract(req.text, req.event_type, req.actual, req.forecast, req.prior, req.deadline)
    if req.label is not None:
        model.partial_fit(feats, int(req.label))
    p = model.predict_proba(feats)
    return IngestResp(features=feats, p_yes=p)

@app.post("/predict", response_model=PredictResp)
def predict(req: PredictReq) -> PredictResp:
    """Predict probability for a sample."""
    feats = extract(req.text, req.event_type, req.actual, req.forecast, req.prior, req.deadline)
    p = model.predict_proba(feats)
    return PredictResp(features=feats, p_yes=p)

@app.get("/market/price", response_model=MarketPriceResp)
def market_price() -> MarketPriceResp:
    """Get current market price and state."""
    return MarketPriceResp(
        p_market_yes=amm.price_yes(),
        q_yes=amm.q_yes,
        q_no=amm.q_no,
        b=amm.b,
        fee=amm.fee,
    )

@app.post("/market/trade", response_model=MarketTradeResp)
def market_trade(req: TradeReq) -> MarketTradeResp:
    """Execute a market trade and return updated state."""
    result = amm.trade(req.side, float(req.shares))
    return MarketTradeResp(
        paid=result["paid"],
        p_market_yes=result["post_price"],
        q_yes=result["q_yes"],
        q_no=result["q_no"],
    )

@app.post("/run/decision", response_model=DecisionResp)
def run_decision(req: DecisionReq) -> DecisionResp:
    """Run decision logic and return action and probabilities."""
    feats = extract(req.text, req.event_type, req.actual, req.forecast, req.prior, req.deadline)
    p = model.predict_proba(feats)
    pm = amm.price_yes()
    min_edge = 0.01
    if abs(p - pm) <= min_edge:
        return DecisionResp(action="hold", p=p, pm=pm, shares=0.0)
    f = kelly_fraction(p, pm, cap=cap, min_edge=min_edge)
    bankroll = 1000.0
    shares = f * bankroll
    side = "yes" if p > pm else "no"
    result = amm.trade(side, shares)
    return DecisionResp(
        action="trade_yes" if p > pm else "trade_no",
        p=p,
        pm=pm,
        kelly_fraction=f,
        shares=shares,
        paid=result["paid"],
        p_market_yes_after=result["post_price"],
    )

@app.post("/config", response_model=ConfigResp)
def config(req: ConfigReq) -> ConfigResp:
    """Update config parameters for market and decision logic."""
    global tau, cap
    if req.b is not None:
        amm.b = float(req.b)
    if req.fee is not None:
        amm.fee = float(req.fee)
    if req.tau is not None:
        tau = float(req.tau)
    if req.cap is not None:
        cap = float(req.cap)
    return ConfigResp(b=amm.b, fee=amm.fee, tau=tau, cap=cap)
