from enum import Enum
from pydantic import BaseModel, Field


class OptionType(str, Enum):
    call = "call"
    put = "put"


class PricingRequest(BaseModel):
    spot: float = Field(..., gt=0, description="Current underlying price")
    strike: float = Field(..., gt=0, description="Strike price")
    time_to_expiry: float = Field(..., gt=0, description="Time to expiry in years")
    risk_free_rate: float = Field(..., description="Annualized risk-free rate, e.g. 0.05")
    volatility: float = Field(..., gt=0, description="Annualized volatility, e.g. 0.2")
    option_type: OptionType = OptionType.call


class MonteCarloRequest(PricingRequest):
    num_paths: int = Field(50_000, gt=0, le=2_000_000)
    seed: int | None = None


class Greeks(BaseModel):
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


class PricingResponse(BaseModel):
    price: float
    greeks: Greeks
    method: str
    cached: bool = False


class MonteCarloResponse(BaseModel):
    price: float
    standard_error: float
    num_paths: int
    method: str
    cached: bool = False


class BacktestRequest(BaseModel):
    short_window: int = Field(10, gt=0)
    long_window: int = Field(30, gt=0)
    initial_capital: float = Field(10_000, gt=0)


class BacktestResponse(BaseModel):
    total_return_pct: float
    buy_hold_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    num_trades: int
    data_source: str
