from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Credentials(StrictModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize(cls, value):
        return value.casefold()


class Login(StrictModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize(cls, value):
        return value.casefold()


class UserView(BaseModel):
    id: int
    email: str
    role: str
    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class InventoryInput(StrictModel):
    stock: float = Field(ge=0, le=1e9)
    incoming: float = Field(ge=0, le=1e9)
    incoming_eligible: bool = True
    shortage_cost: float = Field(default=3, ge=0, le=1e6)
    surplus_cost: float = Field(default=1, ge=0, le=1e6)
    minimum_order: float = Field(default=0, ge=0, le=1e9)
    maximum_order: float | None = Field(default=None, ge=0, le=1e9)
    capacity: float | None = Field(default=None, ge=0, le=1e9)
    increment: float | None = Field(default=None, gt=0, le=1e9)
    coverage: Literal[0.8, 0.9, 0.95] = 0.9

    def scenario(self):
        from freshmind.optimization.inventory import Scenario

        return Scenario(
            **self.model_dump(include=set(InventoryInput.model_fields) - {"coverage"})
        )


class PlanRequest(InventoryInput):
    forecast_id: str = Field(min_length=36, max_length=36)


class ScenarioCreate(PlanRequest):
    name: str = Field(min_length=1, max_length=120)


class ScenarioUpdate(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    inputs: InventoryInput | None = None


class ForecastView(BaseModel):
    id: str
    store_id: int
    product_id: int
    model: str
    model_version: str
    publication_id: str
    forecast_date: date
    history_cutoff: date
    prediction: float
    uncertainty: dict
    recommendation: dict
    explanation_available: bool = True
    units: str = "normalized demand units"


class ScenarioView(BaseModel):
    id: int
    name: str
    forecast_id: str
    inputs: dict
    result: dict
    created_at: datetime
    modified_at: datetime
    model_config = ConfigDict(from_attributes=True)
