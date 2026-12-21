from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import String, cast, func, select
from sqlalchemy.exc import IntegrityError

from .artifacts import FORECAST_DATE, HISTORY_END, HISTORY_START, clean_records
from .auth import PASSWORD_HASHER, authenticate, database_session, login_user
from .models import (
    AuditEvent,
    Forecast,
    Product,
    RecommendationSummary,
    SavedScenario,
    Series,
    Store,
    User,
)
from .schemas import (
    Credentials,
    ForecastView,
    Login,
    PlanRequest,
    ScenarioCreate,
    ScenarioUpdate,
    ScenarioView,
    Token,
    UserView,
)
from .services import forecast_query, forecast_view, get_forecast, owned_scenario

router = APIRouter(prefix="/api/v1")
AUTH_DEP = Depends(authenticate)
SESSION_DEP = Depends(database_session)
Limit = Query(50, ge=1, le=100)
Offset = Query(0, ge=0, le=100000)


def page(items, limit, offset):
    return dict(items=items, limit=limit, offset=offset, has_more=len(items) == limit)


def catalog_dict(row, fields):
    return {name: getattr(row, name) for name in fields}


@router.get("/public/statistics")
def statistics(request: Request):
    return request.app.state.statistics


@router.post("/auth/register", status_code=201, response_model=UserView)
def register(body: Credentials, request: Request, session=SESSION_DEP):
    request.app.state.limiter.check(
        ("register", request.client.host if request.client else "local")
    )
    user = User(
        email=body.email,
        password_hash=PASSWORD_HASHER.hash(body.password),
        role="planner",
    )
    session.add(user)
    try:
        session.flush()
        session.add(AuditEvent(user_id=user.id, action="register"))
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "Registration unavailable") from None
    return user


@router.post("/auth/login", response_model=Token)
def login(body: Login, request: Request, session=SESSION_DEP):
    key = ("login", request.client.host if request.client else "local", body.email)
    request.app.state.limiter.check(key)
    result = login_user(
        session,
        request.app.state.settings,
        body.email,
        body.password,
        request.app.state.dummy_hash,
    )
    session.commit()
    request.app.state.limiter.clear(key)
    return result


@router.get("/auth/me", response_model=UserView)
def me(auth=AUTH_DEP):
    return auth[0]


@router.post("/auth/logout", status_code=204)
def logout(auth=AUTH_DEP, session=SESSION_DEP):
    user, record = auth
    record.revoked = True
    session.add(AuditEvent(user_id=user.id, action="logout"))
    session.commit()
    return Response(status_code=204)


@router.get("/stores")
def stores(
    city_id: int | None = None,
    search: str | None = Query(None, max_length=32),
    limit: int = Limit,
    offset: int = Offset,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    query = select(Store)
    if city_id is not None:
        query = query.where(Store.city_id == city_id)
    if search:
        query = query.where(cast(Store.id, String).contains(search, autoescape=True))
    return page(
        [
            catalog_dict(r, ("id", "city_id"))
            for r in session.scalars(
                query.order_by(Store.id).limit(limit).offset(offset)
            )
        ],
        limit,
        offset,
    )


@router.get("/stores/{store_id}")
def store(store_id: int, auth=AUTH_DEP, session=SESSION_DEP):
    item = session.get(Store, store_id)
    if item is None:
        raise HTTPException(404, "Store unavailable")
    return catalog_dict(item, ("id", "city_id"))


@router.get("/products")
def products(
    category: int | None = None,
    search: str | None = Query(None, max_length=32),
    limit: int = Limit,
    offset: int = Offset,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    query = select(Product)
    if category is not None:
        query = query.where(Product.first_category_id == category)
    if search:
        query = query.where(cast(Product.id, String).contains(search, autoescape=True))
    return page(
        [
            catalog_dict(r, ("id", "category_id", "first_category_id"))
            for r in session.scalars(
                query.order_by(Product.id).limit(limit).offset(offset)
            )
        ],
        limit,
        offset,
    )


@router.get("/products/{product_id}")
def product(product_id: int, auth=AUTH_DEP, session=SESSION_DEP):
    item = session.get(Product, product_id)
    if item is None:
        raise HTTPException(404, "Product unavailable")
    return catalog_dict(item, ("id", "category_id", "first_category_id"))


@router.get("/series")
def series(
    store_id: int | None = None,
    product_id: int | None = None,
    limit: int = Limit,
    offset: int = Offset,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    query = select(Series)
    if store_id is not None:
        query = query.where(Series.store_id == store_id)
    if product_id is not None:
        query = query.where(Series.product_id == product_id)
    return page(
        [
            catalog_dict(r, ("store_id", "product_id"))
            for r in session.scalars(
                query.order_by(Series.store_id, Series.product_id)
                .limit(limit)
                .offset(offset)
            )
        ],
        limit,
        offset,
    )


@router.get("/forecasts")
def forecasts(
    store_id: int | None = None,
    product_id: int | None = None,
    model: Literal["A", "DL-B"] | None = None,
    category: int | None = None,
    forecast_date: date | None = None,
    sort: Literal["key", "prediction_desc", "risk_desc"] = "key",
    limit: int = Limit,
    offset: int = Offset,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    query = forecast_query(store_id, product_id, model, category, forecast_date)
    sort_column = {
        "key": Forecast.store_id,
        "prediction_desc": Forecast.prediction.desc(),
        "risk_desc": RecommendationSummary.shortage_probability.desc(),
    }[sort]
    return page(
        [
            forecast_view(r)
            for r in session.execute(
                query.order_by(sort_column, Forecast.id).limit(limit).offset(offset)
            )
        ],
        limit,
        offset,
    )


@router.get("/forecasts/{forecast_id}", response_model=ForecastView)
def forecast(forecast_id: str, auth=AUTH_DEP, session=SESSION_DEP):
    return forecast_view(get_forecast(session, forecast_id))


@router.get("/forecasts/{forecast_id}/uncertainty")
def uncertainty(forecast_id: str, auth=AUTH_DEP, session=SESSION_DEP):
    f, _ = get_forecast(session, forecast_id)
    return dict(
        forecast_id=f.id,
        model=f.model,
        point_forecast=f.prediction,
        forecast_date=f.forecast_date,
        **f.uncertainty,
    )


@router.get("/dashboard/overview")
def overview(
    store_id: int | None = None,
    product_id: int | None = None,
    model: Literal["A", "DL-B"] | None = None,
    category: int | None = None,
    forecast_date: date | None = None,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    query = (
        forecast_query(store_id, product_id, model, category, forecast_date)
        .with_only_columns(
            Forecast.model,
            Forecast.prediction,
            RecommendationSummary.order_quantity,
            RecommendationSummary.shortage_probability,
        )
        .subquery()
    )
    result = (
        session.execute(
            select(
                query.c.model,
                func.count().label("forecasts"),
                func.sum(query.c.prediction).label("total_prediction"),
                func.sum(query.c.order_quantity).label("total_reference_order"),
                func.avg(query.c.shortage_probability).label(
                    "mean_estimated_shortage_probability"
                ),
            ).group_by(query.c.model)
        )
        .mappings()
        .all()
    )
    return dict(
        forecast_date=FORECAST_DATE,
        units="normalized demand units",
        scope="unlabeled historical forecast; simulated inventory",
        models=[dict(row) for row in result],
    )


def history_data(request, start, end, store_id, product_id, category):
    try:
        return request.app.state.artifacts.history(
            start, end, store_id, product_id, category
        )
    except ValueError:
        raise HTTPException(422, "Historical date range unavailable") from None


@router.get("/dashboard/trends")
def trends(
    request: Request,
    start: date = HISTORY_START,
    end: date = HISTORY_END,
    store_id: int | None = None,
    product_id: int | None = None,
    category: int | None = None,
    auth=AUTH_DEP,
):
    return dict(
        units="normalized demand units",
        history=history_data(request, start, end, store_id, product_id, category),
    )


@router.get("/dashboard/stockout-risk")
def risk(
    store_id: int | None = None,
    product_id: int | None = None,
    model: Literal["A", "DL-B"] | None = None,
    category: int | None = None,
    limit: int = Limit,
    offset: int = Offset,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    query = (
        forecast_query(store_id, product_id, model, category)
        .order_by(RecommendationSummary.shortage_probability.desc(), Forecast.id)
        .limit(limit)
        .offset(offset)
    )
    return dict(
        scope="estimated future shortage risk under reference inventory scenario",
        **page([forecast_view(r) for r in session.execute(query)], limit, offset),
    )


@router.get("/dashboard/model-performance")
def model_performance(request: Request, auth=AUTH_DEP):
    a = request.app.state.artifacts
    return dict(
        scope="development validation and simulated costs",
        forecast_metrics=clean_records(
            a.model_metrics.query(
                "fold=='pooled' and cohort in ['all','unflagged_proxy']"
            )
        ),
        policy_metrics=clean_records(
            a.simulation_metrics.query(
                "cohort=='all' and ratio==3 and stock==0.5 and incoming==0"
            )
        ),
    )


@router.get("/demand/history")
@router.get("/demand/reconstruction")
def history(
    request: Request,
    store_id: int,
    product_id: int,
    start: date = HISTORY_START,
    end: date = HISTORY_END,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    if session.get(Series, (store_id, product_id)) is None:
        raise HTTPException(404, "Series unavailable")
    return dict(
        store_id=store_id,
        product_id=product_id,
        units="normalized demand units",
        scope="recorded sales and estimated reconstruction",
        history=history_data(request, start, end, store_id, product_id, None),
    )


@router.post("/inventory/recommend")
def plan(
    body: PlanRequest,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    f, _ = get_forecast(session, body.forecast_id)
    return request.app.state.artifacts.plan(f, body.scenario(), body.coverage)


@router.post("/inventory/compare")
def compare(
    body: PlanRequest,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    selected, _ = get_forecast(session, body.forecast_id)
    query = forecast_query(selected.store_id, selected.product_id)
    return dict(
        comparison=[
            request.app.state.artifacts.plan(f, body.scenario(), body.coverage)
            for f, _ in session.execute(query.order_by(Forecast.model))
        ]
    )


@router.post("/inventory/sensitivity")
def sensitivity(
    body: PlanRequest,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    f, _ = get_forecast(session, body.forecast_id)
    return dict(
        scenarios=request.app.state.artifacts.sensitivity(
            f,
            body.scenario(),
            [
                {"incoming": body.incoming + 0.5},
                {"stock": body.stock + 0.5},
                {"shortage_cost": 1.0},
                {"shortage_cost": 5.0},
                {"capacity": 0.75},
                {"increment": 0.5},
            ],
        )
    )


@router.get("/explanations/{forecast_id}")
def explanation(
    forecast_id: str,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    f, _ = get_forecast(session, forecast_id)
    return request.app.state.explanations.get(f, "summary")


@router.get("/explanations/{forecast_id}/details")
def details(
    forecast_id: str,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    f, _ = get_forecast(session, forecast_id)
    return request.app.state.explanations.get(f, "detailed")


@router.get("/models/importance")
def importance(request: Request, model: Literal["A", "DL-B"] = "A", auth=AUTH_DEP):
    a = request.app.state.artifacts
    frame = (
        a.global_importance.query("aggregation=='feature-family'")
        if model == "A"
        else a.neural_importance.query("aggregation=='lag_days'")
    )
    return dict(
        model=model,
        scope="model behavior relative to explanation reference",
        importance=clean_records(frame),
    )


@router.get("/scenarios")
def scenarios(
    limit: int = Limit,
    offset: int = Offset,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    return page(
        [
            ScenarioView.model_validate(row)
            for row in session.scalars(
                select(SavedScenario)
                .where(SavedScenario.user_id == auth[0].id)
                .order_by(SavedScenario.id.desc())
                .limit(limit)
                .offset(offset)
            )
        ],
        limit,
        offset,
    )


@router.post("/scenarios", status_code=201, response_model=ScenarioView)
def save_scenario(
    body: ScenarioCreate,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    f, _ = get_forecast(session, body.forecast_id)
    row = SavedScenario(
        user_id=auth[0].id,
        forecast_id=f.id,
        name=body.name,
        inputs=body.model_dump(exclude={"name", "forecast_id"}),
        result=request.app.state.artifacts.plan(f, body.scenario(), body.coverage),
    )
    session.add(row)
    session.flush()
    session.add(
        AuditEvent(user_id=auth[0].id, action="scenario_create", reference=str(row.id))
    )
    session.commit()
    return row


@router.get("/scenarios/{scenario_id}", response_model=ScenarioView)
def get_scenario(scenario_id: int, auth=AUTH_DEP, session=SESSION_DEP):
    return owned_scenario(session, auth[0].id, scenario_id)


@router.patch("/scenarios/{scenario_id}", response_model=ScenarioView)
def update_scenario(
    scenario_id: int,
    body: ScenarioUpdate,
    request: Request,
    auth=AUTH_DEP,
    session=SESSION_DEP,
):
    row = owned_scenario(session, auth[0].id, scenario_id)
    if body.name is not None:
        row.name = body.name
    if body.inputs is not None:
        f, _ = get_forecast(session, row.forecast_id)
        row.inputs = body.inputs.model_dump()
        row.result = request.app.state.artifacts.plan(
            f, body.inputs.scenario(), body.inputs.coverage
        )
    session.add(
        AuditEvent(user_id=auth[0].id, action="scenario_update", reference=str(row.id))
    )
    session.commit()
    return row


@router.delete("/scenarios/{scenario_id}", status_code=204)
def delete_scenario(scenario_id: int, auth=AUTH_DEP, session=SESSION_DEP):
    row = owned_scenario(session, auth[0].id, scenario_id)
    session.delete(row)
    session.add(
        AuditEvent(
            user_id=auth[0].id, action="scenario_delete", reference=str(scenario_id)
        )
    )
    session.commit()
    return Response(status_code=204)
