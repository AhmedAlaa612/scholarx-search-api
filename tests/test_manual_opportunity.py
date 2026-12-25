from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import controllers.opportunities as opportunity_controller
import routes.opportunities as opportunity_routes
from main import app
from stores import pg_store, qdrant_store


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def store_mocks(monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(opportunity_routes.settings, "form_webhook_secret", "test-secret")
    embedding = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    postgres = AsyncMock()
    qdrant = AsyncMock()
    monkeypatch.setattr(opportunity_controller, "get_jina_embedding", embedding)
    monkeypatch.setattr(pg_store, "upsert_opportunity", postgres)
    monkeypatch.setattr(qdrant_store, "upsert_point", qdrant)
    return {"embedding": embedding, "postgres": postgres, "qdrant": qdrant}


def valid_payload() -> dict:
    return {
        "title_en": "Research Fellowship",
        "title_ar": "زمالة بحثية للطلاب",
        "description_en": "A funded research opportunity for students to build experience.",
        "description_ar": "فرصة بحثية ممولة للطلاب لاكتساب الخبرة العملية.",
        "application_link": "https://example.org/apply",
        "category": "academic",
        "fund_type": ["fully_funded"],
        "subtype": ["fellowship"],
        "target_segment": ["high school"],
        "country": ["United States"],
        "deadline": "2099-12-31",
    }


@pytest.mark.parametrize("secret", [None, "wrong-secret"])
def test_manual_opportunity_requires_secret(
    client: TestClient,
    store_mocks: dict,
    secret: str | None,
) -> None:
    headers = {"X-Webhook-Secret": secret} if secret else {}
    response = client.post("/api/opportunities/manual", json=valid_payload(), headers=headers)

    assert response.status_code == 401
    store_mocks["embedding"].assert_not_awaited()
    store_mocks["postgres"].assert_not_awaited()
    store_mocks["qdrant"].assert_not_awaited()


def test_manual_opportunity_fails_closed_without_configured_secret(
    client: TestClient,
    store_mocks: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(opportunity_routes.settings, "form_webhook_secret", "")
    response = client.post(
        "/api/opportunities/manual",
        json=valid_payload(),
        headers={"X-Webhook-Secret": "test-secret"},
    )

    assert response.status_code == 401
    store_mocks["embedding"].assert_not_awaited()
    store_mocks["postgres"].assert_not_awaited()
    store_mocks["qdrant"].assert_not_awaited()


@pytest.mark.parametrize(
    "updates",
    [
        {"title_en": "  "},
        {"description_ar": "short"},
        {"category": "other"},
        {"application_link": "not-a-url"},
        {"fund_type": []},
        {"target_segment": ["high_school"]},
    ],
)
def test_invalid_manual_opportunity_has_no_side_effects(
    client: TestClient,
    store_mocks: dict,
    updates: dict,
) -> None:
    response = client.post(
        "/api/opportunities/manual",
        json={**valid_payload(), **updates},
        headers={"X-Webhook-Secret": "test-secret"},
    )

    assert response.status_code == 422
    store_mocks["embedding"].assert_not_awaited()
    store_mocks["postgres"].assert_not_awaited()
    store_mocks["qdrant"].assert_not_awaited()


def test_missing_required_field_is_rejected_before_side_effects(
    client: TestClient,
    store_mocks: dict,
) -> None:
    payload = valid_payload()
    del payload["title_en"]
    response = client.post(
        "/api/opportunities/manual",
        json=payload,
        headers={"X-Webhook-Secret": "test-secret"},
    )

    assert response.status_code == 422
    store_mocks["embedding"].assert_not_awaited()
    store_mocks["postgres"].assert_not_awaited()
    store_mocks["qdrant"].assert_not_awaited()


def test_valid_manual_opportunity_embeds_then_upserts_both_stores(
    client: TestClient,
    store_mocks: dict,
) -> None:
    events: list[str] = []
    store_mocks["embedding"].side_effect = lambda _texts: events.append("embedding") or [[0.1, 0.2, 0.3]]
    store_mocks["postgres"].side_effect = lambda **_kwargs: events.append("postgres")
    store_mocks["qdrant"].side_effect = lambda *_args: events.append("qdrant")

    response = client.post(
        "/api/opportunities/manual",
        json=valid_payload(),
        headers={"X-Webhook-Secret": "test-secret"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "indexed"
    assert body["is_active"] is True
    opportunity_id = body["id"]
    assert store_mocks["postgres"].await_args.kwargs["opportunity_id"] == opportunity_id
    assert store_mocks["postgres"].await_args.kwargs["is_active"] is True
    assert store_mocks["qdrant"].await_args.args[0] == opportunity_id
    assert store_mocks["qdrant"].await_args.args[2]["program_id"] == opportunity_id
    assert store_mocks["qdrant"].await_args.args[2]["is_active"] is True
    assert events == ["embedding", "postgres", "qdrant"]