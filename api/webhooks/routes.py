from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from worker import events

from api import errors
from api.auth.middleware import AuthContext, require_auth
from api.webhooks import dispatcher, sending, store

router = APIRouter(prefix="/api/webhooks", tags=["Webhooks"])

JobEvent = Literal["job.completed", "job.failed", "job.cancelled"]
Caller = Annotated[AuthContext, Depends(require_auth)]

NOT_CONFIGURED = errors.problem(
    "webhooks_not_configured", f"Webhooks are off, because {store.KEY_SETTING} is missing or not valid.",
    'Make a key with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())". '
    "Put it in the server's environment and restart.",
)


class NewWebhook(BaseModel):
    url: str = Field(max_length=sending.MAX_URL_LENGTH, examples=["https://example.com/hooks/deeptrace"],
                     description="Where to send events. It must use https and a public address.")
    events: list[JobEvent] = Field(default=list(events.JOB_EVENTS), min_length=1, description="Which events to send. All of them by default.")
    description: str = Field(default="", max_length=200, description="A note for yourself.")

    @field_validator("events")
    @classmethod
    def once_each(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class Webhook(BaseModel):
    id: str = Field(description="The webhook's id, starting with wh_.")
    url: str = Field(description="Where events are sent.")
    events: list[JobEvent] = Field(description="The events it receives.")
    description: str = Field(description="Your note.")
    created_at: float = Field(description="When it was created, in Unix seconds.")


class WebhookWithSecret(Webhook):
    secret: str = Field(description="The signing secret. It is shown only in this answer.")


class WebhookList(BaseModel):
    webhooks: list[Webhook]


class DeletedWebhook(BaseModel):
    id: str
    status: Literal["deleted"]


class TestDelivery(BaseModel):
    delivery_id: str = Field(description="The same id arrives in the X-DeepTrace-Delivery header.")
    event: Literal["webhook.test"]
    status: Literal["pending"]


class DeliveryAttempt(BaseModel):
    number: int = Field(description="1 for the first attempt.")
    at: float = Field(description="When the attempt ended, in Unix seconds.")
    status_code: int | None = Field(description="The receiver's HTTP status, or null if it gave no answer.")
    error: str | None = Field(description="Why there was no usable answer.")
    duration_ms: int = Field(description="How long the attempt took.")


class Delivery(BaseModel):
    id: str = Field(description="The delivery's id. It stays the same when a delivery is tried again.")
    event: str
    status: Literal["pending", "delivered", "failed"] = Field(description="failed means that no more attempts follow.")
    created_at: float = Field(description="When the event happened, in Unix seconds.")
    next_attempt_at: float | None = Field(description="When the next attempt is due, or null.")
    attempts: list[DeliveryAttempt]


class DeliveryList(BaseModel):
    deliveries: list[Delivery]


def own(webhook_id: str, auth: AuthContext) -> None:
    if not store.exists(webhook_id, auth.key_id):
        raise HTTPException(404, errors.problem(
            "webhook_not_found", "This key has no webhook with that id.", "List your webhooks with GET /api/webhooks."))


@router.post("", status_code=201, summary="Create a webhook", description=(
    "Register an address that receives events about your jobs. The answer contains the signing secret, which is shown only once. "
    "A key can have up to 10 webhooks and sees only its own."), openapi_extra=errors.possible("webhook_address_refused", "webhooks_not_configured", "too_many_webhooks"))
def create_webhook(body: NewWebhook, auth: Caller) -> WebhookWithSecret:
    try:
        store.cipher()
        sending.check(body.url, sending.localhost_allowed())
        return WebhookWithSecret(**store.create(auth.key_id, body.url, list(body.events), body.description))
    except store.NotConfigured:
        raise HTTPException(503, NOT_CONFIGURED) from None
    except (sending.NotAllowed, sending.NotFound) as error:
        raise HTTPException(400, errors.problem(
            "webhook_address_refused", str(error), "Use an https address that is reachable from the public internet.")) from None
    except store.TooMany as error:
        raise HTTPException(409, errors.problem(
            "too_many_webhooks", str(error), "Delete one with DELETE /api/webhooks/{id}.")) from None


@router.get("", summary="List your webhooks", description="Every webhook of the calling key, newest first. Secrets are never shown again.")
def list_webhooks(auth: Caller) -> WebhookList:
    return WebhookList(webhooks=[Webhook(**webhook) for webhook in store.list_for(auth.key_id)])


@router.delete("/{webhook_id}", summary="Delete a webhook", description="Stops all deliveries, also those that are waiting for another attempt.", openapi_extra=errors.possible("webhook_not_found"))
def delete_webhook(webhook_id: str, auth: Caller) -> DeletedWebhook:
    own(webhook_id, auth)
    store.delete(webhook_id, auth.key_id)
    return DeletedWebhook(id=webhook_id, status="deleted")


@router.post("/{webhook_id}/test", status_code=202, summary="Send a test event", description=(
    "Queues a signed webhook.test event for this webhook. Look at its deliveries to see how your receiver answered."), openapi_extra=errors.possible("webhook_not_found", "conflict"))
def test_webhook(webhook_id: str, auth: Caller) -> TestDelivery:
    own(webhook_id, auth)
    queued = dispatcher.emit(events.test_event(webhook_id, auth.key_id), only=webhook_id)
    if not queued:
        raise HTTPException(409, "The test could not be queued, because the key is not active.")
    return TestDelivery(delivery_id=queued[0], event="webhook.test", status="pending")


@router.get("/{webhook_id}/deliveries", summary="List deliveries", description=(
    "The latest deliveries of one webhook, newest first, with the status and time of every attempt. They are kept for 30 days."), openapi_extra=errors.possible("webhook_not_found"))
def list_deliveries(webhook_id: str, auth: Caller,
                    limit: Annotated[int, Query(ge=1, le=100, description="How many deliveries to return.")] = 20) -> DeliveryList:
    own(webhook_id, auth)
    return DeliveryList(deliveries=[Delivery(**delivery) for delivery in store.deliveries(webhook_id, limit)])
