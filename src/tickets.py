"""Support ticket schema validation, loading, and query serialization."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field, field_validator

DEFAULT_TICKETS_PATH = Path(__file__).resolve().parent.parent / "tickets.json"


class SupportTicketSchema(BaseModel):
    """Pydantic schema validating incoming support ticket records."""

    ticket_id: str = Field(min_length=3, max_length=32)
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=5, max_length=4000)
    customer_email: str = Field(min_length=5, max_length=254)
    order_id: Optional[str] = Field(default=None, max_length=32)

    @field_validator("ticket_id", "subject", "body")
    @classmethod
    def strip_required_text(cls, value: str):
        """Strip surrounding whitespace and reject blank fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Required ticket field must not be empty")
        return cleaned

    @field_validator("customer_email")
    @classmethod
    def normalize_email(cls, value: str):
        """Normalize customer email casing and validate domain structure."""
        cleaned = value.strip().lower()
        local, sep, domain = cleaned.partition("@")
        if not sep or not local or "." not in domain:
            raise ValueError("Malformed customer email address")
        return cleaned

    @field_validator("order_id")
    @classmethod
    def normalize_order_id(cls, value: Optional[str]):
        """Normalize optional order identifier casing or map empty text to None."""
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if not cleaned.replace("_", "").isalnum():
            raise ValueError("Malformed order identifier format")
        return cleaned


@dataclass(frozen=True)
class SupportTicket:
    """Immutable validated support ticket record."""

    ticket_id: str
    subject: str
    body: str
    customer_email: str
    order_id: Optional[str]


def load_tickets(file_path: Optional[Path] = None):
    """Load, validate, and freeze support tickets from JSON storage."""
    target_path = Path(file_path) if file_path is not None else DEFAULT_TICKETS_PATH
    with target_path.open("r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    if not isinstance(raw_items, list):
        raise ValueError("Ticket corpus JSON must contain a top level list")

    validated_tickets = []
    for item in raw_items:
        parsed = SupportTicketSchema(**item)
        validated_tickets.append(
            SupportTicket(
                ticket_id=parsed.ticket_id,
                subject=parsed.subject,
                body=parsed.body,
                customer_email=parsed.customer_email,
                order_id=parsed.order_id,
            )
        )

    return tuple(validated_tickets)


def format_ticket_query(ticket: SupportTicket):
    """Format a SupportTicket into structured query text for agent triage."""
    order_display = ticket.order_id if ticket.order_id else "Not provided"
    return (
        f"Ticket ID: {ticket.ticket_id}\n"
        f"Customer Email: {ticket.customer_email}\n"
        f"Order ID: {order_display}\n"
        f"Subject: {ticket.subject}\n"
        f"Message: {ticket.body}"
    )
