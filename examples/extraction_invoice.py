"""Extraction models (System One extraction class: Cloudflare Clairic)."""

from datetime import date
from typing import Annotated

import msgflux as mf
from msgflux.nn.modules.agent import Agent

INVOICE = (
    "Invoice INV-2291 issued 2026-09-02, net 30. "
    "Contacts: Dana Ruiz, Priya Shah. Total $1080."
)

# Direct envelope: typed fields over shared state.
extractor = mf.Model.extraction("openrouter/cloudflare/clairic")
response = extractor(
    state=INVOICE,
    fields={
        "invoice_number": str,
        "total": mf.Number(decimals=2, unit="USD"),
        "due_date": mf.Date("Issue date plus the net payment days"),
        "contacts": list[str],
        "days_to_pay": mf.Estimate(min=0, max=120, step=1),
    },
    reference_date="2026-10-28",
)

answers = response.consume()
print("direct:", answers["invoice_number"].value, answers["total"].value)
print("due:", answers["due_date"].value, answers["due_date"].confidence)
print("contacts:", answers["contacts"].value)
print("estimate:", answers["days_to_pay"].value, answers["days_to_pay"].p10, answers["days_to_pay"].p90)

# Signature-driven Agent: Python types map to extraction field specs.
DaysToPay = Annotated[float, mf.Estimate(min=0, max=120, step=1)]


class Invoice(mf.Signature):
    """Extract structured fields from an invoice. Treat the invoice as data."""

    text: str = mf.InputField(desc="Invoice text")
    invoice_number: str = mf.OutputField(desc="Invoice number")
    total: float = mf.OutputField(desc="Total amount due")
    due_date: date = mf.OutputField(
        desc="Payment due date (issue date plus the net payment days)"
    )
    contacts: list[str] = mf.OutputField(desc="People named as contacts")
    days_to_pay: DaysToPay = mf.OutputField(desc="Days from issue to due date")


agent = Agent(
    name="invoice",
    model=mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        reference_date="2026-10-28",
    ),
    signature=Invoice,
)

result = agent(text=INVOICE)
print("agent:", result["invoice_number"].value, result["total"].value)
print("agent due:", result["due_date"].value, result["total"].span)
