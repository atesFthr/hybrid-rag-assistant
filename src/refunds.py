"""Deterministic refund ticket service enforcing policy_refund_v2 rules and idempotency."""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.schemas import RefundRequestCreate, RefundTicket, TariffType, UserRole

_TARIFF_RULES: dict[TariffType, tuple[int, str, int]] = {
    "Базовый": (14, "REF-BASE-2026", 5),
    "Премиум": (30, "REF-PREM-2026", 3),
    "Корпоративный": (45, "REF-CORP-2026", 2),
}
_HITL_AMOUNT_THRESHOLD_RUB = 100_000.0


class RefundService:
    """Thread-safe persistent refund ticket registry with idempotency_key deduplication."""

    def __init__(self, storage_path: Path) -> None:
        self._storage_path = storage_path
        self._lock = threading.RLock()

    def _read_all_unlocked(self) -> list[RefundTicket]:
        if not self._storage_path.exists():
            return []
        tickets: list[RefundTicket] = []
        for line in self._storage_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                tickets.append(RefundTicket.model_validate_json(stripped))
            except ValueError:
                continue
        return tickets

    def list_tickets(self) -> list[RefundTicket]:
        """Return all persisted refund tickets sorted newest first."""
        with self._lock:
            tickets = self._read_all_unlocked()
        return list(reversed(tickets))

    def create_ticket(
        self,
        payload: RefundRequestCreate,
        *,
        actor_role: UserRole,
        header_idempotency_key: str | None = None,
    ) -> tuple[RefundTicket, bool]:
        """Create or return existing ticket by idempotency_key. Returns (ticket, is_duplicate)."""
        idem_key = (
            payload.idempotency_key or header_idempotency_key or ""
        ).strip() or f"ref-{uuid.uuid4().hex[:16]}"

        with self._lock:
            existing = self._read_all_unlocked()
            for ticket in existing:
                if ticket.idempotency_key == idem_key:
                    return ticket, True

            window_days, op_code, payout_days = _TARIFF_RULES[payload.tariff]
            if payload.amount_rub > _HITL_AMOUNT_THRESHOLD_RUB:
                status = "pending_hitl_approval"
                requires_hitl = True
                note = (
                    f"Сумма {payload.amount_rub:,.0f} ₽ > 100 000 ₽: требуется ручное "
                    "подтверждение финансового контролёра (Human-in-the-Loop)."
                )
            elif payload.days_since_purchase > window_days:
                status = "outside_window_review"
                requires_hitl = True
                note = (
                    f"Срок {payload.days_since_purchase} дн. превышает окно {window_days} дн. "
                    f"для тарифа «{payload.tariff}» — направлено на ручную проверку."
                )
            else:
                status = "approved_auto"
                requires_hitl = False
                note = (
                    f"Одобрено по регламенту v2.0 (тариф «{payload.tariff}», окно {window_days} дн.). "
                    f"Зачисление до {payout_days} раб. дн."
                )

            new_ticket = RefundTicket(
                ticket_id=f"RFD-{uuid.uuid4().hex[:8].upper()}",
                created_at=datetime.now(UTC).isoformat(),
                created_by_role=actor_role,
                order_id=payload.order_id,
                customer_email=payload.customer_email,
                tariff=payload.tariff,
                amount_rub=payload.amount_rub,
                days_since_purchase=payload.days_since_purchase,
                reason=payload.reason,
                operation_code=op_code,
                status=status,
                requires_hitl=requires_hitl,
                policy_note=note,
                idempotency_key=idem_key,
            )

            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            with self._storage_path.open("a", encoding="utf-8") as fh:
                fh.write(new_ticket.model_dump_json() + "\n")

            return new_ticket, False
