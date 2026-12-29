"""Optional local RAG runtime for the FastAPI application lifespan.

Own the local Qdrant client and embedding model on one dedicated thread.
Only validated classification labels cross the guidance boundary.
"""
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager

from backend.app.schemas.financial_classification import (
    Classification,
    ScamType,
)
from backend.app.schemas.grounded_guidance import GroundedGuidance
from backend.app.services.retrieval.atomic_approval_service import (
    AtomicApprovalError,
    load_approval_manifest,
)
from backend.app.services.retrieval.deterministic_atomic_guidance_service import (
    generate_deterministic_atomic_guidance,
    unavailable_atomic_guidance,
)
from backend.app.services.retrieval.grounded_guidance_service import (
    generate_guidance,
    unavailable_guidance,
)
from backend.app.services.retrieval.retrieval_service import (
    LocalGuidanceRetriever,
    open_local_retriever,
)
from backend.app.services.retrieval.topic_routing_service import (
    GuidanceRoute,
    plan_guidance_route,
)

logger = logging.getLogger(__name__)


class GuidanceRuntime:
    """Own one retriever per enabled application process."""

    def __init__(self, *, enabled: bool, threads: int = 2, atomic_enabled: bool = False):
        self.enabled = enabled
        self.atomic_enabled = atomic_enabled
        self.threads = threads
        self.status = "unavailable" if enabled else "disabled"
        self._startup_failure_reason = "retrieval_error"
        self._executor: ThreadPoolExecutor | None = None
        self._context: AbstractContextManager | None = None
        self._retriever: LocalGuidanceRetriever | None = None

    @classmethod
    def from_environment(cls):
        enabled = os.getenv("FINSAFE_GROUNDED_GUIDANCE_ENABLED", "false").strip().lower() == "true"
        atomic_enabled = os.getenv("FINSAFE_ATOMIC_GUIDANCE_ENABLED", "false").strip().lower() == "true"
        return cls(enabled=enabled, atomic_enabled=atomic_enabled)

    def _open(self) -> None:
        # Fail closed before opening retrieval if the opted-in approval release
        # cannot be loaded. The service also revalidates approval on each call.
        if self.atomic_enabled:
            load_approval_manifest()
        # Enter and exit the context on the same thread as every query.
        manager = open_local_retriever(threads=self.threads)
        self._retriever = manager.__enter__()
        self._context = manager

    def _close(self) -> None:
        manager = self._context
        self._context = None
        self._retriever = None
        if manager is not None:
            manager.__exit__(None, None, None)

    def start(self) -> None:
        if not self.enabled or self._executor is not None:
            return
        self._startup_failure_reason = "retrieval_error"
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finsafe-guidance")
        self._executor = executor
        try:
            executor.submit(self._open).result()
        except AtomicApprovalError:
            self._startup_failure_reason = "validation_failed"
            logger.warning("Atomic guidance approval startup validation failed.")
            self.close()
            return
        except Exception as exc:  # noqa: BLE001
            # Intentional optional-component startup failure boundary. No
            # exception contents or user data are logged.
            logger.warning("Grounded guidance startup unavailable: error_type=%s", type(exc).__name__)
            self.close()
            return
        self.status = "ready"
        logger.info("Grounded guidance runtime ready")

    def close(self) -> None:
        executor = self._executor
        self._executor = None
        self.status = "unavailable" if self.enabled else "disabled"
        if executor is None:
            return
        try:
            executor.submit(self._close).result()
        except Exception as exc:  # noqa: BLE001
            # Shutdown must still release the worker.
            logger.warning("Grounded guidance cleanup unavailable: error_type=%s", type(exc).__name__)
        finally:
            executor.shutdown(wait=True)

    def _withhold(self, route: GuidanceRoute, reason: str) -> GroundedGuidance:
        baseline = unavailable_guidance(route, reason)
        if self.atomic_enabled:
            return unavailable_atomic_guidance(baseline, reason=reason)
        return baseline

    def _guide_atomic(
        self, route: GuidanceRoute, retriever: LocalGuidanceRetriever,
        classification: Classification, scam_types: tuple[ScamType, ...],
        classification_status: str,
    ) -> GroundedGuidance:
        # Run both steps on the owned local retriever thread. The old compound
        # baseline is an internal context only, never a fallback in atomic mode.
        baseline = generate_guidance(route, retriever)
        return generate_deterministic_atomic_guidance(
            classification=classification,
            classification_status=classification_status,
            scam_types=scam_types,
            baseline=baseline,
        )

    def guide(
        self,
        *,
        classification: Classification,
        scam_types: tuple[ScamType, ...],
        classification_status: str,
        injection_status: str,
        jurisdiction: str | None,
    ) -> GroundedGuidance | None:
        if not self.enabled:
            return None

        # The classifier must have completed and the original message must
        # have passed its security screening before any retrieval.
        effective_status = classification_status if injection_status == "SAFE" else "security_unavailable"
        try:
            route = plan_guidance_route(
                classification=classification,
                scam_types=scam_types,
                classification_status=effective_status,
                jurisdiction=jurisdiction,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Grounded guidance routing unavailable: error_type=%s", type(exc).__name__)
            fallback = GuidanceRoute("classification_unavailable", jurisdiction or "Unknown")
            return self._withhold(fallback, "validation_failed")

        if not route.topics:
            if self.atomic_enabled:
                return self._withhold(route, route.status)
            return generate_guidance(route)

        executor = self._executor
        retriever = self._retriever
        if self.status != "ready" or executor is None or retriever is None:
            return self._withhold(route, self._startup_failure_reason)

        try:
            # Worker receives the controlled topic plan, not raw text,
            # the LLM summary, evidence quotes, or credentials.
            if self.atomic_enabled:
                return executor.submit(
                    self._guide_atomic, route, retriever, classification, scam_types, effective_status,
                ).result()
            return executor.submit(generate_guidance, route, retriever).result()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Grounded guidance runtime unavailable: error_type=%s", type(exc).__name__)
            return self._withhold(route, "retrieval_error")
