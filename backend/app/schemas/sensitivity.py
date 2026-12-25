from dataclasses import dataclass
from enum import StrEnum


class SensitivityLevel(StrEnum):
    SENSITIVE = "SENSITIVE"
    NON_SENSITIVE = "NON_SENSITIVE"
    UNCERTAIN = "UNCERTAIN"


class SensitivityReason(StrEnum):
    PROTECTED_ENTITY = "protected_entity"
    AUTHENTICATION_CREDENTIAL = "authentication_credential"
    FINANCIAL_IDENTIFIER = "financial_identifier"
    PERSONAL_IDENTIFIER = "personal_identifier"
    PRIVATE_FINANCIAL_AMOUNT = "private_financial_amount"
    PRIVATE_TRANSACTION = "private_transaction"

    ADVERTISED_EARNINGS = "advertised_earnings"
    ADVERTISED_FEE = "advertised_fee"
    ADVERTISED_REWARD = "advertised_reward"
    PROMOTIONAL_PERCENTAGE = "promotional_percentage"
    ADVERTISED_INVESTMENT_RETURN = "advertised_investment_return"
    ORDINARY_DURATION = "ordinary_duration"
    TASK_QUANTITY = "task_quantity"
    CREDENTIAL_LENGTH = "credential_length"

    CONFLICTING_CONTEXT = "conflicting_context"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    UNSUPPORTED_CATEGORY = "unsupported_category"


@dataclass(frozen=True)
class SensitivityDecision:
    start: int
    end: int
    level: SensitivityLevel
    reason: SensitivityReason

    def __post_init__(self) -> None:
        if type(self.start) is not int or self.start < 0:
            raise ValueError("Invalid start position.")

        if type(self.end) is not int or self.end <= self.start:
            raise ValueError("Invalid end position.")

        if not isinstance(self.level, SensitivityLevel):
            raise TypeError("Invalid sensitivity level.")

        if not isinstance(self.reason, SensitivityReason):
            raise TypeError("Invalid sensitivity reason.")

    @property
    def should_redact(self) -> bool:
        return self.level != SensitivityLevel.NON_SENSITIVE