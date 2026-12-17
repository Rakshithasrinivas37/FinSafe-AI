from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

Classification = Literal['potentially_legitimate', 'suspicious', 'likely_scam', 'uncertain']
RiskLevel = Literal['low', 'medium', 'high', 'unknown']
ScamType = Literal[
    'credential_theft', 'bank_impersonation', 'government_impersonation',
    'investment_scam', 'job_task_scam', 'lottery_prize_scam',
    'delivery_parcel_scam', 'loan_scam', 'payment_fraud', 'phishing',
    'romance_scam', 'other', 'unknown',
]
IndicatorCategory = Literal[
    'urgency', 'threats', 'sensitive_information_request',
    'transaction_request', 'secrecy_request', 'impersonation',
    'unrealistic_reward', 'suspicious_link', 'unsolicited_offer',
    'advance_fee_request', 'emotional_manipulation', 'verification_request',
    'suspicious_contact_request', 'other',
]
EvidenceText = Annotated[str, StringConstraints(min_length=1, max_length=512, pattern=r'\S')]
ExplanationText = Annotated[str, StringConstraints(min_length=1, max_length=1000, pattern=r'\S')]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r'\S')]


class SemanticIndicator(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    category: IndicatorCategory
    evidence: EvidenceText
    explanation: ExplanationText


class FinancialClassification(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    classification: Classification
    risk_level: RiskLevel
    scam_types: tuple[ScamType, ...] = Field(max_length=12)
    indicators: tuple[SemanticIndicator, ...] = Field(max_length=20)
    summary: ExplanationText
    recommended_actions: tuple[ShortText, ...] = Field(min_length=1, max_length=6)
    limitations: tuple[ShortText, ...] = Field(min_length=1, max_length=6)

    
    @model_validator(mode='after')
    def validate_consistency(self) -> Self:
        permitted = {
            'potentially_legitimate': {'low'},
            'suspicious': {'medium', 'high'},
            'likely_scam': {'medium', 'high'},
            'uncertain': {'unknown'},
        }

        if self.risk_level not in permitted[self.classification]:
            raise PydanticCustomError(
                'classification_risk_mismatch',
                'Classification and risk level are inconsistent.',
            )

        if len(set(self.scam_types)) != len(self.scam_types):
            raise PydanticCustomError(
                'duplicate_scam_types',
                'Duplicate scam types.',
            )

        if 'unknown' in self.scam_types and len(self.scam_types) > 1:
            raise PydanticCustomError(
                'unknown_scam_type_conflict',
                'Unknown scam type cannot accompany specific types.',
            )

        if self.classification == 'potentially_legitimate' and self.scam_types:
            raise PydanticCustomError(
                'legitimate_with_scam_types',
                'Potentially legitimate messages cannot have scam types.',
            )

        if self.classification in {'suspicious', 'likely_scam'} and not self.indicators:
            raise PydanticCustomError(
                'elevated_risk_without_indicators',
                'Elevated risk requires quoted supporting evidence.',
            )

        keys = [
            (item.category, item.evidence)
            for item in self.indicators
        ]

        if len(set(keys)) != len(keys):
            raise PydanticCustomError(
                'duplicate_indicator_evidence',
                'Duplicate indicators.',
            )

        return self

