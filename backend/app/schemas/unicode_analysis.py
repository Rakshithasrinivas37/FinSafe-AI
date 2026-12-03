
from pydantic import BaseModel, Field


class LabelScriptAnalysis(BaseModel):
    label: str

    scripts: list[str] = Field(default_factory=list)

    is_mixed_script: bool = False
    has_suspicious_script_combination: bool = False
    has_unclassified_characters: bool = False


class UnicodeAnalysis(BaseModel):
    hostname: str

    labels: list[LabelScriptAnalysis] = Field(
        default_factory=list
    )

    has_mixed_script_labels: bool = False
    has_suspicious_script_combination: bool = False
    has_unclassified_characters: bool = False
