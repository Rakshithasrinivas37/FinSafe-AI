from pydantic import BaseModel, Field


class ComponentKeywordAnalysis(BaseModel):
    matched_keywords: dict[str, list[str]] = Field(
        default_factory=dict
    )

    @property
    def keyword_count(self) -> int:
        """Return the number of distinct matched keywords."""

        return len({
            keyword
            for keywords in self.matched_keywords.values()
            for keyword in keywords
        })

    @property
    def category_count(self) -> int:
        """Return the number of matched keyword categories."""

        return len(self.matched_keywords)


class URLKeywordAnalysis(BaseModel):
    subdomain: ComponentKeywordAnalysis = Field(
        default_factory=ComponentKeywordAnalysis
    )

    domain: ComponentKeywordAnalysis = Field(
        default_factory=ComponentKeywordAnalysis
    )

    path: ComponentKeywordAnalysis = Field(
        default_factory=ComponentKeywordAnalysis
    )


    @property
    def hostname(self) -> ComponentKeywordAnalysis:
        """Combine domain and subdomain keyword matches."""

        combined_keywords: dict[str, set[str]] = {}

        for component in (self.subdomain, self.domain):
            for category, keywords in (
                component.matched_keywords.items()
            ):
                combined_keywords.setdefault(
                    category, set()
                ).update(keywords)

        return ComponentKeywordAnalysis(
            matched_keywords={
                category: sorted(keywords)
                for category, keywords
                in combined_keywords.items()
            }
        )

