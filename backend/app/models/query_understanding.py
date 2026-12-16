"""Pydantic models for query classification output."""

from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class QueryClassification(BaseModel):
    """Structured classification of a user query."""

    query_type: str = Field(
        ...,
        description="Query category: factual, procedural, comparative, or ambiguous"
    )
    confidence: float = Field(
        ...,
        description="Classification confidence between 0.0 and 1.0",
        ge=0.0,
        le=1.0,
    )
    routing: str = Field(
        ...,
        description="Next stage: retrieval or clarification"
    )
    clarification_required: bool = Field(
        ...,
        description="Whether clarification is needed before proceeding"
    )
    reason: str = Field(
        ...,
        description="Explanation of classification and routing decision"
    )
    clarification_question: Optional[str] = Field(
        None,
        description="Clarification question if ambiguous (required when ambiguous=True)"
    )

    class Config:
        # Reject unexpected fields
        extra = "forbid"

    @field_validator("query_type")
    @classmethod
    def validate_query_type(cls, v: str) -> str:
        """Ensure query_type is one of the four categories."""
        valid_types = {"factual", "procedural", "comparative", "ambiguous"}
        if v.lower() not in valid_types:
            raise ValueError(
                f"query_type must be one of {valid_types}, got '{v}'"
            )
        return v.lower()

    @field_validator("routing")
    @classmethod
    def validate_routing(cls, v: str) -> str:
        """Ensure routing is one of the valid options."""
        valid_routings = {"retrieval", "clarification"}
        if v.lower() not in valid_routings:
            raise ValueError(
                f"routing must be one of {valid_routings}, got '{v}'"
            )
        return v.lower()

    @model_validator(mode="after")
    def validate_ambiguous_constraints(self):
        """Ensure ambiguous queries route to clarification and require a clarification question."""
        # Ambiguous queries must route to clarification
        if self.query_type == "ambiguous":
            if self.routing != "clarification":
                raise ValueError(
                    "Ambiguous queries must route to 'clarification', "
                    f"got routing='{self.routing}'"
                )
            if not self.clarification_required:
                raise ValueError(
                    "Ambiguous queries must have clarification_required=True"
                )
            if not self.clarification_question:
                raise ValueError(
                    "Ambiguous queries must include a clarification_question"
                )

        # Non-ambiguous queries must route to retrieval
        if self.query_type != "ambiguous":
            if self.routing != "retrieval":
                raise ValueError(
                    f"{self.query_type} queries must route to 'retrieval', "
                    f"got routing='{self.routing}'"
                )
            if self.clarification_required:
                raise ValueError(
                    f"{self.query_type} queries must have "
                    "clarification_required=False"
                )

        return self