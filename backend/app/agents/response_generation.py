"""Response Generation Agent: generate and verify answers against retrieved evidence."""
from typing import Optional

from app.generation.generator import generate_answer
from app.generation.grounding import check_grounding
from app.models.workflow import ContextPackage, GroundingResult


class ResponseGenerationAgent:
    def generate(self, context: ContextPackage, query_type: Optional[str] = None) -> str:
        """Generate a grounded answer from the context package.

        Args:
            context: The context package containing question and selected chunks
            query_type: Optional query type (factual, procedural, comparative) to tailor system instruction

        Returns:
            Generated answer text
        """
        return generate_answer(context, query_type=query_type)

    def verify(self, context: ContextPackage, answer: str) -> GroundingResult:
        """Verify that the answer is grounded in the provided evidence.

        Args:
            context: The context package containing question and selected chunks
            answer: The generated answer to verify

        Returns:
            GroundingResult with status and claim breakdowns
        """
        return check_grounding(context, answer)