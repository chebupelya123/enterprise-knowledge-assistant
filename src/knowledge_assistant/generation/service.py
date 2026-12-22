import logging

from knowledge_assistant.agent.graph import RAGAgent, require_result
from knowledge_assistant.generation.rag_pipeline import (
RAGResult,RAGPipeline
)


logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline
        self.agent = RAGAgent(pipeline)


    def ask(self, question: str) -> RAGResult:
        logger.info("Processing employee question")

        try:
            result = require_result(self.agent.invoke(question))
            logger.info("Processed employee question")
            return result

        except Exception:
            logger.exception("Failed to process employee question")
            raise
