class DocuMindError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class FileValidationError(DocuMindError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400, code="file_validation_error")


class DocumentNotFoundError(DocuMindError):
    def __init__(self, document_id: str) -> None:
        super().__init__(
            f"Document '{document_id}' was not found.",
            status_code=404,
            code="document_not_found",
        )


class ExtractionError(DocuMindError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=422, code="extraction_error")


class LLMUnavailableError(DocuMindError):
    def __init__(self, message: str = "The local LLM (Ollama) is unavailable.") -> None:
        super().__init__(message, status_code=503, code="llm_unavailable")


class LLMModelNotFoundError(DocuMindError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"Ollama model '{model}' is not installed. Pull it with: ollama pull {model}",
            status_code=503,
            code="model_not_found",
        )
