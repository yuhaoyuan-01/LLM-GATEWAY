from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str
    type: str = "gateway_error"


class ErrorResponse(BaseModel):
    error: ErrorDetail
