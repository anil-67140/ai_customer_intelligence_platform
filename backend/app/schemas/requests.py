from pydantic import BaseModel, ConfigDict, EmailStr, Field

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

class LoginRequest(RegisterRequest):
    pass

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=3, max_length=10000)

class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=5000)
    category: str | None = None

class FeedbackRequest(BaseModel):
    corrected_intent: str = Field(min_length=2, max_length=120)
    comment: str | None = Field(default=None, max_length=2000)

class UserResponse(BaseModel):
    id: int
    email: str
    role: str
    model_config = ConfigDict(from_attributes=True)
