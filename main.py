import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Thiếu biến môi trường GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

MODEL_LIST = [
    os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
    "gemini-3.5-flash-lite",
]

instruction_path = BASE_DIR / "system_instruction.txt"
knowledge_path = BASE_DIR / "knowledge.md"

system_parts = []
if instruction_path.exists():
    system_parts.append(instruction_path.read_text(encoding="utf-8").strip())
if knowledge_path.exists():
    system_parts.append(
        "=== CƠ SỞ DỮ LIỆU TRI THỨC CHÍNH THỨC ===\n"
        + knowledge_path.read_text(encoding="utf-8").strip()
    )

SYSTEM_INSTRUCTION = "\n\n".join(part for part in system_parts if part)

app = FastAPI(title="Bảo tàng Thành phố Hồ Chí Minh - Trợ lý AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class ChatMessage(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/chat")
def chat_with_gem(payload: ChatRequest) -> dict[str, str]:
    if not payload.messages:
        raise HTTPException(status_code=400, detail="Danh sách tin nhắn trống")

    recent_messages = payload.messages[-12:]
    contents = [
        types.Content(
            role=message.role,
            parts=[types.Part.from_text(text=message.text)],
        )
        for message in recent_messages
    ]

    last_error = None
    for model_name in MODEL_LIST:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.6,
                    max_output_tokens=2048,
                ),
            )
            return {"reply": response.text or ""}
        except Exception as exc:
            last_error = exc
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                continue
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    raise HTTPException(
        status_code=429,
        detail="Hướng dẫn viên Mẫn tạm hết lượt hỗ trợ miễn phí trong ngày, vui lòng thử lại sau ít phút.",
    ) from last_error
