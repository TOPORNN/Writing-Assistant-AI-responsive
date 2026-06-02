import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency guard
    load_dotenv = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency guard
    OpenAI = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "gpt-4.1-mini"


class AIClient:
    """OpenAI-backed text correction client with a local fallback."""

    def __init__(self, model=None):
        self._load_environment()
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.client = OpenAI(api_key=self.api_key, timeout=20.0) if self.api_key and OpenAI is not None else None
        self.last_error = ""

    @property
    def is_available(self):
        return self.client is not None

    def correct_spelling(self, text):
        source_text = str(text or "")
        if not source_text.strip():
            return {"issues": "교정할 텍스트가 없습니다.", "corrected": ""}
        if not self.is_available:
            return self.fake_spell_check(source_text)

        system_prompt = (
            "너는 한국어 맞춤법과 문체를 교정하는 도우미다. "
            "원문의 의미와 문단 구조는 최대한 유지한다. "
            "반드시 JSON만 출력한다."
        )
        user_prompt = (
            "아래 텍스트의 맞춤법, 띄어쓰기, 어색한 표현을 자연스럽게 교정해줘.\n"
            "반환 형식: {\"issues\":\"수정 요약\", \"corrected\":\"교정된 전체 텍스트\"}\n\n"
            f"{source_text}"
        )
        try:
            content = self._chat_json(system_prompt, user_prompt)
            issues = str(content.get("issues", "") or "").strip()
            corrected = str(content.get("corrected", "") or "").strip()
            if not corrected:
                corrected = source_text
            return {
                "issues": issues or "AI 교정 결과입니다.",
                "corrected": corrected,
            }
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            fallback = self.fake_spell_check(source_text)
            fallback["issues"] = f"AI 호출 실패로 더미 교정을 사용했습니다.\n{self.last_error}"
            return fallback

    def summarize(self, text):
        source_text = str(text or "").strip()
        if not source_text:
            return "요약할 텍스트가 없습니다."
        if not self.is_available:
            return self.fake_summary(source_text)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "너는 한국어 글을 짧고 명확하게 요약하는 도우미다."},
                    {"role": "user", "content": f"다음 글을 3문장 이내로 요약해줘.\n\n{source_text}"},
                ],
                temperature=0.2,
            )
            return self._message_text(response) or self.fake_summary(source_text)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self.fake_summary(source_text)

    def change_tone(self, text, tone):
        source_text = str(text or "").strip()
        tone_name = str(tone or "").strip() or "자연스러운"
        if not source_text:
            return ""
        if not self.is_available:
            return f"{source_text}\n\n[{tone_name} 문체 테스트 결과]"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "너는 한국어 문체를 자연스럽게 바꾸는 도우미다."},
                    {
                        "role": "user",
                        "content": f"아래 글을 '{tone_name}' 문체로 바꿔줘. 설명 없이 결과문만 출력해줘.\n\n{source_text}",
                    },
                ],
                temperature=0.3,
            )
            return self._message_text(response) or source_text
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return f"{source_text}\n\n[AI 호출 실패: {self.last_error}]"

    def fake_spell_check(self, text):
        source_text = str(text or "")
        return {
            "issues": "테스트용 더미 교정 결과입니다. OPENAI_API_KEY를 설정하면 AI 교정을 사용합니다.",
            "corrected": self._dummy_correct(source_text),
        }

    def fake_summary(self, text):
        source_text = str(text or "").strip()
        if not source_text:
            return "요약할 텍스트가 없습니다."
        first_line = source_text.splitlines()[0].strip()
        return f"{first_line[:80]}..."

    def _chat_json(self, system_prompt, user_prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw_text = self._message_text(response)
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = {"issues": "AI 응답을 JSON으로 해석하지 못했습니다.", "corrected": raw_text}
        return parsed if isinstance(parsed, dict) else {"issues": "", "corrected": str(parsed)}

    def _message_text(self, response):
        try:
            return str(response.choices[0].message.content or "").strip()
        except Exception:
            return ""

    def _dummy_correct(self, text):
        corrected = str(text or "")
        replacements = {
            "안됀": "안 된",
            "안되": "안 돼",
            "됬": "됐",
            "되요": "돼요",
            "왠만": "웬만",
            "어의": "어이",
            "맞춤뻡": "맞춤법",
        }
        for wrong, right in replacements.items():
            corrected = corrected.replace(wrong, right)
        return corrected

    def _load_environment(self):
        if load_dotenv is None:
            return
        for env_path in (PROJECT_ROOT / ".env", PROJECT_ROOT / "server" / ".env"):
            if env_path.exists():
                load_dotenv(env_path, override=False)
