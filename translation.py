"""Offline text translation, isolated from the ASR GPU worker."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import re
import threading
import time
from typing import Callable

# Only transcription-ready/broad-coverage locales, not adaptation-only locales.
LANGUAGES = {
    "vi-VN": ("Tiếng Việt", "vie_Latn"), "en-US": ("English", "eng_Latn"),
    "zh-CN": ("中文", "zho_Hans"), "ja-JP": ("日本語", "jpn_Jpan"),
    "ko-KR": ("한국어", "kor_Hang"), "fr-FR": ("Français", "fra_Latn"),
    "de-DE": ("Deutsch", "deu_Latn"), "es-ES": ("Español", "spa_Latn"),
    "pt-BR": ("Português", "por_Latn"), "it-IT": ("Italiano", "ita_Latn"),
    "ru-RU": ("Русский", "rus_Cyrl"), "ar-AR": ("العربية", "arb_Arab"),
    "hi-IN": ("हिन्दी", "hin_Deva"), "nl-NL": ("Nederlands", "nld_Latn"),
    "tr-TR": ("Türkçe", "tur_Latn"), "uk-UA": ("Українська", "ukr_Cyrl"),
    "pl-PL": ("Polski", "pol_Latn"), "sv-SE": ("Svenska", "swe_Latn"),
    "cs-CZ": ("Čeština", "ces_Latn"), "da-DK": ("Dansk", "dan_Latn"),
    "fi-FI": ("Suomi", "fin_Latn"), "ro-RO": ("Română", "ron_Latn"),
    "bg-BG": ("Български", "bul_Cyrl"), "hr-HR": ("Hrvatski", "hrv_Latn"),
    "hu-HU": ("Magyar", "hun_Latn"), "sk-SK": ("Slovenčina", "slk_Latn"),
    "nb-NO": ("Norsk", "nob_Latn"), "et-EE": ("Eesti", "est_Latn"),
}
_language_identifier = None
_language_lock = threading.Lock()


def canonical_language(code: str) -> str | None:
    if code in LANGUAGES:
        return code
    primary = code.split("-")[0]
    if primary == "no":
        primary = "nb"
    return next((locale for locale in LANGUAGES if locale.split("-")[0] == primary), None)


def detect_language_tag(text: str) -> str | None:
    """Read the model's language tag; never guess a language from script alone."""
    tags = re.findall(r"<([a-z]{2,3}-[A-Z]{2})>", text)
    for tag in tags:
        language = canonical_language(tag)
        if language is not None:
            return language
    return None


def detect_text_language(text: str) -> str | None:
    """Fallback ML classifier for transcripts lacking an ASR language tag."""
    global _language_identifier
    if sum(character.isalpha() for character in text) < int(os.getenv("STT_LANGID_MIN_CHARS", "40")):
        return None
    with _language_lock:
        if _language_identifier is None:
            from langid.langid import LanguageIdentifier, model

            _language_identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        code, probability = _language_identifier.classify(text[:2000])
    if probability < float(os.getenv("STT_LANGID_MIN_PROB", "0.95")):
        return None
    return canonical_language(code)


async def resolve_language(source: str, detected: str | None, text: str) -> tuple[str | None, str | None]:
    if detected is not None:
        return detected, "asr_tag" if source == "auto" else "selected"
    if source == "auto":
        language = await asyncio.to_thread(detect_text_language, text)
        return language, "text_model" if language is not None else None
    return None, None


def split_text(text: str, max_chars: int = 300) -> list[str]:
    """Keep sentences intact when possible and bound every model input."""
    sentences = re.split(r"(?<=[.!?。！？])\s*", text.strip())
    parts = []
    for sentence in sentences:
        while len(sentence) > max_chars:
            split = sentence.rfind(" ", 0, max_chars + 1)
            if split <= 0:
                split = max_chars
            parts.append(sentence[:split])
            sentence = sentence[split:].lstrip()
        if sentence:
            parts.append(sentence)
    return parts


class Translator:
    """Load NLLB once; translation uses its own worker, separately from ASR."""

    def __init__(self) -> None:
        self.device = os.getenv("STT_TRANSLATION_DEVICE", "auto")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("STT_TRANSLATION_DEVICE must be auto, cpu or cuda.")
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="translation")
        self.model = None
        self.tokenizer = None
        self.checkpoint = os.getenv("STT_TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")

    def translate(self, text: str, source: str, target: str) -> str:
        """Called only by the dedicated single worker (tokenizer source is mutable)."""
        if source == target:
            return text
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self.model is None:
            if self.device == "auto":
                # Leave room for generation, ASR caches and other GPU allocations.
                self.device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3 * 1024**3 else "cpu"
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.checkpoint, torch_dtype=dtype).eval().to(self.device)
        self.tokenizer.src_lang = LANGUAGES[source][1]
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False).to(self.device)
        if inputs.input_ids.shape[-1] > 512:
            raise ValueError("Translation segment exceeds the model's 512-token limit.")
        with torch.inference_mode():
            output = self.model.generate(**inputs, forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(LANGUAGES[target][1]),
                                         max_new_tokens=384, num_beams=1)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def close(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)


class TranslationSession:
    """Coalesce partials; reuse completed sentences and discard stale results."""

    def __init__(self, translator: Translator, source: str, send: Callable) -> None:
        self.translator, self.source, self.send = translator, source, send
        self.enabled = False
        self.target = "en-US"
        self.text = ""
        self.revision = 0
        self.generation = 0
        self.completed_revision = -1
        self.changed = asyncio.Event()
        self.finished = asyncio.Event()
        self.finished.set()
        self.closed = False
        self.cache: list[tuple[str, str]] = []
        self.interval = float(os.getenv("STT_TRANSLATION_INTERVAL", "0.75"))
        self.task = asyncio.create_task(self.run())

    def configure(self, enabled: bool, target: str) -> None:
        if type(enabled) is not bool or target not in LANGUAGES:
            raise ValueError("Invalid translation toggle or target language.")
        if target != self.target:
            self.cache = []
        self.enabled, self.target = enabled, target
        self.generation += 1
        self.finished.clear()
        self.changed.set()

    def update(self, text: str) -> None:
        if text == self.text:
            return
        self.text = text
        self.revision += 1
        self.finished.clear()
        self.changed.set()

    def set_source(self, source: str | None) -> None:
        if source in LANGUAGES and source != self.source:
            self.source = source
            self.cache = []
            self.generation += 1
            self.finished.clear()
            self.changed.set()

    async def run(self) -> None:
        last_started = 0.0
        loop = asyncio.get_running_loop()
        while not self.closed:
            await self.changed.wait()
            self.changed.clear()
            if not self.enabled or not self.text.strip():
                self.completed_revision = self.revision
                self.finished.set()
                continue
            if self.source not in LANGUAGES:
                generation = self.generation
                detected = await asyncio.to_thread(detect_text_language, self.text)
                if generation == self.generation and self.source not in LANGUAGES and detected:
                    self.set_source(detected)
                    await self.send({"type": "language", "detected_language": detected, "language_detection": "text_model"})
                if self.source not in LANGUAGES:
                    self.finished.set()
                continue
            await asyncio.sleep(max(0, self.interval - (time.monotonic() - last_started)))
            revision, generation, target, text = self.revision, self.generation, self.target, self.text
            self.changed.clear()
            if not self.enabled:
                self.finished.set()
                continue
            last_started = time.monotonic()
            segments = split_text(text)
            translated = []
            try:
                for index, segment in enumerate(segments):
                    if generation != self.generation:
                        break
                    if index < len(self.cache) and self.cache[index][0] == segment:
                        value = self.cache[index][1]
                    else:
                        value = await loop.run_in_executor(self.translator.worker, self.translator.translate,
                                                           segment, self.source, target)
                        if index < len(segments) - 1 and generation == self.generation and self.enabled:
                            # Long video snapshots may contain several new sentences.
                            # Publish each completed sentence without rewinding cached text.
                            await self.send({"type": "translation", "text": " ".join([value for _, value in translated] + [value]),
                                             "source_language": self.source, "target_language": target})
                    translated.append((segment, value))
                # New ASR partials may arrive during inference. Cache the
                # matching prefix, but never publish a stale language/config.
                if generation == self.generation:
                    self.cache = translated
                if generation == self.generation and self.enabled:
                    await self.send({"type": "translation", "text": " ".join(value for _, value in translated),
                                     "source_language": self.source, "target_language": target})
                    if revision == self.revision:
                        self.completed_revision = revision
                        self.finished.set()
            except Exception as error:
                if revision == self.revision:
                    await self.send({"type": "translation_error", "message": str(error)})
                    self.completed_revision = revision
                    self.finished.set()

    async def flush(self, timeout: float = 30) -> None:
        if self.enabled:
            await asyncio.wait_for(self.finished.wait(), timeout=timeout)
            if self.text.strip() and self.source not in LANGUAGES:
                raise ValueError("Chưa phát hiện được ngôn ngữ để dịch. Hãy chọn ngôn ngữ nguồn và thử lại.")

    async def close(self) -> None:
        self.closed = True
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
