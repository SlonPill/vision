"""
Интеграция Qwen2.5-VL для интеллектуального анализа видео.
Qwen2.5-VL - мультимодальная LLM от Alibaba для понимания изображений.
"""
import base64
from io import BytesIO
from typing import Dict, Any, Optional, List
import numpy as np
from PIL import Image
import cv2

from ..core.interfaces import IVisionLanguageModel
from ..core.models import Event
from ..core.exceptions import AIServiceError
from ..utils.logger import get_logger

logger = get_logger("ai.qwen")


class QwenVLService(IVisionLanguageModel):
    """
    Сервис для работы с Qwen2.5-VL.

    Использование:
    - Анализ сцен падений (был ли это реально падение?)
    - Описание событий на естественном языке
    - Детальный анализ ситуаций для отчетов
    - Помощь операторам в принятии решений

    Примечание:
    Для полной интеграции требуется:
    1. Установка transformers >= 4.37.0
    2. Установка qwen-vl-utils
    3. GPU с достаточной памятью (минимум 8GB для 7B модели)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-7B-Instruct",
        device: str = "cuda",
        quantization: Optional[str] = None  # "4bit", "8bit"
    ):
        """
        Args:
            model_name: Название модели на HuggingFace
            device: Устройство (cuda/cpu)
            quantization: Квантизация для экономии памяти
        """
        self.model_name = model_name
        self.device = device
        self.quantization = quantization

        self.model = None
        self.processor = None
        self._initialized = False

        logger.info(
            f"QwenVLService created",
            extra={
                "model": model_name,
                "device": device,
                "quantization": quantization
            }
        )

    def _lazy_init(self):
        """
        Ленивая инициализация модели.
        Загружаем модель только при первом использовании.
        """
        if self._initialized:
            return

        try:
            logger.info("Loading Qwen2.5-VL model...")

            # Попытка импортировать необходимые библиотеки
            try:
                from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
                from qwen_vl_utils import process_vision_info
            except ImportError as e:
                raise AIServiceError(
                    "Required libraries not installed. "
                    "Run: pip install transformers qwen-vl-utils",
                    {"error": str(e)}
                )

            # Конфигурация квантизации
            model_kwargs = {"device_map": "auto"}

            if self.quantization == "4bit":
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype="float16"
                )
            elif self.quantization == "8bit":
                model_kwargs["load_in_8bit"] = True

            # Загрузка модели и процессора
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            self.processor = AutoProcessor.from_pretrained(self.model_name)

            self._initialized = True
            logger.info("Qwen2.5-VL model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load Qwen2.5-VL: {e}")
            raise AIServiceError(f"Model loading failed: {e}")

    def analyze_frame(self, frame: np.ndarray, prompt: str) -> str:
        """
        Проанализировать кадр с произвольным промптом.

        Args:
            frame: Кадр в формате BGR (OpenCV)
            prompt: Текстовый запрос к модели

        Returns:
            Ответ модели (текст)

        Example:
            >>> result = qwen.analyze_frame(
            ...     frame,
            ...     "Describe what is happening in this image. Is there any dangerous situation?"
            ... )
        """
        self._lazy_init()

        try:
            # Конвертируем BGR -> RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image)

            # Формируем сообщение для модели
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            # Подготовка входных данных
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)

            # Генерация ответа
            generated_ids = self.model.generate(**inputs, max_new_tokens=512)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )

            return output_text[0]

        except Exception as e:
            logger.error(f"Frame analysis failed: {e}")
            raise AIServiceError(f"Analysis failed: {e}")

    def analyze_event(self, event: Event) -> Dict[str, Any]:
        """
        Проанализировать событие (например, падение).

        Args:
            event: Событие с кадром или видео

        Returns:
            Dict с результатами анализа:
            - description: текстовое описание
            - severity: оценка серьезности (low/medium/high)
            - recommendations: рекомендации
        """
        if event.frame_data is None:
            raise AIServiceError("Event has no frame data")

        # Декодируем кадр
        nparr = np.frombuffer(event.frame_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Специализированный промпт для анализа событий безопасности
        if event.event_type.value == "fall_detected":
            prompt = """
            Analyze this image where a fall was detected by our AI system.

            Please provide:
            1. Detailed description of what you see
            2. Is this a real fall or false positive? Explain why.
            3. Severity assessment (low/medium/high)
            4. Recommended actions for security personnel

            Be concise but thorough.
            """
        else:
            prompt = f"""
            Analyze this security camera image where event '{event.event_type.value}' was detected.

            Provide:
            1. Description of the scene
            2. Verification of the detected event
            3. Any safety concerns
            4. Recommended actions
            """

        response = self.analyze_frame(frame, prompt)

        # Парсим ответ (можно улучшить с structured output)
        result = {
            "description": response,
            "severity": self._extract_severity(response),
            "recommendations": self._extract_recommendations(response),
            "is_false_positive": self._check_false_positive(response),
        }

        logger.info(
            "Event analyzed by Qwen",
            extra={
                "event_id": event.id,
                "event_type": event.event_type.value,
                "severity": result["severity"],
            }
        )

        return result

    def _extract_severity(self, text: str) -> str:
        """Извлечь уровень серьезности из ответа"""
        text_lower = text.lower()
        if "high" in text_lower or "severe" in text_lower or "critical" in text_lower:
            return "high"
        elif "medium" in text_lower or "moderate" in text_lower:
            return "medium"
        else:
            return "low"

    def _extract_recommendations(self, text: str) -> List[str]:
        """Извлечь рекомендации из ответа"""
        # Простой парсинг - можно улучшить
        lines = text.split('\n')
        recommendations = []

        for line in lines:
            line = line.strip()
            if line.startswith(('-', '*', '•')) or "recommend" in line.lower():
                recommendations.append(line.lstrip('-*• '))

        return recommendations

    def _check_false_positive(self, text: str) -> bool:
        """Проверить упоминание о ложном срабатывании"""
        text_lower = text.lower()
        false_indicators = ["false positive", "not a real", "false alarm", "not actually"]
        return any(indicator in text_lower for indicator in false_indicators)

    def batch_analyze(
        self,
        frames: List[np.ndarray],
        prompts: List[str]
    ) -> List[str]:
        """
        Пакетный анализ нескольких кадров.
        Более эффективно чем по одному.

        Args:
            frames: Список кадров
            prompts: Список промптов (по одному на кадр)

        Returns:
            Список ответов
        """
        self._lazy_init()

        # Реализация batch inference для оптимизации
        # Полная реализация требует batch processing в transformers

        results = []
        for frame, prompt in zip(frames, prompts):
            result = self.analyze_frame(frame, prompt)
            results.append(result)

        return results
