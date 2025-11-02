"""
Централизованная система логирования для NVR Dashboard.
Поддерживает ротацию логов, различные уровни и форматы.
"""
import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from typing import Optional
import json
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """
    JSON форматтер для структурированного логирования.
    Полезно для интеграции с ELK, Grafana Loki, etc.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Добавляем дополнительные поля если есть
        if hasattr(record, "camera_id"):
            log_data["camera_id"] = record.camera_id
        if hasattr(record, "user_id"):
            log_data["user_id"] = record.user_id
        if hasattr(record, "event_id"):
            log_data["event_id"] = record.event_id

        return json.dumps(log_data, ensure_ascii=False)


class ColoredFormatter(logging.Formatter):
    """Цветной форматтер для консольного вывода"""

    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        record.levelname = f"{color}{record.levelname}{self.COLORS['RESET']}"
        return super().format(record)


class NVRLogger:
    """
    Менеджер логирования для NVR Dashboard.

    Особенности:
    - Автоматическая ротация файлов
    - JSON формат для production
    - Цветной вывод для development
    - Отдельные логгеры для разных компонентов
    """

    _instance: Optional['NVRLogger'] = None
    _initialized: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Singleton: инициализация происходит только один раз"""
        if NVRLogger._initialized:
            return
        NVRLogger._initialized = True

        self.loggers = {}
        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)

    def setup(
        self,
        level: str = "INFO",
        log_file: Optional[str] = None,
        json_format: bool = False,
        max_bytes: int = 10 * 1024 * 1024,  # 10 MB
        backup_count: int = 5
    ):
        """
        Настроить логирование для всей системы.

        Args:
            level: Уровень логирования (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_file: Путь к файлу логов (если None, только консоль)
            json_format: Использовать JSON формат
            max_bytes: Максимальный размер файла до ротации
            backup_count: Количество резервных файлов
        """
        log_level = getattr(logging, level.upper(), logging.INFO)

        # Формат для консоли
        console_formatter = ColoredFormatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # Формат для файла
        if json_format:
            file_formatter = JSONFormatter()
        else:
            file_formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)-25s | "
                "%(module)s:%(funcName)s:%(lineno)d | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )

        # Консольный хендлер
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(console_formatter)

        # Файловый хендлер (если указан)
        handlers = [console_handler]
        if log_file:
            file_path = self.log_dir / log_file
            file_handler = RotatingFileHandler(
                file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding='utf-8'
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(file_formatter)
            handlers.append(file_handler)

        # Настраиваем root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)

        # Удаляем существующие хендлеры
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

        # Добавляем новые хендлеры
        for handler in handlers:
            root_logger.addHandler(handler)

        # Отключаем лишние логи от библиотек
        logging.getLogger("PIL").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("werkzeug").setLevel(logging.WARNING)

    def get_logger(self, name: str) -> logging.Logger:
        """
        Получить логгер для конкретного компонента.

        Args:
            name: Имя компонента (camera, ai, auth, etc.)

        Returns:
            Настроенный logger
        """
        if name not in self.loggers:
            self.loggers[name] = logging.getLogger(f"nvr.{name}")
        return self.loggers[name]

    def log_exception(
        self,
        logger: logging.Logger,
        exception: Exception,
        context: dict = None
    ):
        """
        Логировать исключение с контекстом.

        Args:
            logger: Logger для записи
            exception: Исключение
            context: Дополнительный контекст (camera_id, user_id, etc.)
        """
        extra = context or {}
        logger.error(
            f"Exception: {type(exception).__name__}: {str(exception)}",
            exc_info=True,
            extra=extra
        )


# Глобальный экземпляр
_logger_manager = NVRLogger()


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = "nvr_dashboard.log",
    json_format: bool = False
):
    """Удобная функция для настройки логирования"""
    _logger_manager.setup(level=level, log_file=log_file, json_format=json_format)


def get_logger(name: str) -> logging.Logger:
    """Получить логгер"""
    return _logger_manager.get_logger(name)


def log_exception(logger: logging.Logger, exception: Exception, **context):
    """Логировать исключение"""
    _logger_manager.log_exception(logger, exception, context)


# Пример использования:
if __name__ == "__main__":
    # Настройка логирования
    setup_logging(level="DEBUG", json_format=False)

    # Получение логгера
    logger = get_logger("camera")

    # Примеры логов
    logger.debug("Debug message")
    logger.info("Camera connected", extra={"camera_id": "cam_001"})
    logger.warning("High latency detected")
    logger.error("Stream error")

    try:
        raise ValueError("Test exception")
    except Exception as e:
        log_exception(logger, e, camera_id="cam_001")
