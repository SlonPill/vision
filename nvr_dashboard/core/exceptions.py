"""
Custom exceptions for NVR Dashboard.
Централизованная обработка ошибок для лучшей отладки и логирования.
"""


class NVRException(Exception):
    """Базовое исключение для всех ошибок NVR системы"""
    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class CameraException(NVRException):
    """Исключения связанные с камерами"""
    pass


class ConnectionError(CameraException):
    """Ошибка подключения к камере"""
    pass


class StreamError(CameraException):
    """Ошибка потока видео"""
    pass


class AuthenticationError(NVRException):
    """Ошибка аутентификации"""
    pass


class AuthorizationError(NVRException):
    """Ошибка авторизации (недостаточно прав)"""
    pass


class ConfigurationError(NVRException):
    """Ошибка конфигурации"""
    pass


class StorageError(NVRException):
    """Ошибка работы с хранилищем"""
    pass


class AIServiceError(NVRException):
    """Ошибка AI сервиса"""
    pass


class NotificationError(NVRException):
    """Ошибка отправки уведомлений"""
    pass


class ValidationError(NVRException):
    """Ошибка валидации данных"""
    pass
