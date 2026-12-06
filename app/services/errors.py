"""Actionable failures which cannot improve by repeating the same request."""


class InferenceInputError(ValueError):
    pass


class ModelCacheError(InferenceInputError):
    pass
