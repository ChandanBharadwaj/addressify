__all__ = ["AddressExtractionPipeline"]


def __getattr__(name):
    if name == "AddressExtractionPipeline":
        from address_extractor.pipeline import AddressExtractionPipeline
        return AddressExtractionPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
