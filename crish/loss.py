"""Default objective for this Euclidean SelEx release."""
def default_loss(*args, **kwargs):
    from selex_runtime.objective import selex_loss
    return selex_loss(*args, **kwargs)
