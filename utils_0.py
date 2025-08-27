# utils.py
import time
from functools import wraps

FUNC_TIMINGS = {}

def timing(func):
    """裝飾器：計算每個函數耗時"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        FUNC_TIMINGS[func.__name__] = FUNC_TIMINGS.get(func.__name__, 0) + elapsed
        return result
    return wrapper