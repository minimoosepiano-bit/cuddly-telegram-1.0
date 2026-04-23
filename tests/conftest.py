"""Skip the whole test suite when MLX's native library isn't installable on
the current platform (e.g. Linux x86 without the companion ``libmlx.so``)."""

try:
    import mlx.core  # noqa: F401
    import mlx.nn  # noqa: F401

    _MLX_OK = True
except Exception:  # pragma: no cover - platform dependent
    _MLX_OK = False

collect_ignore_glob: list[str] = [] if _MLX_OK else ["test_*.py"]
