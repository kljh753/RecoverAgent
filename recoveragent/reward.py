"""Use only the scored segment's process counts, including failed attempts."""


def reward(success: bool, repeated_errors: int, tool_calls: int) -> float:
    return float(success) - 0.05 * repeated_errors - 0.01 * tool_calls
