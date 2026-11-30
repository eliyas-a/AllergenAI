class ScanError(Exception):
    """Any failure we want to report to the user in the standard JSON shape."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code        # machine-readable, e.g. "BLURRY" (matches ScanResult.reason)
        self.message = message  # human-readable, safe to show in the UI
        self.status = status    # HTTP status code