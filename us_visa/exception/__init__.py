from pathlib import Path
from traceback import extract_tb


def error_message_detail(error, error_detail=None):

    tb = getattr(error, "__traceback__", None)

    if tb is None and error_detail is not None:
        tb = error_detail.exc_info()[2]

    message = str(error)

    if isinstance(error, BaseException):
        message = f"{type(error).__name__}: {error}"

    if tb is None:
        return message

    frame = extract_tb(tb, limit=-1)[0]
    filename = Path(frame.filename).name

    return f"{filename}, line {frame.lineno}, in {frame.name}: {message}"


class USvisaException(Exception):

    def __init__(self, error_message, error_detail=None):

        self.error_message = error_message_detail(
            error_message,
            error_detail
        )

        super().__init__(self.error_message)