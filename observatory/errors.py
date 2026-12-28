"""Errors the API translates into specific HTTP statuses."""


class NotFoundError(KeyError):
    def __str__(self):
        return str(self.args[0])


class ConflictError(Exception):
    """The request clashes with the current state, such as a duplicate."""


class JobCancelledError(Exception):
    """Raised inside a running job after someone cancels it."""


class QueueFullError(OverflowError):
    pass


class UnavailableError(Exception):
    """A database or model service the request needs is not reachable."""
