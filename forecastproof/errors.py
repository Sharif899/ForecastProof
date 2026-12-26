"""Typed errors for ForecastProof.

Every public entry point raises one of these instead of leaking a bare
``KeyError`` or ``ValueError`` from deep inside the library, so callers and
the command line interface can present one clear message and one exit code.
"""


class ForecastProofError(Exception):
    """Base class for every error ForecastProof raises on purpose."""


class DataError(ForecastProofError):
    """Input data is missing, malformed, empty or internally inconsistent."""


class SchemaError(DataError):
    """A dataset does not match the schema a caller declared for it."""


class MetricError(ForecastProofError):
    """A metric cannot be computed for the supplied values."""


class ModelError(ForecastProofError):
    """A model cannot be fitted or cannot predict for the supplied rows."""


class QueryError(ForecastProofError):
    """A cohort query cannot be parsed or references an unknown column."""


class RegistryError(ForecastProofError):
    """The experiment registry is corrupt or a record cannot be stored."""


class ReportError(ForecastProofError):
    """A report cannot be rendered or written safely."""


class GateError(ForecastProofError):
    """A quality gate definition is invalid."""
