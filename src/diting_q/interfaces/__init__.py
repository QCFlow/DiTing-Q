# SPDX-License-Identifier: GPL-3.0-only
"""Optional platform adapters, outside the offline mitigation algorithm layer.

Import explicitly; the package root does not load platform SDKs or credentials.
The ML workflow prepares circuits once, then executes those exact circuits.
"""

from .qiskit import QiskitExecutor
from .tianyan import TianyanExecutor
from .rem import calibrate_with_executor, calibrate_with_backend

__all__ = ["QiskitExecutor", "TianyanExecutor", "calibrate_with_executor", "calibrate_with_backend"]
