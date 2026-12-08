"""
Thorlabs CCT spectrometers (e.g. CCT10) for the Multi-Function Optical Analyzer.

``CctSpectrometer`` has the same four methods as the devices in hardware.py
(wavelengths, intensities, integration_time_micros, close), so the existing
``SpectrometerWorker`` drives it unchanged. Contains no UI code.

It talks to the spectrometer through Thorlabs' CCT SDK for Python ("pyCCT",
in cct_sdk_<version>.zip -> Python -> pycct-<version>-py3-none-any.whl), which
runs Thorlabs' .NET driver through the pythonnet package. Install both into
the Python that runs the app:

    pip install pythonnet "<path>\\pycct-1.0.350-py3-none-any.whl"

(or point the environment variable OPTICAL_ANALYZER_CCT_SDK at the SDK's
Python folder). Without them the app simply doesn't look for a CCT.

Readings are raw counts, like the FLAME: no amplitude correction, no dark or
background subtraction, no hardware averaging (the app averages scans itself),
no hardware trigger. The shutter is only opened if it was left closed.

Note: waiting for a .NET task with ``.Result`` (as Thorlabs' examples do)
keeps Python's global lock for the whole exposure and would freeze the
window, so every call here starts the task and polls it instead.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import time
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Environment variables (optional)
SDK_DIR_ENV_VAR = "OPTICAL_ANALYZER_CCT_SDK"  # the SDK's "Python" folder, if pyCCT isn't pip-installed
VIRTUAL_ENV_VAR = "OPTICAL_ANALYZER_CCT_VIRTUAL"  # "1": also offer Thorlabs' virtual CCT10 (testing)

_POLL_S = 0.002  # how often a running .NET task is checked
_SETTING_TIMEOUT_S = 10.0  # settings (exposure, shutter, ...)
_READ_MARGIN_S = 10.0  # a read may take its exposure plus this
_SHUTTER_TRAVEL_S = 0.04  # Thorlabs: the shutter blade needs ~40 ms

_sdk_module = None
_sdk_problem: Optional[str] = None


def load_sdk():
    """Import Thorlabs' pyCCT (this loads .NET). Returns the module, or None
    when it isn't available (the reason is in ``sdk_problem()``)."""
    global _sdk_module, _sdk_problem
    if _sdk_module is not None or _sdk_problem is not None:
        return _sdk_module
    try:
        try:
            module = importlib.import_module("pyCCT")
        except ImportError:
            folder = os.environ.get(SDK_DIR_ENV_VAR, "").strip()
            if not folder:
                raise
            if folder not in sys.path:
                sys.path.insert(0, folder)
            module = importlib.import_module("pyCCT")
    except Exception as exc:  # not installed, pythonnet / .NET missing, ...
        _sdk_problem = f"Thorlabs CCT SDK not available: {_first_line(exc)}"
        logger.info(_sdk_problem)
        return None
    _sdk_module = module
    return module


def sdk_problem() -> Optional[str]:
    return _sdk_problem


def virtual_requested() -> bool:
    return os.environ.get(VIRTUAL_ENV_VAR, "").strip().lower() in ("1", "true", "yes")


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0].strip()


class CctSession:
    """Thorlabs' device manager: finds CCT spectrometers (USB and Ethernet)
    and keeps their connections. Close it to release them (e.g. for
    ThorSpectra)."""

    def __init__(self, with_virtual: bool = False) -> None:
        module = load_sdk()
        if module is None:
            raise RuntimeError(sdk_problem() or "Thorlabs CCT SDK not available")
        self._py = module.PyCCT()
        if with_virtual:
            self._py.set_with_virtual(True)
        self.closed = False

    def discover(self) -> list[str]:
        """Device IDs, e.g. ["CCT10-L00000136"] (connects them, as Thorlabs' driver does)."""
        from System.Threading import CancellationTokenSource  # available once pyCCT is loaded

        source = CancellationTokenSource()
        ids = _wait(self._py.startupHelperCct.GetKnownDevicesAsync(source.Token), 60.0,
                    "Looking for Thorlabs spectrometers", source)
        return [str(device_id) for device_id in ids] if ids is not None else []

    def driver(self, device_id: str):
        return self._py.startupHelperCct.GetCompactSpectrographById(device_id)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._py.stop()
        except Exception as exc:
            logger.warning("Closing the Thorlabs device manager: %s", _first_line(exc))


def find_cct_spectrometers(with_virtual: Optional[bool] = None) -> tuple[Optional[CctSession], list[str]]:
    """(session, device IDs) of the connected CCT spectrometers.
    (None, []) when the SDK isn't installed or none is connected."""
    if with_virtual is None:
        with_virtual = virtual_requested()
    if load_sdk() is None:
        return None, []
    try:
        session = CctSession(with_virtual=with_virtual)
    except Exception as exc:
        logger.warning("Thorlabs CCT SDK could not start: %s", _first_line(exc))
        return None, []
    try:
        ids = session.discover()
    except Exception as exc:
        logger.warning("Looking for Thorlabs spectrometers failed: %s", _first_line(exc))
        ids = []
    if not ids:
        session.close()
        return None, []
    return session, ids


def _wait(task, timeout_s: float, what: str, source=None):
    """Result of a .NET Task, polled so other Python threads keep running."""
    deadline = time.monotonic() + timeout_s
    while not task.IsCompleted:
        if time.monotonic() > deadline:
            if source is not None:
                try:
                    source.Cancel()
                except Exception:
                    pass
            raise TimeoutError(f"{what}: no answer from the spectrometer within {timeout_s:g} s")
        time.sleep(_POLL_S)
    try:
        return task.Result
    except Exception as exc:
        raise RuntimeError(f"{what} failed: {_first_line(exc)}") from None


class CctSpectrometer:
    """One Thorlabs CCT spectrometer, used like hardware.py's devices."""

    def __init__(self, session: CctSession, device_id: str) -> None:
        driver = session.driver(device_id)
        if driver is None:
            raise RuntimeError(f"Thorlabs spectrometer '{device_id}' is not connected")
        from System.Threading import CancellationTokenSource

        self._cts = CancellationTokenSource
        self._session = session
        self._driver = driver
        self.device_id = device_id
        self.name = f"Thorlabs {device_id}"
        self._closed = False
        self._set_raw_mode()
        try:
            self.adc_bits = int(driver.ResolutionAdc)
        except Exception:
            self.adc_bits = 16
        self.max_counts = float(2 ** self.adc_bits - 1)
        self._exposure_ms = float(driver.ManualExposure)
        # Wavelengths from the device's calibration (no measurement needed).
        calibration = driver.GetActiveDispersionAndAmplitudeCorrection()
        wavelengths = np.fromiter(calibration.Wavelength, dtype=np.float64)
        if wavelengths.size < 2:
            raise RuntimeError(f"'{device_id}' returned no wavelength calibration")
        # The app expects increasing wavelengths; keep the order to apply to readings.
        self._order = np.argsort(wavelengths, kind="stable")
        self._wavelengths = wavelengths[self._order]

    # -- the four methods hardware.SpectrometerWorker uses -------------------
    def wavelengths(self) -> np.ndarray:
        return self._wavelengths.copy()

    def intensities(self) -> np.ndarray:
        source = self._cts()
        timeout = self._exposure_ms / 1000.0 + _READ_MARGIN_S
        spectrum = _wait(self._driver.AcquireSingleSpectrumAsync(source.Token), timeout,
                         "Reading a spectrum", source)
        if spectrum is None:
            raise RuntimeError("Reading a spectrum failed: the spectrometer returned no data")
        values = np.fromiter(spectrum.Intensity, dtype=np.float64)
        if values.size != self._wavelengths.size:
            raise RuntimeError(
                f"Reading a spectrum failed: {values.size} values for {self._wavelengths.size} wavelengths"
            )
        return values[self._order]

    def integration_time_micros(self, microseconds: int) -> None:
        if microseconds <= 0:
            raise ValueError("Integration time must be positive")
        exposure_ms = float(microseconds) / 1000.0
        ok = self._call(lambda token: self._driver.SetManualExposureAsync(exposure_ms, token),
                        "Setting the integration time")
        if not ok:
            raise RuntimeError(f"The spectrometer did not accept an integration time of {exposure_ms:g} ms")
        self._exposure_ms = exposure_ms

    def close(self) -> None:
        """Release the spectrometer (so ThorSpectra can use it again)."""
        if self._closed:
            return
        self._closed = True
        self._session.close()

    # -- helpers -------------------------------------------------------------
    def _call(self, start: Callable, what: str, timeout_s: float = _SETTING_TIMEOUT_S):
        source = self._cts()
        return _wait(start(source.Token), timeout_s, what, source)

    def _optional(self, action: Callable[[], object], what: str) -> None:
        """Settings that make readings raw. A device that can't do one (e.g.
        Thorlabs' virtual CCT10) is noted in the log only."""
        try:
            result = action()
        except Exception as exc:
            text = _first_line(exc)
            level = logging.INFO if "not implemented" in text.lower() else logging.WARNING
            logger.log(level, "%s: %s", what, text)
            return
        if result is False:
            logger.warning("%s: the spectrometer reported failure", what)

    def _set_raw_mode(self) -> None:
        driver = self._driver

        def amplitude_correction_off() -> None:
            driver.UseAmplitudeCorrection = False

        self._optional(amplitude_correction_off, "Amplitude correction off")
        self._optional(lambda: self._call(lambda t: driver.UpdateDarkSpectrumAsync(True, t),
                                          "Dropping the dark spectrum"), "Dark subtraction off")
        self._optional(lambda: self._call(lambda t: driver.UpdateBackgroundSpectrumAsync(True, t),
                                          "Dropping the background spectrum"), "Background subtraction off")
        self._optional(lambda: self._call(lambda t: driver.SetHwAverageAsync(1, t),
                                          "Setting hardware averaging"), "Hardware averaging 1 frame")
        self._optional(lambda: self._call(lambda t: driver.SetInputHwTriggerAsync(False, False, False, t),
                                          "Setting free-running mode"), "Hardware trigger off")

        def open_shutter_if_closed() -> bool:
            if bool(driver.ShutterOpen):
                return True
            ok = self._call(lambda t: driver.SetShutterAsync(True, t), "Opening the shutter")
            time.sleep(_SHUTTER_TRAVEL_S)
            return ok

        self._optional(open_shutter_if_closed, "Shutter open")
