"""
Check that the app can drive a Thorlabs CCT spectrometer (run on the lab PC).

Put this file next to app.py and cct_spectrometer.py, close ThorSpectra (or
click Disable in its Ethernet & USB tab), then run:

    python cct_check.py            (the real spectrometer)
    python cct_check.py --virtual  (Thorlabs' virtual CCT10, no hardware needed)

It uses exactly the code the app uses (cct_spectrometer.py), prints a report
and saves one spectrum to cct_check_spectrum.csv. Send the printed report back.
"""

import csv
import logging
import os
import platform
import sys
import threading
import time

import numpy as np

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cct_spectrometer as cct  # noqa: E402


def line(label, value):
    print(f"  {label:<38} {value}")


def main() -> int:
    virtual = "--virtual" in sys.argv
    print("Thorlabs CCT check for the Multi-Function Optical Analyzer")
    line("Python", f"{platform.python_version()} ({platform.architecture()[0]}) on {platform.platform()}")
    try:
        import pythonnet
        line("pythonnet", getattr(pythonnet, "__version__", "installed"))
    except ImportError:
        line("pythonnet", "NOT INSTALLED  ->  pip install pythonnet")
        return 1
    t0 = time.time()
    module = cct.load_sdk()
    if module is None:
        line("Thorlabs pyCCT", "NOT INSTALLED (" + (cct.sdk_problem() or "").split(": ", 1)[-1] + ")")
        print("  -> pip install \"<SDK folder>\\Python\\pycct-1.0.350-py3-none-any.whl\"")
        return 1
    logging.getLogger("pyCCT").setLevel(logging.WARNING)
    logging.getLogger("pyCCT.pyCCT").setLevel(logging.WARNING)
    line("Thorlabs pyCCT", f"{getattr(module, '__version__', '?')} from {os.path.dirname(module.__file__)}")
    line("Loading the SDK took", f"{time.time() - t0:.1f} s")

    t0 = time.time()
    session, ids = cct.find_cct_spectrometers(with_virtual=virtual)
    line("Looking for spectrometers took", f"{time.time() - t0:.1f} s")
    line("Found", ids or "none")
    if not ids:
        print("  -> Is it plugged in by USB and powered? Is ThorSpectra closed (or the device Disabled in it)?")
        return 1

    device = cct.CctSpectrometer(session, ids[0])
    driver = device._driver
    try:
        line("Opened", device.name)
        for label, attr in (("Firmware", "FirmwareVersion"), ("Electronics ID", "ElectronicsId"),
                            ("Connected by Ethernet", "EthernetConnected"), ("Exposure limit (ms)", "ClientLimitExposure")):
            try:
                line(label, getattr(driver, attr))
            except Exception as exc:
                line(label, f"(not available: {cct._first_line(exc)})")
        line("ADC bits / max counts", f"{device.adc_bits} / {device.max_counts:g}")
        w = device.wavelengths()
        line("Wavelengths", f"{w.size} points, {w[0]:.4f} to {w[-1]:.4f} nm, increasing: {bool(np.all(np.diff(w) > 0))}")
        line("Raw mode: amplitude correction", f"{'ON (should be off!)' if driver.UseAmplitudeCorrection else 'off'}")
        line("Raw mode: hardware averaging", f"{int(driver.HwAverage)} frame(s)")
        line("Raw mode: hardware trigger", f"{'ON (should be off!)' if driver.HwTriggerIn else 'off'}")
        line("Shutter", "open" if driver.ShutterOpen else "CLOSED (should be open!)")

        for exposure_ms, count in ((10, 20), (100, 5)):
            device.integration_time_micros(exposure_ms * 1000)
            device.intensities()  # first read after a change can be slower
            t0 = time.time()
            reads = [device.intensities() for _ in range(count)]
            per_read = (time.time() - t0) / count * 1000
            last = reads[-1]
            line(f"{exposure_ms} ms: time per read", f"{per_read:.1f} ms")
            line(f"{exposure_ms} ms: counts min / max", f"{last.min():g} / {last.max():g}"
                 + ("  (SATURATED)" if bool(driver.IsSaturated) else ""))

        # The window must keep responding while a spectrum is being read.
        device.integration_time_micros(500_000)
        done = threading.Event()
        turns = [0]
        threading.Thread(target=lambda: (device.intensities(), done.set())).start()
        t0 = time.time()
        while not done.is_set():
            turns[0] += 1
            time.sleep(0.001)
        line("App stays responsive during a 500 ms read", f"{'yes' if turns[0] > 100 else 'NO'} ({turns[0]} turns in {time.time() - t0:.2f} s)")

        device.integration_time_micros(10_000)
        spectrum = device.intensities()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cct_check_spectrum.csv")
        with open(out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Wavelength (nm)", "Counts (10 ms, raw)"])
            writer.writerows(zip(np.round(w, 6), spectrum))
        line("Saved one spectrum to", out)
    finally:
        device.close()
        line("Spectrometer released", "yes")
    print("Done. Please send this report back.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
