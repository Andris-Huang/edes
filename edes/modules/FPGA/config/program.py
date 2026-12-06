"""Configure an Opal Kelly board over USB using the FrontPanel API.

Usage:
    program.py list
    program.py program [-serial SN] file.bit
    program.py clear [-serial SN]
"""
import argparse
import os
import sys

import ok


def list_devices():
    devices = ok.FrontPanelDevices()
    n = devices.GetCount()
    if n == 0:
        print("no FrontPanel devices found")
        return 1
    for i in range(n):
        dev = devices.Open(devices.GetSerial(i))
        info = ok.okTDeviceInfo()
        dev.GetDeviceInfo(info)
        print(f"{info.serialNumber}  {info.productName}  "
              f"fw {info.deviceMajorVersion}.{info.deviceMinorVersion}")
    return 0


def program(bitfile, serial):
    if not os.path.isfile(bitfile):
        sys.exit(f"xem: error: no such bitfile: {bitfile}")
    devices = ok.FrontPanelDevices()
    if devices.GetCount() == 0:
        sys.exit("xem: error: no FrontPanel devices found (check USB / udev rules)")
    dev = devices.Open(serial)
    if not dev:
        sys.exit(f"xem: error: could not open device {serial or '(first)'}")

    info = ok.okTDeviceInfo()
    dev.GetDeviceInfo(info)
    print(f"xem: configuring {info.productName} ({info.serialNumber}) with {bitfile}")

    err = dev.ConfigureFPGA(bitfile)
    if err != ok.ErrorCode.NoError:
        sys.exit(f"xem: error: ConfigureFPGA failed: {ok.ErrorCode(err).name}")

    if dev.IsFrontPanelEnabled():
        print("xem: done, FrontPanel host interface is active")
    else:
        print("xem: done (FrontPanel host interface not detected in this design)")
    return 0


def clear(serial):
    devices = ok.FrontPanelDevices()
    if devices.GetCount() == 0:
        sys.exit("xem: error: no FrontPanel devices found (check USB / udev rules)")
    dev = devices.Open(serial)
    if not dev:
        sys.exit(f"xem: error: could not open device {serial or '(first)'}")

    info = ok.okTDeviceInfo()
    dev.GetDeviceInfo(info)
    print(f"xem: clearing FPGA configuration on {info.productName} ({info.serialNumber})")

    err = dev.ClearFPGAConfiguration()
    if err != ok.ErrorCode.NoError:
        sys.exit(f"xem: error: ClearFPGAConfiguration failed: {ok.ErrorCode(err).name}")
    print("xem: done, FPGA is unconfigured")
    return 0


def main():
    p = argparse.ArgumentParser(prog="xem")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    pp = sub.add_parser("program")
    pp.add_argument("-serial", default="", help="device serial (default: first found)")
    pp.add_argument("bitfile")
    cp = sub.add_parser("clear")
    cp.add_argument("-serial", default="", help="device serial (default: first found)")
    args = p.parse_args()

    if args.cmd == "list":
        return list_devices()
    if args.cmd == "clear":
        return clear(args.serial)
    return program(args.bitfile, args.serial)


if __name__ == "__main__":
    sys.exit(main())
