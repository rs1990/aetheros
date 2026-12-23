#!/usr/bin/env python3
"""Boot test: start the image in QEMU and drive it over the serial console.

Passes when the system reaches AETHER READY, the shell answers commands,
networking is configured, a file written to /data survives a reboot, and a
requested power-off stops the machine cleanly.

    tests/boot.py <arm64|amd64> [disk image]
"""
import os
import re
import selectors
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOT_TIMEOUT = {"arm64": 120, "amd64": 600}  # amd64 is emulated on Apple Silicon
STEP_TIMEOUT = 60
READY = r"AETHER READY host=(\S+) boot=([\d.]+)s data=(\w+)\r"


class Console:
    def __init__(self, argv):
        self.proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        os.set_blocking(self.proc.stdout.fileno(), False)
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.proc.stdout, selectors.EVENT_READ)
        self.log = ""
        self.pos = 0  # everything before this has been matched already

    def expect(self, pattern, timeout):
        """Wait for `pattern` in output not yet consumed; return the match.

        Output arrives in arbitrary chunks, so a pattern that ends in a
        variable-length group must be anchored on what follows it.
        """
        deadline = time.monotonic() + timeout
        regex = re.compile(pattern)
        while True:
            match = regex.search(self.log, self.pos)
            if match:
                self.pos = match.end()
                return match
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out after {timeout}s waiting for /{pattern}/")
            if self.sel.select(min(remaining, 1.0)):
                chunk = self.proc.stdout.read()
                if chunk == b"":
                    raise EOFError(f"QEMU exited while waiting for /{pattern}/")
                if chunk:
                    self.log += chunk.decode("utf-8", "replace")

    def send(self, line):
        self.proc.stdin.write(line.encode() + b"\n")
        self.proc.stdin.flush()


def main():
    arch = sys.argv[1]
    argv = [os.path.join(ROOT, "image", "qemu.sh"), arch] + sys.argv[2:]
    console = Console(argv)
    started = time.monotonic()
    try:
        ready = console.expect(READY, BOOT_TIMEOUT[arch])
        wall = time.monotonic() - started
        host, kernel_boot, data = ready.groups()
        assert data == "persistent", f"/data is {data}, expected persistent"

        console.expect(r"aether> ", STEP_TIMEOUT)
        console.send("status")
        kernel = console.expect(r"kernel:\s+(\S+)\r", STEP_TIMEOUT).group(1)
        memory = console.expect(r"memory:\s+(\d+) MiB used of (\d+) MiB\r", STEP_TIMEOUT)

        # DHCP runs in the background after READY; poll until the lease lands.
        address = None
        for _ in range(30):
            console.expect(r"aether> ", STEP_TIMEOUT)
            console.send("net")
            console.expect(r"lo\s+\S+\s+127\.0\.0\.1/8", STEP_TIMEOUT)
            try:
                address = console.expect(r"(\w+)\s+UP\s+(\d+\.\d+\.\d+\.\d+/\d+)\s", 2).group(2)
                break
            except TimeoutError:
                time.sleep(1)
        assert address, "no network interface obtained an address"

        console.expect(r"aether> ", STEP_TIMEOUT)
        console.send("nonsense")
        console.expect(r"unknown command 'nonsense'", STEP_TIMEOUT)

        # Write to /data, reboot, and read it back. The expected strings are
        # computed by the guest shell so that the echo of the typed command
        # can never satisfy the match.
        console.expect(r"aether> ", STEP_TIMEOUT)
        console.send("sh")
        console.send("echo persisted-$((6*7)) > /data/boot-test && sync && echo wrote-$((40+2))")
        console.expect(r"wrote-42\r", STEP_TIMEOUT)
        console.send("exit")
        console.expect(r"aether> ", STEP_TIMEOUT)
        console.send("reboot")
        console.expect(r"shutting down", STEP_TIMEOUT)
        again = console.expect(READY, BOOT_TIMEOUT[arch])
        assert again.group(3) == "persistent", "/data not persistent after reboot"
        console.expect(r"aether> ", STEP_TIMEOUT)
        console.send("sh")
        console.send("cat /data/boot-test")
        console.expect(r"persisted-42\r", STEP_TIMEOUT)
        console.send("exit")

        console.expect(r"aether> ", STEP_TIMEOUT)
        console.send("poweroff")
        console.expect(r"shutting down", STEP_TIMEOUT)
        code = console.proc.wait(timeout=STEP_TIMEOUT)
        assert code == 0, f"QEMU exited with {code}"
    except BaseException as error:
        console.proc.kill()
        print(console.log[-4000:])
        print(f"\nBOOT TEST FAILED ({arch}): {error!r}")
        return 1

    print(f"BOOT TEST PASSED ({arch})")
    print(f"  host            {host}")
    print(f"  kernel          {kernel}")
    print(f"  kernel to READY {kernel_boot}s")
    print(f"  QEMU start to READY (incl. firmware) {wall:.1f}s")
    print(f"  memory          {memory.group(1)} MiB used of {memory.group(2)} MiB")
    print(f"  address         {address}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
