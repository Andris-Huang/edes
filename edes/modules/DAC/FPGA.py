from XEM7001_cryoDAC import *
import time

FULL_SCALE = 1.8   # DAC full scale = its 1.8 V supply


class FPGA:
    def __init__(self, bitfile=BITFILE, configure=True):
         self.binary = [0] * 128
         self.board = Board(bitfile, configure)
         self.restart()
    def restart(self):
        self.board.all_off()
        self.board.turn_on(10)
        time.sleep(1)
        self.board.turn_off(10)
    def set_code(self, pin, code, even=False):
        """Put a 16-bit code on DAC channel `pin` (0-7). Channel c occupies stream bits
        [16c, 16c+16), sent LSB first (ch0 is shifted first and ends deepest in the chain).
        even=True clears the LSB: with ch0's LSB at 0, a flushed load (send(flush=True)) never
        switches scan_out, which kicks the chain one extra shift (cryo-DAC, 2026-11-06)."""
        if not 0 <= pin <= 7:
            raise Exception("Pin is invalid")
        if not 0 <= code <= 0xFFFF:
            raise Exception("Code is invalid")
        if even:
            code &= 0xFFFE
        self.binary[pin*16:pin*16+16] = [(code >> k) & 1 for k in range(16)]
        return self.binary

    def set_voltage(self, pin, voltage, full_scale=FULL_SCALE):
        """16-bit R-2R DAC: V = code / 2**16 * full_scale (full scale = the 1.8 V DAC supply)."""
        if voltage > full_scale or voltage < 0:
            raise Exception("Voltage is invalid")
        return self.set_code(pin, min(int(round(voltage / full_scale * 2**16)), 0xFFFF))

    def pin_off(self, pin):
        self.set_voltage(pin, 0)

    def all_off(self):
         for i in range(8):
              self.pin_off(i)
    def send(self, flush=False):
        """Shift self.binary into the chain, then latch it into the DAC.
        flush=True first shifts 128 zeros through (no latch). On the cryo-DAC every scan_out
        transition clocks the chain one extra time, so the old contents leaving during a load
        corrupt it; after a zero flush nothing but ch0's LSB can switch scan_out (2026-11-06)."""
        if flush:
            word = list(self.binary)
            self.binary[:] = [0] * 128
            self._shift()
            self.binary[:] = word
        self._shift()
        self.latch()

    def _shift(self):
        parity = True
        self.board.all_off()
        self.board.turn_on(10)
        time.sleep(0.1)
        self.board.turn_off(10)
        for x in range(16):
            while self.board.read()[0] == 1:
                print("wait")
                continue
            self.board.all_off([0, 10])
            slice = self.binary[x*8:x*8+8]
            #print("slice:"+str(slice))
            for i,s in enumerate(slice):
                if int(s):
                    self.board.turn_on(i+1)
            if parity:
                self.board.turn_on(0)
            else:
                self.board.turn_off(0)
            parity = not parity
        t0 = time.time()
        while not self.board.done():
            if time.time() - t0 > 2:
                raise TimeoutError("FPGA did not finish shifting the scan chain")
            time.sleep(0.001)

    def latch(self):
        """Pulse scan_en with no scan_clk edges. The DAC copies the chain into its output
        register on the scan_en rising edge, so without this it would show the previous load."""
        self.board.static(0, 0, 1)
        time.sleep(0.01)
        self.board.static(0, 0, 0)
        time.sleep(0.01)
        self.board.static(None)
    def read(self):
        parity = True
        bits_out = []
        for x in range(16):
            #print(board.read())
            if parity:
                self.board.turn_on(9)
            else:
                self.board.turn_off(9)
            parity = not parity
            slice = self.board.read()
            bits_out.append("".join(map(str, slice)))
        return bits_out