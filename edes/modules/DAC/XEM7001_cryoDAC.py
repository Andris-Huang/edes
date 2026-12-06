#import sys
#sys.path.append("/home/electron/edes/edes/experiments/devices/FPGA/")
import ok

BITFILE = '/home/electron/edes/edes/modules/FPGA/projects/dac_scan_chain/build/dac_scan_chain.bit'
TI_CLK_HZ = 48e6


class Pin:
    """
    A pin on the XEM7001 board that can be turned on and off.
    """
    def __init__(self, num):
        self.number = num
        self.on = False
        

class Board:
    """
    A board with 16 pins that can be turned on and off as well as a pin that can read in. The pins are connected to a DAC.
    """
    def __init__(self, bitfile=BITFILE, configure=True):
        """configure=False attaches to the already-loaded design without reprogramming
        (reprogramming releases the pins, so avoid it while the chip is powered)."""
        self.binary = [0] * 16
        self.pins = [Pin(x) for x in range(16)]
        devices = ok.FrontPanelDevices()

        self.dev = devices.Open()
        if configure:
            self.dev.ConfigureFPGA(bitfile)
        self.dp = self.dev.GetFPGADataPortClassic()


    def turn_on(self, pin):
        self.binary[pin] = 1
        self.pins[pin].on = True
        self.update_pins()
    
    def turn_off(self, pin):
        self.binary[pin] = 0
        self.pins[pin].on = False
        self.update_pins()
    
    def update_pins(self):
        val = 0
        binary_string = "".join(map(str, self.binary))
        val = int(binary_string[::-1], 2)
        #print(bin(val))
        #print(binary_string, val)
        self.dp.SetWireInValue(0x03, val)
        self.dp.UpdateWireIns()
        
    def read(self):
        """Captured byte on WireOut 0x21 bits 9:2, LSB first."""
        self.dp.UpdateWireOuts()
        val = self.dp.GetWireOutValue(0x21)
        return format((val >> 2) & 0xFF, '08b')[::-1]

    def done(self):
        """True once all 128 bits have been shifted (WireOut 0x21 bit 15)."""
        self.dp.UpdateWireOuts()
        return bool(self.dp.GetWireOutValue(0x21) >> 15 & 1)

    EN_MODES = {'shift': 0, 'always': 1, 'follow_clk': 2}

    def static(self, scan_in=None, scan_clk=0, scan_en=0):
        """Hold the pins at fixed levels (WireIn 0x05); scan_in=None releases them."""
        val = 0 if scan_in is None else 0x8000 | scan_en << 2 | scan_clk << 1 | scan_in
        self.dp.SetWireInValue(0x05, val | getattr(self, 'en_mode', 0) << 4)
        self.dp.UpdateWireIns()

    def set_en_mode(self, mode):
        """scan_en when not static: 'shift' (high during each shift), 'always' (held high),
        'follow_clk' (copy of scan_clk). Takes effect on the next static(None)."""
        self.en_mode = self.EN_MODES[mode]

    def returned(self):
        """Live (scan_out, clk_ret, en_ret) levels on the FPGA inputs."""
        self.dp.UpdateWireOuts()
        val = self.dp.GetWireOutValue(0x22)
        return val & 1, val >> 1 & 1, val >> 2 & 1

    def last_shift_returns(self):
        """(returned scan_clk rising edges, returned scan_en high at every bit) of the last shift."""
        self.dp.UpdateWireOuts()
        return self.dp.GetWireOutValue(0x23), bool(self.dp.GetWireOutValue(0x22) >> 4 & 1)

    def set_scan_clk(self, freq):
        """Set the scan_clk frequency (Hz) via the half period on WireIn 0x04."""
        half = int(round(TI_CLK_HZ / (2 * freq)))
        if not 4 <= half <= 0xFFFF:
            raise ValueError(f"scan_clk {freq} Hz out of range")
        self.dp.SetWireInValue(0x04, half)
        self.dp.UpdateWireIns()
        return TI_CLK_HZ / (2 * half)
    
    def all_off(self, excluding = []):
        for pin in range(16):
            if pin not in excluding:
                self.turn_off(pin)
    

if __name__ == "__main__":
    board = Board() 
    