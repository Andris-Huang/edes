import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as spc
from tqdm import trange
import scipy as sp

########## Constants ##########
qe = -spc.e
e = spc.e
m = spc.m_e
kB = spc.k


########## Plotting functions for laziness ##########

def big_plt_font():
    """
    plt.rcParams.update({'font.size': 14,
                         'lines.markersize': 12,
                         'lines.linewidth': 2.5,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2})
    """
    plt.rcParams.update({'font.size': 14,
                         'lines.markersize': 12,
                         'lines.linewidth': 2.5,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2})

def hollow_plt_font(): 
    plt.rcParams.update({'font.size': 14,
                         'lines.markersize': 9,
                         'lines.linewidth': 2.5,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2, 
                         'lines.marker': 'o', 
                         'lines.markeredgewidth': 2,
                         'lines.markerfacecolor': 'none'})
    


def plot(x, y, *args, xlabel=None, ylabel=None, title=None, **kwargs):
    plt.plot(x, y, *args, **kwargs)
    plt.grid(True)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    if "label" in kwargs: 
        plt.legend()

def plot_ax(ax, x, y, *args, xlabel=None, ylabel=None, title=None, **kwargs):
    ax.plot(x, y, *args, **kwargs)
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if "label" in kwargs: 
        ax.legend()

def plot_errbar(x, y, yerr, xerr=None, *args, xlabel=None, ylabel=None, title=None, **kwargs):
    plt.errorbar(x, y, yerr, xerr=xerr, *args, **kwargs)
    plt.grid(True)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    
def plot_ax_errbar(ax, x, y, yerr, xerr=None, *args, xlabel=None, ylabel=None, title=None, **kwargs):
    ax.errorbar(x, y, yerr, xerr=xerr, *args, **kwargs)
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

def plot_power_spectrum(freq, ideal_ps, real_ps):
    """
    Plots the power spectrum in dBm of an ideal signal
    and realistic signal side by side.
    """
    fig, ax = plt.subplots(ncols=2, figsize=(13, 5))
    plot_ax(ax[0], freq/1e6, ideal_ps, xlabel='Frequency (MHz)', ylabel='Power Spectrum (dBm)', title='Ideal Spectrum')
    plot_ax(ax[1], freq/1e6, real_ps, xlabel='Frequency (MHz)', title='Real Spectrum')



########## Circuit basics functions ##########

def parallel(a, b):
    """
    The parallel impedance of two individual impedances
    """
    return 1/(1/a+1/b)

def W_to_dBm(W):
    return 10*np.log10(1000*W)

def dBm_to_W(dBm):
    return 10**(dBm/10)/1000

def dB_to_frac(dB):
    return 10**(dB/10)

def frac_to_dB(frac):
    return 10*np.log10(frac)

def voltage_noise_to_dBm(V, BW_meas=100, Z_meas=50):
    """
    V/sqrt(Hz) to dBm converter

    Parameters
    ----------
    V : [V/sqrt(Hz)]
        Voltage noise
    BW_meas : [Hz]
        measurement bandwidth, in Hz
    Z_measure : [Ohm]
        measurement impedance, in Ohm

    Returns
    -------
    Noise power in dBm
    """
    return W_to_dBm((V)**2*BW_meas/Z_meas)


########## Additional useful functions ##########
def find_width(x, y, threshold=0.5):
    """
    Find the width of a signal, width is defined as the
    distance between two locations where the corresponding
    y values are equal to threshold. If y has range between 
    0 and 1, and threshold is set to 0.5, then this finds
    the full-width-half-maximum.
    """
    i_min = np.argmin(y)
    i_max1 = np.argmax(y[:i_min])
    i_max2 = np.argmax(y[i_min:])+i_min
    i_thres1 = np.argmin(abs(y[i_max1:i_min]-threshold)) + i_max1
    i_thres2 = np.argmin(abs(y[i_min:i_max2]-threshold)) + i_min
    return x[i_thres2] - x[i_thres1]

def moving_avg(y, window, display_progress=True):
    """
    Calculate the moving average of y values based on the specified window size.
    
    Parameters
    ----------
        x (list or numpy array): The x values.
        y (list or numpy array): The y values.
        window (int): The size of the moving average window.
        
    Returns
    -------
        The moving average of y values.
    """
    moving_avg = []
    for i in trange(len(y), desc='Measuring Signal', disable=(not display_progress)):
        if i >= window - 1:
            avg = sum(y[i - window + 1:i + 1]) / window
            moving_avg.append(avg)
        else:
            moving_avg.append(sum(y[:i + 1])/(i+1))
    return np.array(moving_avg)


########## Functions for LC circuits, particularly for electron and the tank circuit ##########
def le(d, n, m=m, e=e):
    """
    equivalent inductance of electron

    Parameters
    ----------
    d : [m]
        Effective distance
    n : int
        Number of electrons
    """
    return m*d**2/e**2/n

def ce(omega, l, m=m, e=e):
    """
    equivalent capacitance of electron, calculated based on electron inductance

    Parameters
    ----------
    omega : [rad/s]
        Motional frequency of the electron, in angular frequency
    l : [H]
        Equivalent inductance of the electron
    """
    return 1/(omega**2*l)

def get_lc(d, n, omega, m=m, e=e):
    """
    Get the equivalent lc values of the electron

    Parameters
    ----------
    d : [m]
        Effective distance
    n : int
        Number of electrons
    omega : [rad/s]
        Motional frequency of the electron, in angular frequency

    Returns
    -------
    l : [H]
        Equivalent inductance of the electron
    c : [F]
        Equivalent capacitance of the electron
    """
    l = le(d, n, m, e)
    c = ce(omega, l, m, e)
    return l, c

def Rt(Q, Z0):
    """
    The equivalent lumped real impedance of 
    the tank circuit
    """
    return Q*Z0

def Ct(omega, Q, R):
    """
    The equivalent capacitance of the tank circuit
    """
    return Q/(omega*R)

def Lt(omega, Q, R):
    """
    The equivalent inductance of the tank circuit
    """
    return R/(omega*Q)

def get_RLC(Q, Z0, omega):
    """
    Get the equivalent RLC values of the tank circuit
    given the Q, Z0, and resonant frequency.
    
    Parameters
    ----------
    Q : float
        Quality factor
    Z0 : [Ohm]
        Characteristic impedance of the tank circuit,
        or equivalently Z0 = sqrt(L/C)
    omega : [rad/s]
        Resonant frequency of the tank circuit, 
        in angular frequency

    Returns
    -------
    R : [Ohm]
        Equivalent real impedance of the tank circuit
    L : [H]
        Equivalent inductance
    C : [F]
        Equivalent capcitance
    """
    R = Rt(Q, Z0)
    L = Lt(omega, Q, R)
    C = Ct(omega, Q, R)
    return R, L, C


########## Circuit elements ##########
class Component:
    """
    Base class for a circuit component used. Has some 
    common functions needed for all circuit elements.
    """
    def __init__(self, name='Device', **kwargs):
        self.name = name
        for key in kwargs:
            setattr(self, key, kwargs[key])
    
    def H(self, omega):
        """
        Transfer function or frequency resoponse.
        V_out(omega) = H(omega)V_in(omega)
        
        Parameters
        ----------
        omega : ndarray
            Angular frequency.
        
        Returns
        -------
        H : ndarrar
            Linear circuit frequency response.
        """
        raise NotImplementedError
    
    def H_mag(self, omega):
        """
        Returns the magnitude of the frequency response.
        """
        return abs(self.H(omega))
    
    def get_noise(self, f):
        """
        Returns the power spectral density of the noise
        generated by the device.
        """
        return 0

    def white_noise(self, f, PSD):
        """
        Generate random white noise in freq domain 
        based on the length of f and the variance PSD.
        """
        return PSD * np.random.normal(1, 1, np.shape(f))
    
    def __call__(self, f, signal):
        """
        Returns the magnitude square of the output siganl given 
        input signal and frequencies.
        
        Parameters
        ----------
        f : ndarray
            Frequency in Hz
        signal : ndarray
            Values of the signal
        
        Returns
        -------
        V2_out : ndarray
            The magnitude of the output signal. Default assumes 
            linear frequency response, hence 
            |V_out|^2 = |H(omega)|^2 |V_in|^2
        noise : ndarray
            The noise psd of a given device.
        """
        omega = 2*np.pi*f
        return abs(signal)*self.H_mag(omega)**2


class BandPassFilter(Component):
    def __init__(self, omega_0, Q, name='BPF'):
        """
        A band-pass filter.
        
        Parameters
        ----------
        omega_0 : [rad/s]
            Resonant frequency of the filter, in angular frequency
        Q : float
            Quality factor
        """
        super().__init__(name=name, omega_0=omega_0, Q=Q)
    
    def H(self, omega):
        s = 1j*omega
        Q = self.Q
        omega_0 = self.omega_0
        return omega_0/Q*s/(s**2+omega_0/Q*s+omega_0**2)


class SpectrumAnalyzer(Component):
    def __init__(self, noise_psd, BW_measurement, Z_measurement, 
                 display_progress=True, name='Spectrum Analyzer'):
        """
        A spectrum analyzer that measures the power spectrum in dBm
        and averages the signal through a moving average filter of 
        a window size defined by measurement bandwidth.

        Parameters
        ----------
        BW_measurement : [Hz]
            Measurement bandwidth of the spectrum analyzer
        Z_measurement : [Ohm]
            The measurement impedance of the spectrum analyzer
        noise_floor : [V^2/Hz]
            The noise power spectral density of the spectrum analyzer
        display_progress : bool
            Whether to display a progress bar when doing 
            moving average on the signal
        """
        super().__init__(name=name, noise_psd=noise_psd, 
                         Z_measurement=Z_measurement, 
                         BW_measurement=BW_measurement,
                         display_progress=display_progress)

    def __call__(self, f, signal):
        window_size = int(self.BW_measurement/(f[1]-f[0]))
        noise_floor = self.white_noise(f, self.noise_psd)
        output_signal = (signal + noise_floor)*self.BW_measurement/self.Z_measurement  # Power spectrum
        self.noise_floor = W_to_dBm(noise_floor*self.BW_measurement)
        if window_size <= 1:
            return W_to_dBm(output_signal)
        else:
            return W_to_dBm(moving_avg(output_signal, window_size, display_progress=self.display_progress))

            
class HarmonicElectron(Component):
    def __init__(self, n, d, omega, m=m, e=e, name='Electron'):
        """
        A harmonic electron modeled as a series-lc circuit. Can
        use electron.l and electron.c to see the value of equivalent
        l and c after initializing
            electron = HarmonicElectron(n, d, omega, m, e)
        Use electron.get_I(A) to get the image current of given electron(s)
        at a given motional amplitude A.
        
        Parameters
        ----------
        n : int
            Number of electrons 
        d : [m]
            Effective distance
        omega : [rad/s]
            Motional frequency of the electron, in angular frequency
        m : [kg]
            Mass of electron
        e : [c]
            Magnitude of the charge of electron
        """
        super().__init__(name=name, n=n, d=d, omega=omega, m=m, e=e)
        self.l, self.c = get_lc(d, n, omega, m, e)

    def get_lc(self):
        return self.l, self.c

    def get_I(self, A=None, T=300): 
        """
        Get the induced image current at a given motional amplitude A
        """
        if A is not None:
            return self.n*self.e*A*self.omega / self.d
        else: 
            return self.n*self.e*np.sqrt(kB*T/self.m) / self.d

        
class TankCircuit(Component):
    def __init__(self, Q, Z0, omega_0, T=4, name='TankCircuit'):
        """
        Tank circuit.

        Parameters
        ----------
        Q : int
            Quality factor of tank circuit
        Z0 : [Ohm]
            Characteristic impedance of the tank circuit
        omega_0 : [rad/s]
            Resonant frequency of the tank circuit, 
            in angular frequency
        """
        super().__init__(name=name, Q=Q, Z0=Z0, omega_0=omega_0, T=T)
        self.R, self.L, self.C = get_RLC(Q, Z0, omega_0)
        self.T = T

    def get_RLC(self):
        return self.R, self.L, self.C

    def get_noise(self, f):
        """
        Returns the power spectral density of the noise.
        """
        PSD = 4*kB*self.T*self.R
        return self.white_noise(f, PSD)

        
class HarmonicElectronCoupledTank(Component):
    def __init__(self, n, d, Q, Z0, omega_0, omega_z, 
                 m=m, e=e, T=4, name='Electron'):
        super().__init__(name=name, n=n, d=d, Q=Q, Z0=Z0,
                         omega_0=omega_0, omega_z=omega_z,
                         T=T, m=m, e=e)
        """
        Initializing a series lc (electron) coupled to a parallel RLC (tank circuit)
        circuit, see Wineland 1975.
        
        Parameters
        ----------
        n : int
            Number of electrons 
        d : [m]
            Effective distance
        m : [kg]
            Mass of electron
        e : [c]
            Magnitude of the charge of electron
        Q : int
            Quality factor of tank circuit
        Z0 : [Ohm]
            Characteristic impedance of the tank circuit
        omega_0 : [rad/s]
            Resonant frequency of the tank circuit, 
            in angular frequency
        omega_z : [rad/s]
            Motional frequency of the electron, in angular frequency
        T : [K]
            Temperature of the tank circuit
        """
        self.Electron = HarmonicElectron(n, d, omega_z, m, e, name)
        self.TankCircuit = TankCircuit(Q, Z0, omega_0, T, name)
        self.R, self.L, self.C = self.TankCircuit.get_RLC()
        self.l, self.c = self.Electron.get_lc()

    def H(self, omega):
        '''
        series lc (electron) coupled to a parallel RLC (tank circuit) circuit, see Wineland 1975
        '''
        s = 1j*omega
        s = 1j*omega
        Zl = s*self.l
        ZL = s*self.L
        Zc = 1/(s*self.c)
        ZC = 1/(s*self.C)
        R = self.R
        
        Zlc = parallel( (Zl+Zc), parallel(ZL, ZC) )
        return Zlc / (Zlc+R)

        
class ElectronCoupledToTank(Component):
    def __init__(self, Electron, TankCircuit, name='Tank Circuit'):
        """
        Initializing a circuit where an Electron is coupled to a TankCircuit.
        This differ from the HarmoincElectronCoupledTank component as the 
        current component directly passes in Electron and TankCircuit as arguments,
        so they need to be already initialized elsewhere.
        """
        super().__init__(name=name, Electron=Electron, TankCircuit=TankCircuit)
        self.Electron = Electron
        self.TankCircuit = TankCircuit
        self.l, self.c = Electron.get_lc()
        self.R, self.L, self.C = TankCircuit.get_RLC()

    def H(self, omega):
        s = 1j*omega
        s = 1j*omega
        Zl = s*self.l
        ZL = s*self.L
        Zc = 1/(s*self.c)
        ZC = 1/(s*self.C)
        R = self.R
        
        Zlc = parallel( (Zl+Zc), parallel(ZL, ZC) )
        return Zlc / (Zlc+R)

    def get_coupling_freq(self): 
        """
        Return the coupling strength between the electron and tank circuit in units
        of [Hz].
        """
        return self.Electron.e**2 * self.R / (self.Electron.m * self.Electron.d**2) / (2*np.pi)

    def get_cooling_time(self):
        """
        Return the cooling time constant in units of [s].
        """
        return (self.Electron.m * self.Electron.d**2) / (self.Electron.e**2 * self.R)


class Amplifier(Component):
    def __init__(self, gain, voltage_noise, name='Amplifier'):
        """
        A generic amplifier.
        
        Parameters
        ----------
        gain : [Decimal]
            Gain factor of the amplifier, NOT in dB
        voltage_noise : [V/sqrt(Hz)]
            The voltage noise spectral density. The power spectral
            density (PSD) can be obtained by voltage_noise^2 (V^2/Hz)
        """
        super().__init__(name=name, gain=gain, voltage_noise=voltage_noise)

    def get_noise(self, f):
        psd = self.voltage_noise**2
        return self.white_noise(f, psd)

    def __call__(self, f, signal):
        """
        We here assumes the noise is input-referred, so the signal and noise
        will both be amplified by the gain.
        """
        noise = self.get_noise(f)
        return self.gain**2 * (signal + noise)

        
class DetectionSetup(Component):
    def __init__(self, BW_measurement, Z_measurement, noise_floor, 
                 display_progress=False, name='DetectionSetup', 
                 **kwargs):
        """
        A detection setup base class. We here setup two spectrum analyzers
        as a comparison, one with a given noise floor and the other without.
        This can inform us whether the signal is above the realistic noise floor
        of the measurement device.
        """
        super().__init__(name=name, BW_measurement=BW_measurement, 
                         Z_measurement=Z_measurement, **kwargs)
        self.spectrum_analyzer = SpectrumAnalyzer(noise_floor, BW_measurement, Z_measurement, 
                                                  display_progress=display_progress)
        self.noiseless_spectrum_analyzer = SpectrumAnalyzer(0, BW_measurement, Z_measurement, 
                                                            display_progress=False)
        
    def measure_spectrum(self, freq, psd_signal):
        """
        Measure the power spectrum of the signal using a spectrum analyzer
        with a defined noise floor and an ideal spectum analyzer with 0 noise.
        """
        ideal_spectrum = self.noiseless_spectrum_analyzer(freq, psd_signal)
        real_spectrum = self.spectrum_analyzer(freq, psd_signal)
        return ideal_spectrum, real_spectrum
        

class AnharmonicElectronSetup(DetectionSetup):
    def __init__(self, n, d, Q, Z0, f0, fz_0, delta_fz, T, 
                 BW_measurement, Z_measurement, noise_floor, 
                 N_average, m=m, e=e,
                 devices=[],
                 display_progress=False, 
		         display_averaging=False,
                 name='AnharmonicElectron'):
        """
        The electron coupled to a tank circuit, with a sequence of devices
        applied in series to the signal after tank circuit. A finite width
        is assumed and the electron's motional spectrum has a Gaussian 
        distribution with width delta_fz (std = delta_fz/2).

        Parameters
        ----------
        n : int
            Number of electrons 
        d : [m]
            Effective distance
        m : [kg]
            Mass of electron
        e : [c]
            Magnitude of the charge of electron
        Q : int
            Quality factor of tank circuit
        Z0 : [Ohm]
            Characteristic impedance of the tank circuit
        f0 : [Hz]
            Resonant frequency of the tank circuit, 
            in Hz (NOT angular freq)
        fz_0 : [Hz]
            Motional frequency of the electron (resonant 
            freq of the series lc), in Hz (NOT angular freq)
        delta_fz : [Hz]
            Width of the motional frequency of the electron,
            where the motional frequency is assumed to have a
            Gaussian distribution with std = width/2
        T : [K]
            Temperature of the tank circuit
        BW_measurement : [Hz]
            Measurement bandwidth of the spectrum analyzer
        Z_measurement : [Ohm]
            The measurement impedance of the spectrum analyzer
        noise_floor : [V^2/Hz]
            The noise power spectral density of the spectrum analyzer
        N_average : int
            The number of shots to take and do averaging on
        devices : list
            A list of devices in the detection setup, e.g. 
            amplifiers, filters, etc.
        display_progress : bool
            Whether to display a progress bar when doing 
            moving average on the signal
	display_averaging : bool
	    Whether to display the progress bar when doing the
	    averaging of all frequency runs
        """
        super().__init__(BW_measurement, Z_measurement, noise_floor, 
                         name=name, n=n, d=d, Q=Q, Z0=Z0, f0=f0, 
                         fz_0=fz_0, delta_fz=delta_fz, 
                         m=m, e=e, T=T, N_average=N_average,
                         display_progress=display_progress)
        self.devices = devices
        self.tank_circuit = TankCircuit(Q, Z0, 2*np.pi*f0, T)
        self.display_averaging = display_averaging

    def __call__(self, freq):
        output_ideal_spectrum = np.zeros(np.shape(freq))
        output_real_spectrum = np.zeros(np.shape(freq))

        delta_fz = self.delta_fz
        N_average = self.N_average
        n = self.n
        d = self.d
        m = self.m
        e = self.e
        delta_fz = self.delta_fz
        fz_0 = self.fz_0
        tank_circuit = self.tank_circuit

        std = delta_fz/2
        all_fz = fz_0 + np.linspace(-3*std, 3*std, N_average)
        Pz = sp.stats.norm.pdf((all_fz-fz_0)/delta_fz)
        Pz_norm = Pz / np.sum(Pz)
        
        for idx in trange(len(all_fz), disable=(not self.display_averaging)):
            fz = all_fz[idx]
            electron = HarmonicElectron(n, d, 2*np.pi*fz, m, e)
            electron_trap = ElectronCoupledToTank(electron, tank_circuit)
            
            psd_input = tank_circuit.get_noise(freq)
            psd_signal = electron_trap(freq, psd_input)
            
            for device in self.devices:
                psd_signal = device(freq, psd_signal)
            
            ideal_ps, real_ps = self.measure_spectrum(freq, psd_signal)
            output_ideal_spectrum += dBm_to_W(ideal_ps) * Pz_norm[idx]
            output_real_spectrum += dBm_to_W(real_ps) * Pz_norm[idx]
        return W_to_dBm(output_ideal_spectrum), W_to_dBm(output_real_spectrum)

class AnharmonicElectron(HarmonicElectron): 
    def __init__(self, n, d, omega, Qe, Te=4, m=m, e=e, name='Hot_electron'): 
        super().__init__(n, d, omega, m=m, e=e, name=name) 
        self.r = np.sqrt(self.l/self.c) / Qe 
        self.Qe = Qe 
        self.Te = Te 

    def get_noise(self, f): 
        PSD = 4*kB*self.Te*self.r
        return self.white_noise(f, PSD)

    def get_rlc(self): 
        return self.r, self.l, self.c

class TankCircuitPinMatchedAmp(TankCircuit): 
    def __init__(self, Q, Z0, omega_0, Cc, ZL, Tr=4, Ta=4, name='TankCircuit'): 
        super().__init__(Q, Z0, omega_0, T=Tr) 
        self.T = Tr 
        self.Tr = Tr 
        self.Ta = Ta 
        self.Cc = Cc 
        self.Zload = ZL 

    def get_noise_tank(self, f): 
        return super().get_noise(f) 

    def get_noise_amp(self, f): 
        PSD = 4*kB*self.Ta*self.Zload
        return self.white_noise(f, PSD)

class TankCircuitAbstractMatched(TankCircuit): 
    def __init__(self, Q, Z0, omega_0, match_loss, ZL, Tr=4, Ta=4, name='TankCircuit'): 
        super().__init__(Q, Z0, omega_0, T=Tr) 
        self.T = Tr 
        self.Tr = Tr 
        self.Ta = Ta 
        self.match_loss = match_loss 
        self.Zload = ZL 

    def get_noise_tank(self, f): 
        return super().get_noise(f)

    def get_noise_amp(self, f): 
        PSD = 4*kB*self.Ta*self.Zload
        return self.white_noise(f, PSD)

class AnharmonicElectronCoupledTankWithMatch(Component): 
    def __init__(self, n, d, Qr, Qe, Z0, omega_0, omega_z, matching_loss,
                 m=m, e=e, Tr=4, Te=4, Ta=4, ZL=50,
                 corr_amp=0, corr_phase=0, tilt_dB_per_MHz=0,
                 name='Electron'):
        """
        A damped (finite Qe) electron coupled to a parallel RLC tank circuit,
        read out through a lossy match into an amplifier.

        corr_amp, corr_phase : float
            Amplitude and phase of the amplifier noise that is correlated with
            the tank response (amplifier back-action seen through Hr). 0 = none.
        tilt_dB_per_MHz : float
            Linear gain slope of the readout chain about omega_0, in dB/MHz.
        """
        super().__init__(name=name, n=n, d=d, Qe=Qe, Qr=Qr, Z0=Z0,
                         omega_0=omega_0, omega_z=omega_z, matching_loss=matching_loss,
                         Tr=Tr, Te=Te, Ta=Ta, ZL=ZL, m=m, e=e)
        self.Electron = AnharmonicElectron(n, d, omega_z, Qe, Te, m, e, name)
        self.TankCircuit = TankCircuitAbstractMatched(Qr, Z0, omega_0, matching_loss, ZL, 
                                                    Tr, Ta, name)
        self.R, self.L, self.C = self.TankCircuit.get_RLC()
        self.r, self.l, self.c = self.Electron.get_rlc()
        self.corr_amp = corr_amp
        self.corr_phase = corr_phase
        self.tilt = tilt_dB_per_MHz
        
    def Hr(self, omega):
        '''
        series rlc (electron) coupled to a parallel RLC (tank circuit) 
        circuit, see Wineland 1975
        '''
        s = 1j*omega
        Z_ele = self.r + s*self.l + 1/(s*self.c)
        # sum admittances rather than nesting parallel(): parallel(ZL, ZC)
        # divides by zero exactly on the tank resonance
        Zlc = 1/(1/Z_ele + 1/(s*self.L) + s*self.C)
        return (Zlc / (Zlc+self.R))
    

    def He(self, omega): 
        s = 1j*omega
        Z_tank = 1/(1/self.R + 1/(s*self.L) + s*self.C)
        Z_ele = self.r + s*self.l + 1/(s*self.c)
        return (Z_tank / (Z_tank+Z_ele))

    def Hamp(self, omega):
        """
        Response of the amplifier noise, including the part correlated
        with the tank response.
        """
        return 1 + self.corr_amp*np.exp(1j*self.corr_phase)*self.Hr(omega)

    def gain_tilt(self, omega):
        return 10**(self.tilt*(omega - self.omega_0)/(2*np.pi*1e6)/10)

    def _combine(self, omega, ele_noise, tank_noise, amp_noise):
        return self.gain_tilt(omega) * (
            (abs(self.He(omega))**2 * abs(ele_noise) +
             abs(self.Hr(omega))**2 * abs(tank_noise)) / self.matching_loss +
            abs(self.Hamp(omega))**2 * abs(amp_noise))

    def __call__(self, freq): 
        """
        One noisy realisation of the output PSD [V^2/Hz].
        """
        tank_noise = self.TankCircuit.get_noise_tank(freq)
        amp_noise = self.TankCircuit.get_noise_amp(freq)
        ele_noise = self.Electron.get_noise(freq)
        return self._combine(2*np.pi*freq, ele_noise, tank_noise, amp_noise)

    def psd(self, freq):
        """
        The expected (noise-free) output PSD [V^2/Hz]: the same as __call__
        with every Johnson source at its mean 4 kB T R instead of a random
        draw, so it can be used as a deterministic fit model.
        """
        tank_noise = 4*kB*self.Tr*self.R
        amp_noise = 4*kB*self.Ta*self.ZL
        ele_noise = 4*kB*self.Te*self.r
        return self._combine(2*np.pi*np.asarray(freq, float),
                             ele_noise, tank_noise, amp_noise)


class HotElectronSetup(DetectionSetup):
    def __init__(self, n, d, Qr, Qe, matching_loss, Z0, f0, fz_0, 
                 Te, Tr, Ta,
                 BW_measurement, Z_measurement, noise_floor, 
                 N_average, m=m, e=e,
                 devices=[],
                 display_progress=False, 
		         display_averaging=False,
                 corr_amp=0, corr_phase=0, tilt_dB_per_MHz=0,
                 name='AnharmonicElectron'):
        
        super().__init__(BW_measurement, Z_measurement, noise_floor, 
                         name=name, n=n, d=d, Qr=Qr, Z0=Z0, f0=f0, 
                         fz_0=fz_0, Qe=Qe, Tr=Tr, Ta=Ta,
                         m=m, e=e, Te=Te, N_average=N_average,
                         display_progress=display_progress)
        self.devices = devices
        self.electron = AnharmonicElectronCoupledTankWithMatch(
                            n, d, Qr, Qe, Z0, 
                            2*np.pi*f0, 2*np.pi*fz_0, matching_loss,
                            m=m, e=e, Tr=Tr, Te=Te, Ta=Ta, ZL=Z_measurement,
                            corr_amp=corr_amp, corr_phase=corr_phase,
                            tilt_dB_per_MHz=tilt_dB_per_MHz)
        self.display_averaging = display_averaging

    def __call__(self, freq):
        spectrum = np.zeros(np.shape(freq))
        N_average = self.N_average
        
        for idx in trange(N_average, disable=(not self.display_averaging)):
            psd_signal = self.electron(freq)
                
            for device in self.devices:
                psd_signal = device(freq, psd_signal)
            
            ideal_ps, real_ps = self.measure_spectrum(freq, psd_signal)
            spectrum += dBm_to_W(real_ps) / N_average
        return W_to_dBm(spectrum)

    def expected_spectrum(self, freq):
        """
        The expected power spectrum [dBm] in the measurement bandwidth,
        without the random draws of __call__ (see
        AnharmonicElectronCoupledTankWithMatch.psd).
        """
        psd_signal = self.electron.psd(freq)
        for device in self.devices:
            psd_signal = device(freq, psd_signal)
        return W_to_dBm(psd_signal*self.BW_measurement/self.Z_measurement)


########## Hot electron spectrum model and fitting ##########
# Fixed circuit parameters of the 3-layer trap readout. Anything here can be
# overridden through the **model_kw of the model / fit functions below.
HOT_ELECTRON_MODEL_DEFAULTS = dict(f0=175.7e6,       # tank resonance [Hz]
                                   Cr=2.97e-12,      # tank capacitance [F]
                                   d=4.8e-3,         # effective distance [m]
                                   Tr=10,            # tank temperature [K]
                                   matching_loss=1,  # match loss (linear)
                                   Z_measurement=50) # load / readout [Ohm]

NOISE_MODEL_PARAMS = ('Ta', 'gain_dB', 'Qr', 'corr_amp', 'corr_phase', 'tilt_dB_per_MHz',
                      'f0_MHz')
SIGNAL_MODEL_PARAMS = ('n', 'Te', 'fz_MHz', 'Qe')

NOISE_FIT_P0 = [55, 103, 300, 1, 0, 0, 175.7]
NOISE_FIT_LO = [1, 1, 100, 0, -np.pi, -0.2, 165.7]
NOISE_FIT_HI = [1000, 120, 1000, 20, np.pi, 0.2, 185.7]
SIGNAL_FIT_P0 = [1e4, 300, 175.7, 15]
SIGNAL_FIT_LO = [1e3, 100, 100, 1]
SIGNAL_FIT_HI = [1e6, 1000, 300, 1000]


def hot_electron_spectrum_dbm(freq, n, Te, fz, Qe, Ta, gain_dB, Qr,
                              corr_amp=0, corr_phase=0, tilt_dB_per_MHz=0,
                              f0_MHz=None, rbw=5e3, **model_kw):
    """
    Expected power spectrum [dBm per rbw] of n electrons at temperature Te,
    motional frequency fz [Hz] and quality factor Qe, coupled to the tank
    and read out through an amplifier of noise temperature Ta and gain gain_dB.

    f0_MHz is the tank resonance [MHz]; None takes model_kw / the default f0.
    rbw [Hz] is the resolution bandwidth of the measured spectrum, so the
    model is on the same per-bin power scale as the data. model_kw
    overrides HOT_ELECTRON_MODEL_DEFAULTS.
    """
    p = dict(HOT_ELECTRON_MODEL_DEFAULTS, **model_kw)
    f0 = p['f0'] if f0_MHz is None else f0_MHz*1e6
    Z0 = 1/(2*np.pi*f0*p['Cr'])
    circuit = AnharmonicElectronCoupledTankWithMatch(
        n, p['d'], Qr, Qe, Z0, 2*np.pi*f0, 2*np.pi*fz, p['matching_loss'],
        Tr=p['Tr'], Te=Te, Ta=Ta, ZL=p['Z_measurement'],
        corr_amp=corr_amp, corr_phase=corr_phase, tilt_dB_per_MHz=tilt_dB_per_MHz)
    psd = circuit.psd(freq) * 10**(gain_dB/10)
    return W_to_dBm(psd*rbw/p['Z_measurement'])


def hot_electron_noise_dbm(freq, Ta, gain_dB, Qr, corr_amp=0, corr_phase=0,
                           tilt_dB_per_MHz=0, f0_MHz=None, rbw=5e3, **model_kw):
    """
    Background (no electron) spectrum [dBm]: the tank Johnson noise and the
    amplifier noise. The electron is replaced by a single, fully damped
    (Qe = 1), cold one detuned from the tank, which leaves the circuit unloaded.
    Parameters are NOISE_MODEL_PARAMS.
    """
    return hot_electron_spectrum_dbm(freq, 1, 0.1, 170.7e6, 1, Ta, gain_dB, Qr,
                                     corr_amp, corr_phase, tilt_dB_per_MHz,
                                     f0_MHz, rbw=rbw, **model_kw)


def hot_electron_signal_dbm(freq, n, Te, fz_MHz, Qe, *noise_params, rbw=5e3,
                            **model_kw):
    """
    Spectrum [dBm] with electrons loaded. The fit parameters are
    SIGNAL_MODEL_PARAMS (note fz in MHz); noise_params are the
    NOISE_MODEL_PARAMS from a background fit, held fixed.
    """
    return hot_electron_spectrum_dbm(freq, n, Te, fz_MHz*1e6, Qe, *noise_params,
                                     rbw=rbw, **model_kw)


def fit_db(model, freq, P, p0, lo, hi, model_in_db=True, data_in_db=True,
           n_restarts=0, seed=0):
    """
    Least-squares fit of a spectrum in dB.

    n_restarts > 0 first runs a global differential-evolution search over the
    bounds (that many generations) and starts curve_fit from its result.

    Returns
    -------
    popt, perr, pcov, rms
        rms is the residual rms in dB.
    """
    from scipy.optimize import curve_fit, differential_evolution
    freq = np.asarray(freq, float)
    y = np.asarray(P, float)
    if not data_in_db:
        y = 10*np.log10(y)
    good = np.isfinite(y)
    freq, y = freq[good], y[good]

    p0 = np.asarray(p0, float)
    lo = np.broadcast_to(np.asarray(lo, float), p0.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, float), p0.shape).copy()

    def f_db(x, *p):
        m = np.asarray(model(x, *p), float)
        if not model_in_db:
            m = 10*np.log10(np.where(np.isfinite(m) & (m > 0), m, 1e-300))
        return np.where(np.isfinite(m), m, 1e3)

    def cost(p):
        return np.sum((f_db(freq, *p) - y)**2)

    if n_restarts:
        p0 = differential_evolution(cost, list(zip(lo, hi)), seed=seed,
                                    maxiter=n_restarts, polish=False,
                                    tol=1e-8).x

    popt, pcov = curve_fit(f_db, freq, y, p0=p0, bounds=(lo, hi),
                           x_scale='jac', method='trf', maxfev=200000)
    resid = f_db(freq, *popt) - y
    s2 = np.sum(resid**2) / (len(y) - len(popt))
    return popt, np.sqrt(np.diag(pcov)), pcov, np.sqrt(s2)


def _fit_result(names, popt, perr, pcov, rms, lo, hi, bound_tol=1e-3,
                is_log=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if is_log is not None and np.any(is_log):
        # a parameter fitted as log10: "on a bound" within bound_tol of the
        # bound range IN DECADES, not in linear units, where a 1e3..1e10 range
        # would make anything below 1e7 count as sitting on its lower bound
        lg = np.asarray(is_log, bool)
        u = np.where(lg, np.log10(np.maximum(popt, 1e-300)), popt)
        ulo = np.where(lg, np.log10(lo), lo)
        uhi = np.where(lg, np.log10(hi), hi)
        tol = bound_tol*(uhi - ulo)
        at = (u <= ulo + tol) | (u >= uhi - tol)
        return {'names': tuple(names), 'popt': popt, 'perr': perr,
                'pcov': pcov, 'rms': rms,
                'params': dict(zip(names, popt)),
                'errors': dict(zip(names, perr)), 'at_bound': at}
    tol = bound_tol*(hi - lo)
    return {'names': tuple(names), 'popt': popt, 'perr': perr, 'pcov': pcov,
            'rms': rms,
            'params': dict(zip(names, popt)), 'errors': dict(zip(names, perr)),
            # a parameter pinned at a bound has a meaningless error bar
            'at_bound': (popt <= lo + tol) | (popt >= hi - tol)}


def fit_noise_spectrum(freq, P_dbm, rbw, p0=None, lo=None, hi=None,
                       n_restarts=200, **model_kw):
    """
    Fit a background spectrum [dBm] with hot_electron_noise_dbm.

    Returns a dict with 'popt', 'perr', 'pcov', 'rms' [dB], 'names'
    (NOISE_MODEL_PARAMS), 'params'/'errors' by name and 'at_bound'.
    """
    p0 = NOISE_FIT_P0 if p0 is None else p0
    lo = NOISE_FIT_LO if lo is None else lo
    hi = NOISE_FIT_HI if hi is None else hi
    model = lambda f, *p: hot_electron_noise_dbm(f, *p, rbw=rbw, **model_kw)
    res = fit_db(model, freq, P_dbm, p0, lo, hi, n_restarts=n_restarts)
    return _fit_result(NOISE_MODEL_PARAMS, *res, lo, hi)


def fit_signal_spectrum(freq, P_dbm, noise_params, rbw, p0=None, lo=None,
                        hi=None, n_restarts=200, fixed=None, **model_kw):
    """
    Fit an electron spectrum [dBm] with hot_electron_signal_dbm, holding the
    background parameters noise_params (from fit_noise_spectrum) fixed.

    fixed : dict, optional
        Signal parameters held at a given value instead of fitted, by name,
        e.g. {'Te': 1000} or {'n': 2e5}. n and Te are nearly degenerate (the
        excess power goes roughly as n*Te), so fixing one of them is often
        what makes the other meaningful.

    n, Te and Qe are searched and fitted as log10 of the value: their
    bounds span decades, and a uniform search over [1e3, 1e7] puts 90 % of its
    trial points in the top decade, so the global search would rarely look at
    small n at all. Values, errors (propagated, sigma_x = x ln10 sigma_log)
    and the covariance are returned in linear units.

    Returns the same dict as fit_noise_spectrum, with SIGNAL_MODEL_PARAMS
    (n, Te [K], fz_MHz, Qe), always all four: a fixed one has its value in
    popt, a zero error, and at_bound False.
    """
    p0 = np.array(SIGNAL_FIT_P0 if p0 is None else p0, float)
    lo = np.array(SIGNAL_FIT_LO if lo is None else lo, float)
    hi = np.array(SIGNAL_FIT_HI if hi is None else hi, float)
    fixed = dict(fixed or {})
    unknown = set(fixed) - set(SIGNAL_MODEL_PARAMS)
    if unknown:
        raise ValueError(f"cannot fix {sorted(unknown)}: the signal "
                         f"parameters are {SIGNAL_MODEL_PARAMS}")
    free = [i for i, k in enumerate(SIGNAL_MODEL_PARAMS) if k not in fixed]
    full = p0.copy()
    for i, k in enumerate(SIGNAL_MODEL_PARAMS):
        if k in fixed:
            full[i] = float(fixed[k])
    noise_params = tuple(noise_params)

    # fit coordinates: log10 for the scale parameters (n, Te, Qe), linear fz
    is_log = np.array([k in ('n', 'Te', 'Qe') for k in SIGNAL_MODEL_PARAMS])
    if np.any(lo[is_log] <= 0):
        raise ValueError("the lower bounds of n, Te and Qe must be > 0")
    to_u = lambda x, sel: np.where(is_log[sel], np.log10(x), x)
    from_u = lambda u, sel: np.where(is_log[sel], 10.0**u, u)

    def model(f, *u):
        x = full.copy()
        x[free] = from_u(np.asarray(u), free)
        return hot_electron_signal_dbm(f, *x, *noise_params, rbw=rbw,
                                       **model_kw)

    u0 = to_u(np.clip(p0[free], lo[free], hi[free]), free)
    uopt, uerr, ucov, rms = fit_db(model, freq, P_dbm, u0, to_u(lo[free], free),
                                   to_u(hi[free], free), n_restarts=n_restarts)
    xopt = from_u(uopt, free)
    jac = np.where(is_log[free], xopt*np.log(10), 1.0)   # dx/du
    popt, perr = full.copy(), np.zeros(len(full))
    pcov = np.zeros((len(full), len(full)))
    popt[free], perr[free] = xopt, np.abs(jac)*uerr
    pcov[np.ix_(free, free)] = ucov*np.outer(jac, jac)
    res = _fit_result(SIGNAL_MODEL_PARAMS, popt, perr, pcov, rms, lo, hi,
                      is_log=is_log)
    res['at_bound'][[i for i in range(len(full)) if i not in free]] = False
    res['fixed'] = fixed
    return res
