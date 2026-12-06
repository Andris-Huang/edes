import matplotlib.pyplot as plt
import numpy as np

single_fig_size = (8, 5)
two_row_size = (8, 6.4)
four_fig_size = (10, 4) 
wide_fig_size = (10.5,5.5)
small_fig_size = (4, 2.5)
blue = '#004AAE'
gold = '#FFC31B'
green = '#018943'
dark_red = '#A00000'
red = '#E7115E'
purple = '#8236C7'
light_blue = '#9FD1FF'
light_gold = '#FFE88D'
light_red = '#FFCFE5'
light_purple = '#D9CEFF'
light_green = '#B3E59A'
black = 'k'

def big_plt_font():
    """
    plt.rcParams.update({'font.size': 14,
                         'lines.markersize': 12,
                         'lines.linewidth': 2.5,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2})
    """
    plt.rcParams.update({'figure.figsize': single_fig_size,
                         'font.size': 14,
                         'lines.markersize': 5,
                         'lines.linewidth': 2.5,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2})

def hollow_plt_font(): 
    plt.rcParams.update({'font.size': 14,
                         'lines.markersize': 5,
                         'lines.linewidth': 2.5,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2, 
                         'lines.marker': 'o', 
                         'lines.markeredgewidth': 2,
                         'lines.markerfacecolor': 'none'})
    
def nemo_plt_font(): 
    plt.rcParams.update({'figure.figsize': single_fig_size,
                         'font.size': 14,
                         'lines.markersize': 6,
                         'lines.linewidth': 2,
                         'xtick.labelsize': 15,
                         'ytick.labelsize': 15,
                         'errorbar.capsize': 2,
                         'pdf.fonttype': 42})

def two_row_figs():
    fig, axs = plt.subplots(
        2, 1,
        figsize=two_row_size,
    )

    return fig, axs

def wide_four_figs():
    fig, axs = plt.subplots(
        2, 2,
        figsize=(11.0, 6.4),
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.14,
        top=0.96,
        wspace=0.20,
        hspace=0.58,
    )

    return fig, axs


def plot(x, y, *args, xlabel=None, ylabel=None, title=None, legend_outside = False, **kwargs):
    plt.plot(x, y, *args, **kwargs)
    plt.grid(True)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    if "label" in kwargs: 
        if legend_outside:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
        else:
            plt.legend()

def plot_ax(ax, x, y, *args, xlabel=None, ylabel=None, title=None, legend_outside=False, **kwargs):
    ax.plot(x, y, *args, **kwargs)
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if "label" in kwargs and kwargs["label"] != None: 
        if legend_outside:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
        else:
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

def plot_dot_dashed(x, y, *args, c=None, xlabel=None, ylabel=None, title=None, **kwargs):
    if c is None:
        p1 = plt.plot(x, y, 'o', *args, **kwargs)[0]
        plt.plot(x, y, color=p1.get_color(), alpha=0.4, *args, **kwargs)
    else: 
        plt.plot(x, y, 'o', *args, color=c, **kwargs)[0]
        plt.plot(x, y, color=c, alpha=0.4, linewidth=3, *args, **kwargs)
    plt.grid(True)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)

def plot_ax_dot_dashed(ax, x, y, *args, c=None, xlabel=None, ylabel=None, title=None, **kwargs):
    if c is None:
        p1 = ax.plot(x, y, 'o', *args, **kwargs)[0]
        ax.plot(x, y, color=p1.get_color(), alpha=0.4, linewidth=3, *args, **kwargs)
    else: 
        ax.plot(x, y, 'o', *args, color=c, **kwargs)[0]
        ax.plot(x, y, color=c, alpha=0.4, linewidth=3, *args, **kwargs)
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

def generate_signal_timeline(commands):
    """
    Generates time (x) and value (y) arrays based on programmable commands.
    Supported commands:
      - ('flat', duration, value)
      - ('linear_sweep', duration, start_value, end_value)
    """
    x_data = []
    y_data = []
    current_time = 0.0
    
    for cmd_type, *args in commands:
        if cmd_type == 'flat':
            duration, value = args
            # Add start and end points for the flat segment
            x_data.extend([current_time, current_time + duration])
            y_data.extend([value, value])
            current_time += duration
            
        elif cmd_type == 'linear_sweep':
            duration, start_val, end_val = args
            # Generate a dense set of points for a smooth visual sweep (e.g., 100 points)
            sweep_times = np.linspace(current_time, current_time + duration, 100)
            sweep_vals = np.linspace(start_val, end_val, 100)
            
            x_data.extend(sweep_times.tolist())
            y_data.extend(sweep_vals.tolist())
            current_time += duration
            
    return x_data, y_data

def plot_generated_timelines(compiled_signals, title=None):
    num_signals = len(compiled_signals)
    fig, axes = plt.subplots(num_signals, 1, figsize=(12, 2.2 * num_signals), sharex=True)
    if num_signals == 1: axes = [axes]
    
    for i, (name, (x, y)) in enumerate(compiled_signals.items()):
        ax = axes[i]
        ax.plot(x, y, color=f'C{i}', linewidth=2)
        ax.fill_between(x, y, alpha=0.15, color=f'C{i}')
        
        # Dynamically scale Y axis based on data
        min_y, max_y = min(y), max(y)
        padding = max(1.0, (max_y - min_y) * 0.1)
        ax.set_ylim(min_y - padding, max_y + padding)
        
        ax.set_ylabel(name, rotation=0, labelpad=40, verticalalignment='center', fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        
    plt.xlabel("Time (seconds)")
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def sci(x, sig=2):
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / 10**exp
    return rf'{mant:.{sig}f} \times 10^{{{exp}}}'

def sci_pm(v, err, sig=1):
    exp = int(np.floor(np.log10(abs(v))))
    return rf'({v/10**exp:.{sig}f} \pm {err/10**exp:.{sig}f}) \times 10^{{{exp}}}'

# ------------------------------------------------------------------ title case (user 2026-11-24)
TITLE_MINOR = {"a", "an", "the", "and", "but", "or", "nor", "for", "as", "at", "by", "in", "of",
               "on", "per", "to", "via", "vs", "vs.", "off", "into", "from", "with"}


def title_case(s):
    """Headline style for titles, axis labels and legend entries: "time in capture (ms)" ->
    "Time in Capture (ms)", "(a) in-band" -> "(a) In-Band", "out-of-band power" -> "Out-of-Band Power".

    Every word gets a capital first letter except short minor words (in, of, vs, per, ...; capitalized
    when first). Left as written: mathtext ($...$), words that already contain a capital or a digit
    (RID, RF, MHz, V_hold, 12607), and single-token brackets (units "(ms)", "(nW)", panel labels "(a)")."""
    if not s or not isinstance(s, str):
        return s
    out, in_math, first = [], False, True
    for tok in s.split(" "):
        if tok == "" or in_math or "$" in tok:
            if tok.count("$") % 2:
                in_math = not in_math
            out.append(tok)
            if "$" in tok:
                first = False
            continue
        if tok.startswith("(") and tok.endswith(")"):          # unit / panel label
            out.append(tok)
            continue
        lead = len(tok) - len(tok.lstrip("([\"'"))
        tail = len(tok) - len(tok.rstrip(")]\"'.,;:!?"))
        core = tok[lead:len(tok) - tail] if tail else tok[lead:]
        pre, post = tok[:lead], tok[len(tok) - tail:] if tail else ""
        if not core or any(c.isupper() or c.isdigit() for c in core) or not core[0].isalpha():
            out.append(tok)
            first = first and not core
            continue
        parts = core.split("-")
        new = []
        for i, p in enumerate(parts):
            # minor words stay lowercase: inside a hyphenated word ("Out-of-Band") or when not first
            minor = p.lower() in TITLE_MINOR and (0 < i < len(parts) - 1 if len(parts) > 1 else not first)
            new.append(p if (minor or not p) else p[0].upper() + p[1:])
        out.append(pre + "-".join(new) + post)
        first = post.endswith(":")                               # "RID 1: signal" -> "Signal"
    return " ".join(out)


def title_case_figure(fig):
    """apply :func:`title_case` to the suptitle and to every axes' title, x/y labels (incl. twin and
    colorbar axes) and legend entries of ``fig``; tick labels, texts and captions are not touched"""
    st = getattr(fig, "_suptitle", None)
    if st is not None:
        st.set_text(title_case(st.get_text()))
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
            t.set_text(title_case(t.get_text()))
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_text(title_case(t.get_text()))
    return fig
