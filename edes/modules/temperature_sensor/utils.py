import requests

def query_temp(stage, T_to_channels = {'40K': 1, '4K': 2, '0.4K': 5}): 
    req = requests.get('http://192.168.169.102:5001/channel/measurement/latest', timeout=10)
    data = req.json()
    ch = T_to_channels[stage]
    while data['channel_nr'] != ch: 
        req = requests.get('http://192.168.169.102:5001/channel/measurement/latest', timeout=10)
        data = req.json()
    return data['temperature']

def query_temps(stages=('40K', '4K', '0.4K'), timeout_s=60,
                T_to_channels={'40K': 1, '4K': 2, '0.4K': 5}):
    """Latest reading of several stages in one pass of the scanner (it reports one channel at
    a time, ~8 s each). Returns {stage: (T [K], unix timestamp)}; stages not reached within
    timeout_s are left out."""
    import time
    want = {T_to_channels[s]: s for s in stages}
    out = {}
    t0 = time.time()
    while want and time.time() - t0 < timeout_s:
        data = requests.get('http://192.168.169.102:5001/channel/measurement/latest', timeout=10).json()
        s = want.pop(data['channel_nr'], None)
        if s is not None:
            out[s] = (data['temperature'], data.get('timestamp'))
        time.sleep(0.5)
    return out
