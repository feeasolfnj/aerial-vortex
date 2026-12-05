"""Aerial 5GModel reference adapter (not part of the Vortex device kernel).

When MATLAB/Octave is available, call the *unmodified* upstream .m functions.
The explicit Python mode is a portable independent mathematical reference,
not an execution of the MATLAB files or a native CUDA golden result.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


SDK = Path(os.environ.get('AERIAL_SDK', str(Path.home() / 'aerial-cuda-accelerated-ran')))
MODEL = SDK / '5GModel/nr_matlab'


def engine():
    requested = os.environ.get('AERIAL_REFERENCE_ENGINE', 'auto')
    if requested not in ('auto', 'python', 'octave', 'matlab'):
        raise ValueError('AERIAL_REFERENCE_ENGINE must be auto, python, octave or matlab')
    for name, binary in [('matlab', 'matlab'), ('octave', 'octave-cli'), ('octave', 'octave')]:
        if requested in ('auto', name) and shutil.which(binary):
            return name, shutil.which(binary)
    if requested in ('auto', 'python'):
        return 'python', None
    raise RuntimeError(f'Requested Aerial reference engine {requested} is unavailable')


def provenance(files):
    name, _ = engine()
    return dict(engine=name, executes_original_model=name != 'python',
                source_sha256={str(f): hashlib.sha256((SDK / f).read_bytes()).hexdigest() for f in files})


def run_model(directory, script):
    name, exe = engine()
    assert name != 'python'
    prefix = "addpath('" + str(MODEL / 'shared').replace("'", "''") + "');"
    prefix += "addpath('" + str(MODEL / 'util').replace("'", "''") + "');"
    (directory / 'reference.m').write_text(prefix + '\n' + script + '\n')
    cmd = [exe, '--quiet', '--no-gui', 'reference.m'] if name == 'octave' else [exe, '-batch', "run('reference.m')"]
    subprocess.run(cmd, cwd=directory, check=True, timeout=180)


def rssi(iq, start_rb, rb, dmrs, early):
    """Original measureRssi.m contract, with explicit Python fallback."""
    if engine()[0] == 'python':
        power = np.sum(iq[:, dmrs, start_rb*12:(start_rb+rb)*12].astype(np.float64)**2, axis=(2, 3)).T
        with np.errstate(divide='ignore'):
            return 10*np.log10(power.sum()/len(dmrs)), 10*np.log10(power[:early].sum()/early), 10*np.log10(power)
    nr, ns, carrier, _ = iq.shape
    with tempfile.TemporaryDirectory(prefix='aerial-rssi-') as tmp:
        d = Path(tmp)
        iq.astype('<f8').tofile(d/'input.bin')
        syms = ' '.join(str(x+1) for x in dmrs)
        run_model(d, f"""f=fopen('input.bin','rb','ieee-le'); q=fread(f,[2,{nr*ns*carrier}],'double'); fclose(f);
X=reshape(complex(q(1,:),q(2,:)),[{carrier},{ns},{nr}]);
[a,b,c]=measureRssi(X,{start_rb+1},{rb},[{syms}],{early});
f=fopen('output.bin','wb','ieee-le'); fwrite(f,[a;b;c(:)],'double'); fclose(f);""")
        out = np.fromfile(d/'output.bin', '<f8')
        assert out.size == 2 + len(dmrs)*nr
        return out[0], out[1], out[2:].reshape((len(dmrs), nr), order='F')


def transform(x, inverse, norm, *, use_bluestein=False):
    """Unitary PUSCH transform per detPusch.m; other scaling is explicit."""
    n = x.shape[-1]
    if engine()[0] == 'python':
        out = np.fft.ifft(x, axis=-1) * n if inverse else np.fft.fft(x, axis=-1)
    else:
        batch = x.reshape(-1, n)
        with tempfile.TemporaryDirectory(prefix='aerial-fft-') as tmp:
            d = Path(tmp)
            np.stack((batch.real, batch.imag), axis=-1).astype('<f8').tofile(d/'input.bin')
            if use_bluestein:
                width = max(128, 1 << (2*n-2).bit_length())
                expr = f'{n}*bluestein_ifft(z(:,k),{width})' if inverse else f'bluestein_fft(z(:,k),{width})'
            else:
                expr = f'{n}*ifft(z(:,k))' if inverse else 'fft(z(:,k))'
            run_model(d, f"""f=fopen('input.bin','rb','ieee-le'); q=fread(f,[2,{batch.size}],'double'); fclose(f);
z=reshape(complex(q(1,:),q(2,:)),[{n},{len(batch)}]); y=zeros(size(z));
for k=1:size(z,2), y(:,k)={expr}; end
f=fopen('output.bin','wb','ieee-le'); fwrite(f,[real(y(:)).';imag(y(:)).'],'double'); fclose(f);""")
            raw = np.fromfile(d/'output.bin', '<f8').reshape(-1, 2)
            out = (raw[:,0] + 1j*raw[:,1]).reshape(x.shape)
    if norm == 'unitary': out /= np.sqrt(n)
    elif norm == 'backward' and inverse: out /= n
    elif norm not in ('none', 'backward'): raise ValueError(norm)
    return out
