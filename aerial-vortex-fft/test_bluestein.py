import argparse,json,os,re,time
from pathlib import Path
import numpy as np
from backend import Device,ROOT,bluestein
from test_fft import err
import official_model as official

def load_sizes():
    sdk=Path(os.environ.get('AERIAL_SDK',str(Path.home() / 'aerial-cuda-accelerated-ran')))
    header=sdk/'cuPHY/src/cuphy/channel_eq/dft_s_ofdm_bluestein_workspace.hpp'
    s=re.search(r'CUPHY_PUSCH_DFT_S_OFDM_DFT_SIZES\s*=\s*\{(.*?)\};',header.read_text(),re.S).group(1)
    sizes=list(map(int,re.findall(r'\b\d+\b',re.sub(r'//[^\n]*','',s))))
    assert len(sizes)==53 and max(sizes)==3240 and all(n%12==0 for n in sizes)
    return sizes

def main():
    p=argparse.ArgumentParser(); p.add_argument('--quick',action='store_true'); p.add_argument('--size',type=int,action='append'); a=p.parse_args(); start=time.monotonic()
    rng=np.random.default_rng(20261126); driver=os.environ.get('VORTEX_DRIVER','simx'); all_sizes=load_sizes()
    sizes=a.size or ([12,300,600,1200,3240] if a.quick else all_sizes); assert all(n in all_sizes for n in sizes); rows=[]
    source=official.provenance(['5GModel/nr_matlab/util/bluestein_fft.m','5GModel/nr_matlab/util/bluestein_ifft.m','5GModel/nr_matlab/pxsch/detPusch.m','cuPHY/src/cuphy/channel_eq/dft_s_ofdm_bluestein_workspace.hpp']); print(source,flush=True)
    with Device() as d:
        for n in sizes:
            x=(rng.standard_normal((1,n))+1j*rng.standard_normal((1,n))).astype(np.complex64)
            for inv in (False,True):
                out,cy=bluestein(d,x,inv,'unitary')
                expected=official.transform(x,inv,'unitary',use_bluestein=True)
                row=dict(n=n,rb=n//12,inverse=inv,convolution_width=max(128,1<<(2*n-2).bit_length()),**err(out,expected),cycles=cy)
                rows.append(row); print(n,'IDFT' if inv else 'DFT',row['normalized_max'],flush=True)
    maps=Path('/proc/self/maps').read_text(); assert 'libvortex' in maps and 'libcuda.so' not in maps and 'libcudart.so' not in maps
    suffix='' if sizes==all_sizes else '-'+ '-'.join(map(str,sizes))
    path=ROOT/f'bluestein-{driver}{suffix}.json'; path.write_text(json.dumps(dict(driver=driver,coverage=len(sizes),upstream_lengths=all_sizes,results=rows,aerial_reference=source,no_cuda=True,wall_seconds=time.monotonic()-start),indent=2)); print('PASS',path,flush=True)

if __name__=='__main__':main()
