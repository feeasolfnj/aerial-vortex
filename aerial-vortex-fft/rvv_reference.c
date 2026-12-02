/* Run the actual original XSAI RVV entry directly under QEMU, with VLEN=256.
 * The original header is included from its existing source tree, unmodified. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "oai_dfts_rvv.h"
static int16_t tw[2048] __attribute__((aligned(64)));
static uint32_t rev[2048] __attribute__((aligned(64)));
static int16_t in[4096] __attribute__((aligned(64))),out[4096] __attribute__((aligned(64)));
int main(int argc,char**argv){
    if(argc!=5)return 2;unsigned cases=strtoul(argv[4],0,10);
    FILE *f=fopen(argv[1],"rb"),*g=fopen(argv[2],"wb"),*t=fopen(argv[3],"wb");if(!f||!g||!t||!cases)return 2;
    for(unsigned i=0;i<1024;++i){tw[2*i]=(int16_t)round(32767.*cos(2*M_PI*i/2048));tw[2*i+1]=-(int16_t)round(32767.*sin(2*M_PI*i/2048));}
    for(unsigned i=0;i<2048;++i){unsigned u=i,b=0;for(unsigned j=0;j<11;++j){b=(b<<1)|(u&1);u>>=1;}rev[i]=b;}
    if(fwrite(tw,2,2048,t)!=2048)return 2;fclose(t);
    for(unsigned inv=0;inv<2;++inv)for(unsigned sc=0;sc<2;++sc){rewind(f);for(unsigned c=0;c<cases;++c){if(fread(in,2,4096,f)!=4096)return 2;oai_rvv_fft2048_packed_i32(in,out,tw,rev,inv,sc);if(fwrite(out,2,4096,g)!=4096)return 2;}}
    fclose(f);fclose(g);printf("ORIGINAL_XSAI_RVV_REFERENCE cases=%u directions=2 scales=2\n",cases);return 0;
}
