#include "portable_io.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using aerial_vortex::HostTensor;using aerial_vortex::SyncQueue;
static void ck(cuphyStatus_t x,const char* n){if(x!=CUPHY_STATUS_SUCCESS){std::fprintf(stderr,"%s: %s\n",n,cuphyGetErrorName(x));std::exit(1);}}
#define CK(x) ck((x),#x)
static void expect(cuphyStatus_t got,cuphyStatus_t want,const char* op){if(got!=want){std::fprintf(stderr,"%s: expected %s got %s\n",op,cuphyGetErrorName(want),cuphyGetErrorName(got));std::exit(1);}std::printf("NEGATIVE_API name=%s status=%s\n",op,cuphyGetErrorName(got));}
template<class T>static std::vector<T> load(const std::string& p,size_t n){std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=std::streamoff(n*sizeof(T))){std::fprintf(stderr,"bad fixture %s\n",p.c_str());std::exit(1);}std::vector<T> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));if(!f)std::exit(1);return v;}
int main(int argc,char** argv){
    if(argc!=2)return 2;std::string root=argv[1];SyncQueue q;
    std::printf("BACKEND %s\n",cuphyVortexBackendName());
    cuphyCellStatPrm_t scell{};scell.nTxAnt=1;scell.nPrbDlBwp=106;scell.mu=1;
    cuphyPdschStatPrms_t st{};st.nCells=st.nMaxCellsPerSlot=1;st.nMaxUesPerCellGroup=1;st.nMaxCBsPerTB=2;st.nMaxPrb=106;st.pCellStatPrms=&scell;st.pipeline_processing_mode=PDSCH_FULL_PROCESSING;
    cuphyPdschTxHndl_t tx=nullptr;CK(cuphyCreatePdschTx(&tx,&st));std::printf("PDSCH_CREATE ok device_buffer_bytes=%zu\n",cuphyGetGpuMemoryFootprintPdschTx(tx));
    cuphyPdschCellDynPrm_t ce{};cuphyPdschDmrsPrm_t dm{};dm.nDmrsCdmGrpsNoData=1;
    uint16_t ui=0,ci=0;cuphyPdschUeGrpPrm_t ug{};ug.pCellPrm=&ce;ug.pDmrsDynPrm=&dm;ug.resourceAlloc=1;ug.nPrb=50;ug.nPdschSym=13;ug.nUes=1;ug.pUePrmIdxs=&ui;
    cuphyPdschUePrm_t u{};u.pUeGrpPrm=&ug;u.dmrsPortBmsk=1;u.nUeLayers=1;u.nCw=1;u.pCwIdxs=&ci;
    cuphyPdschCwPrm_t cw{};cw.pUePrm=&u;cw.mcsIndex=14;cw.mcsTableIndex=0;cw.targetCodeRate=5530;cw.qamModOrder=4;cw.tbSize=1857;
    cuphyPdschCellAerialMetrics_t metrics{};cuphyPdschCellGrpDynPrm_t grp{};grp.nCells=1;grp.pCellPrms=&ce;grp.pCellMetrics=&metrics;grp.nUeGrps=1;grp.pUeGrpPrms=&ug;grp.nUes=1;grp.pUePrms=&u;grp.nCws=1;grp.pCwPrms=&cw;
    std::vector<uint8_t> payload(1857);uint8_t* payload_ptr=payload.data();cuphyPdschDataIn_t in{};in.pTbInput=&payload_ptr;in.pBufferType=cuphyPdschDataIn_t::CPU_BUFFER;
    HostTensor<float> grid32(CUPHY_C_32F,{1272,14,1},2);HostTensor<uint16_t> grid16(CUPHY_C_16F,{1272,14,1},2);
    cuphyPdschDataOut_t out{};out.pTDataTx=&grid32.view.t;cuphyPdschStatusOut_t status{};cuphyPdschDynPrms_t dy{};dy.cuStream=q.native();dy.pCellGrpDynPrm=&grp;dy.pDataIn=&in;dy.pDataOut=&out;dy.pStatusInfo=&status;
    auto test=[&](bool half){
        const char* name=half?"pdsch16":"pdsch32";auto p=load<uint8_t>(root+"/"+name+"/payload.bin",1857);std::copy(p.begin(),p.end(),payload.begin());
        ce.slotNum=half?5:0;ug.pdschStartSym=half?1:0;ug.dmrsSymLocBmsk=half?((1u<<3)|(1u<<8)|(1u<<12)):((1u<<2)|(1u<<7)|(1u<<11));
        u.rnti=half?4321:1234;u.dataScramId=half?17:41;u.dmrsScrmId=half?123:41;u.scid=half?1:0;u.beta_qam=half?.8f:1.f;u.beta_dmrs=half?1.25f:1.f;
        dy.procModeBmsk=half?PDSCH_INTER_CELL_BATCHING:PDSCH_PROC_MODE_NO_GRAPHS;
        if(half){for(size_t i=0;i<grid16.storage.size();i+=2){grid16.storage[i]=0x3400;grid16.storage[i+1]=0xb000;}out.pTDataTx=&grid16.view.t;}
        else{for(size_t i=0;i<grid32.storage.size();i+=2){grid32.storage[i]=.25f;grid32.storage[i+1]=-.125f;}out.pTDataTx=&grid32.view.t;}
        q.submit([&]{return cuphySetupPdschTx(tx,&dy,nullptr);});q.submit([&]{return cuphyRunPdschTx(tx,dy.procModeBmsk);});q.synchronize();
        if(status.status!=CUPHY_PDSCH_STATUS_SUCCESS_OR_UNTRACKED_ISSUE||metrics.nTBs!=1||metrics.tbSize!=1857)std::exit(1);
        size_t errors=0,outside=0,changed=0,dmrs=0;double mx=0;unsigned start=ug.pdschStartSym;
        if(half){auto ref=load<uint16_t>(root+"/"+name+"/grid.bin",grid16.storage.size());for(size_t j=0;j<ref.size();++j){errors+=ref[j]!=grid16.storage[j];unsigned re=j/2,s=re/1272,f=re%1272;if(s<start||s>=start+13||f>=600)outside+=grid16.storage[j]!=(j%2?0xb000:0x3400);}}
        else{auto ref=load<float>(root+"/"+name+"/grid.bin",grid32.storage.size());for(size_t j=0;j<ref.size();++j){double e=std::abs(double(ref[j])-grid32.storage[j]);mx=std::max(mx,e);errors+=e>1e-7||!std::isfinite(grid32.storage[j]);unsigned re=j/2,s=re/1272,f=re%1272;if(s<start||s>=start+13||f>=600)outside+=grid32.storage[j]!=(j%2?-.125f:.25f);}}
        for(unsigned s=start;s<start+13;++s){changed+=600;if((ug.dmrsSymLocBmsk>>s)&1u)dmrs+=300;}
        cuphyVortexPdschStats_t z{};CK(cuphyVortexGetPdschStats(tx,&z));
        std::printf("PDSCH_RESULT fixture=%s values=%zu errors=%zu outside_errors=%zu allocated_re=%zu dmrs_re=%zu max_abs=%.9g cycles=%llu\n",name,grid32.storage.size(),errors,outside,changed,dmrs,mx,(unsigned long long)z.device_cycles);
        std::printf("PDSCH_STAGES tb_crc=%llu cb_crc=%llu ldpc=%llu rate_match=%llu scramble=%llu dmrs=%llu map=%llu\n",(unsigned long long)z.tb_crc_cycles,(unsigned long long)z.cb_crc_cycles,(unsigned long long)z.ldpc_cycles,(unsigned long long)z.rate_match_cycles,(unsigned long long)z.scramble_cycles,(unsigned long long)z.dmrs_cycles,(unsigned long long)z.map_cycles);
        if(errors||outside||changed!=7800||dmrs!=900)std::exit(1);
    };
    expect(cuphyRunPdschTx(tx,0),CUPHY_STATUS_INVALID_ARGUMENT,"tx_run_before_setup");test(false);test(true);
    ug.nPrb=51;expect(cuphySetupPdschTx(tx,&dy,nullptr),CUPHY_STATUS_UNSUPPORTED_CONFIG,"tx_unsupported_51rb");expect(cuphyRunPdschTx(tx,0),CUPHY_STATUS_INVALID_ARGUMENT,"tx_no_stale_configuration");
    expect(cuphyRunPdschTx(tx,PDSCH_PROC_MODE_GRAPHS),CUPHY_STATUS_NOT_SUPPORTED,"tx_cuda_graphs");
    CK(cuphyDestroyPdschTx(tx));std::printf("PDSCH_DESTROY ok\nPDSCH_API_PASSED!\n");return 0;
}
