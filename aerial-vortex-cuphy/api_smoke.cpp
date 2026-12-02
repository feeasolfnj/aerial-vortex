#include "portable_io.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void check(cuphyStatus_t s,const char* op){if(s!=CUPHY_STATUS_SUCCESS){std::fprintf(stderr,"%s: %s\n",op,cuphyGetErrorName(s));std::exit(1);}}
#define CK(x) check((x),#x)
static void expect(cuphyStatus_t got,cuphyStatus_t want,const char* op){if(got!=want){std::fprintf(stderr,"%s: expected %s got %s\n",op,cuphyGetErrorName(want),cuphyGetErrorName(got));std::exit(1);}std::printf("NEGATIVE_API name=%s status=%s\n",op,cuphyGetErrorName(got));}
template<class T>static std::vector<T> load(const std::string& path,size_t n){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=std::streamoff(n*sizeof(T))){std::fprintf(stderr,"bad input %s\n",path.c_str());std::exit(2);}std::vector<T> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));if(!f)std::exit(2);return v;}
using Tensor=aerial_vortex::TensorView;
int main(int argc,char** argv){
    if(argc!=4){std::fprintf(stderr,"usage: api_smoke frontend_fixture_directory decoder_fixture_directory positive_only_0_or_1\n");return 2;}
    std::string front=argv[1],dec=argv[2];bool positive_only=std::string(argv[3])=="1";
    auto w=load<float>(front+"/wfreq.bin",3*24*25),sh=load<float>(front+"/shift.bin",24*2),us=load<float>(front+"/unshift.bin",49*2);
    Tensor wf(CUPHY_R_32F,{25,24,3},w.data()),shift(CUPHY_C_32F,{24,1},sh.data()),unshift(CUPHY_C_32F,{49,1},us.data());
    cuphyCellStatPrm_t cell{};cell.nRxAnt=1;cell.nPrbUlBwp=106;cell.mu=1;
    cuphyPuschStatPrms_t st{};st.pWFreq4=&wf.t;st.pShiftSeq4=&shift.t;st.pUnShiftSeq4=&unshift.t;st.nMaxCells=st.nMaxCellsPerSlot=1;st.pCellStatPrms=&cell;
    st.nMaxTbs=1;st.nMaxCbsPerTb=2;st.nMaxTotCbs=2;st.nMaxRx=1;st.nMaxPrb=106;st.ldpcEarlyTermination=1;st.fixedMaxNumLdpcItrs=12;st.chEstAlgo=PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE;st.eqCoeffAlgo=PUSCH_EQ_ALGO_TYPE_RZF;
    cuphyPuschRxHndl_t rx=nullptr;aerial_vortex::SyncQueue queue;
    std::printf("BACKEND %s\n",cuphyVortexBackendName());
    CK(cuphyCreatePuschRx(&rx,&st,queue.native()));std::printf("API_CREATE ok\n");
    cuphyPuschCellDynPrm_t cellDyn{};cellDyn.slotNum=0;
    cuphyPuschDmrsPrm_t dm{};dm.dmrsAddlnPos=2;dm.dmrsMaxLen=1;dm.nDmrsCdmGrpsNoData=1;dm.dmrsScrmId=41;
    uint16_t ueidx=0;
    cuphyPuschUeGrpPrm_t ug{};ug.pCellPrm=&cellDyn;ug.pDmrsDynPrm=&dm;ug.nPrb=50;ug.nUplinkStreams=1;ug.nPuschSym=13;ug.dmrsSymLocBmsk=(1u<<0)|(1u<<5)|(1u<<10);ug.nUes=1;ug.pUePrmIdxs=&ueidx;
    cuphyPuschUePrm_t ue{};ue.pduBitmap=0x11;ue.pUeGrpPrm=&ug;ue.dmrsPortBmsk=1;ue.mcsIndex=14;ue.mcsTableIndex=0;ue.targetCodeRate=5530;ue.qamModOrder=4;ue.TBSize=1857;ue.rnti=1234;ue.dataScramId=41;ue.ndi=1;ue.nUeLayers=1;ue.ldpcEarlyTerminationPerUe=1;ue.ldpcMaxNumItrPerUe=12;
    cuphyPuschCellGrpDynPrm_t grp{};grp.nCells=1;grp.pCellPrms=&cellDyn;grp.nUeGrps=1;grp.pUeGrpPrms=&ug;grp.nUes=1;grp.pUePrms=&ue;
    std::vector<uint32_t> iq(1272*14);Tensor inT(CUPHY_C_16F,{1272,14,1},iq.data());size_t inSize=0;CK(cuphyGetTensorSizeInBytes(inT.t.desc,&inSize));if(inSize!=iq.size()*4)std::exit(1);
    cuphyPuschDataIn_t in{};in.pTDataRx=&inT.t;
    std::vector<uint8_t> payload(1857,0xa5);std::array<uint32_t,2> cb{0xdeadbeef,0xdeadbeef};uint32_t tb=0xdeadbeef;
    std::vector<float2> h(600);uint32_t hsize=0;float noise=0;uint32_t harqSize=0,ocb=9,otb=9,op=9;
    cuphyPuschDataOut_t out{};out.h_harqBufferSizeInBytes=&harqSize;out.pTbPayloads=payload.data();out.pCbCrcs=cb.data();out.pTbCrcs=&tb;out.pChannelEsts=h.data();out.pChannelEstSizes=&hsize;out.pNoiseVarPreEq=&noise;out.pStartOffsetsCbCrc=&ocb;out.pStartOffsetsTbCrc=&otb;out.pStartOffsetsTbPayload=&op;
    cuphyPuschDynPrms_t dy{};dy.pCellGrpDynPrm=&grp;dy.pDataIn=&in;dy.pDataOut=&out;dy.cpuCopyOn=1;dy.phase1Stream=queue.native();dy.phase2Stream=queue.native();
    dy.setupPhase=PUSCH_SETUP_PHASE_2;expect(cuphySetupPuschRx(rx,&dy,nullptr),CUPHY_STATUS_INVALID_ARGUMENT,"phase2_without_phase1");
    dy.setupPhase=PUSCH_SETUP_PHASE_1;ug.nPrb=51;expect(cuphySetupPuschRx(rx,&dy,nullptr),CUPHY_STATUS_UNSUPPORTED_CONFIG,"unsupported_51rb");ug.nPrb=50;
    expect(cuphyRunPuschRx(rx,PUSCH_RUN_SUB_SLOT_PROC),CUPHY_STATUS_NOT_SUPPORTED,"subslot");
    auto run=[&](const std::string& name,bool split,bool valid){
        auto x=load<uint32_t>(front+"/"+name+"/rx.bin",iq.size());std::copy(x.begin(),x.end(),iq.begin());
        auto ref=load<uint8_t>(dec+"/"+name+"/payload.bin",payload.size());
        std::fill(payload.begin(),payload.end(),0xa5);cb={0xdeadbeef,0xdeadbeef};tb=0xdeadbeef;
        dy.setupPhase=PUSCH_SETUP_PHASE_1;CK(cuphySetupPuschRx(rx,&dy,nullptr));
        if(out.totNumTbs!=1||out.totNumCbs!=2||out.totNumPayloadBytes!=1857||out.totNumUciSegs||ocb||otb||op||hsize!=600)std::exit(1);
        dy.setupPhase=PUSCH_SETUP_PHASE_2;CK(cuphySetupPuschRx(rx,&dy,nullptr));
        if(split){CK(cuphyRunPuschRx(rx,PUSCH_RUN_FULL_SLOT_PROC));if(tb!=0xdeadbeef||!std::all_of(payload.begin(),payload.end(),[](auto b){return b==0xa5;}))std::exit(1);CK(cuphyRunPuschRx(rx,PUSCH_RUN_FULL_SLOT_COPY));}
        else CK(cuphyRunPuschRx(rx,PUSCH_RUN_ALL_PHASES));
        cuphyVortexPuschStats_t s{};CK(cuphyVortexGetPuschStats(rx,&s));size_t err=0;for(size_t j=0;j<ref.size();++j)err+=payload[j]!=ref[j];
        std::printf("API_RESULT fixture=%s split=%u valid_expected=%u payload_byte_errors=%zu cb_crc=%06x,%06x tb_crc=%06x syndrome=%u,%u iters=%u,%u cycles=%llu noise_var=%.9g\n",name.c_str(),split,valid,err,cb[0],cb[1],tb,s.syndrome[0],s.syndrome[1],s.iterations[0],s.iterations[1],(unsigned long long)s.device_cycles,s.noise_variance);
        std::printf("API_STAGES estimation=%llu noise=%llu symbol=%llu rate_recovery=%llu ldpc=%llu crc=%llu\n",(unsigned long long)s.ch_est_cycles,(unsigned long long)s.noise_cycles,(unsigned long long)s.symbol_cycles,(unsigned long long)s.rate_recovery_cycles,(unsigned long long)s.ldpc_cycles,(unsigned long long)s.crc_cycles);
        if(valid){if(err||cb[0]||cb[1]||tb||s.syndrome[0]||s.syndrome[1])std::exit(1);}
        else{if(!err||(!tb&&!cb[0]&&!cb[1]&&!s.syndrome[0]&&!s.syndrome[1]))std::exit(1);}
    };
    run("link50-front-flat",false,true);
    if(!positive_only){run("link50-front-awgn18",true,true);ue.rnti=1235;ue.ldpcMaxNumItrPerUe=2;run("link50-front-awgn18",false,false);}
    dy.setupPhase=PUSCH_SETUP_PHASE_1;ug.nPrb=51;expect(cuphySetupPuschRx(rx,&dy,nullptr),CUPHY_STATUS_UNSUPPORTED_CONFIG,"invalid_setup_after_valid");
    expect(cuphyRunPuschRx(rx,PUSCH_RUN_ALL_PHASES),CUPHY_STATUS_INVALID_ARGUMENT,"no_stale_configuration");
    CK(cuphyDestroyPuschRx(rx));std::printf("API_DESTROY ok\nAPI_PASSED!\n");return 0;
}
