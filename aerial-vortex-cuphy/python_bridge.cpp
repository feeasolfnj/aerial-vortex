#include "portable_io.hpp"
#include <cstdio>
#include <cstring>

// Small C boundary for ctypes. The bridge constructs the ACTUAL Aerial
// parameter structs and invokes the original-name APIs in the backend.
// Fixed-profile validation is performed again by the native API.
struct PySlotConfig {uint32_t slot,start_sym,mask,dmrs_id,scid,rnti,data_id,max_iter;float beta_qam,beta_dmrs;};
namespace {
template<class F>cuphyStatus_t wrap(F f){try{return f();}catch(const std::exception& e){std::fprintf(stderr,"Vortex py bridge: %s\n",e.what());return CUPHY_STATUS_INTERNAL_ERROR;}catch(...){return CUPHY_STATUS_INTERNAL_ERROR;}}
}
extern "C" {
cuphyStatus_t cuphyVortexPyCreatePdsch(cuphyPdschTxHndl_t* h,uint16_t cell_id){return wrap([&]{
    cuphyCellStatPrm_t c{};c.phyCellId=cell_id;c.nTxAnt=1;c.nPrbDlBwp=106;c.mu=1;
    cuphyPdschStatPrms_t s{};s.nCells=s.nMaxCellsPerSlot=1;s.nMaxUesPerCellGroup=1;s.nMaxCBsPerTB=2;s.nMaxPrb=106;s.pCellStatPrms=&c;s.pipeline_processing_mode=PDSCH_FULL_PROCESSING;
    return cuphyCreatePdschTx(h,&s);
});}
cuphyStatus_t cuphyVortexPyRunPdsch(cuphyPdschTxHndl_t h,const PySlotConfig* p,uint8_t* payload,uint16_t* output,uint64_t* cycles){return wrap([&]{
    if(!h||!p||!payload||!output||!cycles)return CUPHY_STATUS_INVALID_ARGUMENT;
    aerial_vortex::TensorView grid(CUPHY_C_16F,{1272,14,1},output);
    cuphyPdschCellDynPrm_t ce{};ce.slotNum=p->slot;cuphyPdschDmrsPrm_t dm{};dm.nDmrsCdmGrpsNoData=1;
    uint16_t ui=0,ci=0;cuphyPdschUeGrpPrm_t ug{};ug.pCellPrm=&ce;ug.pDmrsDynPrm=&dm;ug.resourceAlloc=1;ug.nPrb=50;ug.nPdschSym=13;ug.pdschStartSym=p->start_sym;ug.dmrsSymLocBmsk=p->mask;ug.nUes=1;ug.pUePrmIdxs=&ui;
    cuphyPdschUePrm_t u{};u.pUeGrpPrm=&ug;u.dmrsPortBmsk=1;u.nUeLayers=1;u.nCw=1;u.pCwIdxs=&ci;u.rnti=p->rnti;u.scid=p->scid;u.dataScramId=p->data_id;u.dmrsScrmId=p->dmrs_id;u.beta_qam=p->beta_qam;u.beta_dmrs=p->beta_dmrs;
    cuphyPdschCwPrm_t cw{};cw.pUePrm=&u;cw.mcsIndex=14;cw.targetCodeRate=5530;cw.qamModOrder=4;cw.tbSize=1857;
    cuphyPdschCellGrpDynPrm_t g{};g.nCells=1;g.pCellPrms=&ce;g.nUeGrps=1;g.pUeGrpPrms=&ug;g.nUes=1;g.pUePrms=&u;g.nCws=1;g.pCwPrms=&cw;
    cuphyPdschDataIn_t in{};in.pTbInput=&payload;in.pBufferType=cuphyPdschDataIn_t::CPU_BUFFER;
    cuphyPdschDataOut_t out{};out.pTDataTx=&grid.t;cuphyPdschDynPrms_t d{};d.pCellGrpDynPrm=&g;d.pDataIn=&in;d.pDataOut=&out;
    auto s=cuphySetupPdschTx(h,&d,nullptr);if(s!=CUPHY_STATUS_SUCCESS)return s;
    s=cuphyRunPdschTx(h,PDSCH_PROC_MODE_NO_GRAPHS);if(s!=CUPHY_STATUS_SUCCESS)return s;
    cuphyVortexPdschStats_t v{};s=cuphyVortexGetPdschStats(h,&v);*cycles=v.device_cycles;return s;
});}
cuphyStatus_t cuphyVortexPyCreatePusch(cuphyPuschRxHndl_t* h,uint16_t cell_id,float* w,float* sh,float* us){return wrap([&]{
    if(!h||!w||!sh||!us)return CUPHY_STATUS_INVALID_ARGUMENT;
    aerial_vortex::TensorView wf(CUPHY_R_32F,{25,24,3},w),shift(CUPHY_C_32F,{24,1},sh),unshift(CUPHY_C_32F,{49,1},us);
    cuphyCellStatPrm_t c{};c.phyCellId=cell_id;c.nRxAnt=1;c.nPrbUlBwp=106;c.mu=1;
    cuphyPuschStatPrms_t s{};s.pWFreq4=&wf.t;s.pShiftSeq4=&shift.t;s.pUnShiftSeq4=&unshift.t;s.nMaxCells=s.nMaxCellsPerSlot=1;s.pCellStatPrms=&c;s.nMaxTbs=1;s.nMaxCbsPerTb=2;s.nMaxTotCbs=2;s.nMaxRx=1;s.nMaxPrb=106;s.ldpcEarlyTermination=1;s.fixedMaxNumLdpcItrs=12;s.chEstAlgo=PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE;s.eqCoeffAlgo=PUSCH_EQ_ALGO_TYPE_RZF;
    return cuphyCreatePuschRx(h,&s,nullptr);
});}
cuphyStatus_t cuphyVortexPyRunPusch(cuphyPuschRxHndl_t h,const PySlotConfig* p,uint16_t* iq,uint8_t* payload,uint32_t* tbcrc,uint32_t* cbcrc,uint64_t* cycles){return wrap([&]{
    if(!h||!p||!iq||!payload||!tbcrc||!cbcrc||!cycles)return CUPHY_STATUS_INVALID_ARGUMENT;
    aerial_vortex::TensorView inT(CUPHY_C_16F,{1272,14,1},iq);
    cuphyPuschCellDynPrm_t c{};c.slotNum=p->slot;cuphyPuschDmrsPrm_t dm{};dm.dmrsAddlnPos=2;dm.dmrsMaxLen=1;dm.nDmrsCdmGrpsNoData=1;dm.dmrsScrmId=p->dmrs_id;
    uint16_t ui=0;cuphyPuschUeGrpPrm_t ug{};ug.pCellPrm=&c;ug.pDmrsDynPrm=&dm;ug.nPrb=50;ug.nUplinkStreams=1;ug.nPuschSym=13;ug.puschStartSym=p->start_sym;ug.dmrsSymLocBmsk=p->mask;ug.nUes=1;ug.pUePrmIdxs=&ui;
    cuphyPuschUePrm_t u{};u.pduBitmap=0x11;u.pUeGrpPrm=&ug;u.dmrsPortBmsk=1;u.mcsIndex=14;u.targetCodeRate=5530;u.qamModOrder=4;u.TBSize=1857;u.rnti=p->rnti;u.dataScramId=p->data_id;u.scid=p->scid;u.ndi=1;u.nUeLayers=1;u.ldpcEarlyTerminationPerUe=1;u.ldpcMaxNumItrPerUe=p->max_iter;
    cuphyPuschCellGrpDynPrm_t g{};g.nCells=1;g.pCellPrms=&c;g.nUeGrps=1;g.pUeGrpPrms=&ug;g.nUes=1;g.pUePrms=&u;
    cuphyPuschDataIn_t in{};in.pTDataRx=&inT.t;cuphyPuschDataOut_t out{};out.pTbPayloads=payload;out.pTbCrcs=tbcrc;out.pCbCrcs=cbcrc;
    cuphyPuschDynPrms_t d{};d.pCellGrpDynPrm=&g;d.pDataIn=&in;d.pDataOut=&out;d.cpuCopyOn=1;d.setupPhase=PUSCH_SETUP_PHASE_1;
    auto s=cuphySetupPuschRx(h,&d,nullptr);if(s!=CUPHY_STATUS_SUCCESS)return s;
    d.setupPhase=PUSCH_SETUP_PHASE_2;s=cuphySetupPuschRx(h,&d,nullptr);if(s!=CUPHY_STATUS_SUCCESS)return s;
    s=cuphyRunPuschRx(h,PUSCH_RUN_ALL_PHASES);if(s!=CUPHY_STATUS_SUCCESS)return s;
    cuphyVortexPuschStats_t v{};s=cuphyVortexGetPuschStats(h,&v);*cycles=v.device_cycles;return s;
});}
}
