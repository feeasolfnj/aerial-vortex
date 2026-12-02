#pragma once
// Upper-layer host-memory adapter shared by the PUSCH/PDSCH API callers.
// CUDA types occur only in the original cuPHY signatures, never CUDA calls.
#include "cuphy_vortex.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
namespace aerial_vortex {
inline void check(cuphyStatus_t s){if(s!=CUPHY_STATUS_SUCCESS)throw std::runtime_error(cuphyGetErrorName(s));}
class TensorView {
public:
    cuphyTensorPrm_t t{};
    TensorView(cuphyDataType_t type,const std::vector<int>& dims,void* p){check(cuphyCreateTensorDescriptor(&t.desc));try{check(cuphySetTensorDescriptor(t.desc,type,dims.size(),dims.data(),nullptr,CUPHY_TENSOR_ALIGN_TIGHT));t.pAddr=p;}catch(...){cuphyDestroyTensorDescriptor(t.desc);throw;}}
    ~TensorView(){if(t.desc)cuphyDestroyTensorDescriptor(t.desc);}
    TensorView(const TensorView&)=delete;TensorView& operator=(const TensorView&)=delete;
    size_t bytes()const{size_t n=0;check(cuphyGetTensorSizeInBytes(t.desc,&n));return n;}
};
template<class T>class HostTensor {
    static size_t elements(const std::vector<int>& dims){size_t n=1;for(int d:dims){if(d<=0)throw std::runtime_error("bad tensor shape");n*=size_t(d);}return n;}
public:
    std::vector<T> storage;
    TensorView view;
    HostTensor(cuphyDataType_t type,const std::vector<int>& dims,unsigned components=1):storage(elements(dims)*components),view(type,dims,storage.data()){if(view.bytes()!=storage.size()*sizeof(T))throw std::runtime_error("tensor element size mismatch");}
    void assign(const std::vector<T>& v){if(v.size()!=storage.size())throw std::runtime_error("tensor copy size mismatch");std::copy(v.begin(),v.end(),storage.begin());}
};
// The backend runs synchronously; real device queues/events stay inside the
// Vortex C++ implementation. It is NOT a fake cudaStream or cudaEvent.
class SyncQueue {
public:
    cudaStream_t native()const noexcept{return nullptr;}
    template<class F>void submit(F f)const{check(f());}
    void synchronize()const noexcept{} // all calls have completed before return
};
}
