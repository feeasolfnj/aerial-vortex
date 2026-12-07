from test_measurement import check_aerial
import backend as b
d=b.Device()
try:
    assert (d.cores,d.warps,d.threads,d.nt)==(2,4,32,128)
    check_aerial(d,'50RB-firstDMRS-1Rx',1,1,50,106,0,[0],1,1,2,official_reference=True)
finally:d.close()
print('VORTEX_MEASUREMENT_PASSED!',flush=True)
