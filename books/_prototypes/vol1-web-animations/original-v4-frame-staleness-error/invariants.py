import math
def verify(i,v):
 limit_ms=1000*(1.0-.1)/(12+150*.30)
 fraction=[0,.25,.5,.75,limit_ms/(1000/60),1,1][i]
 assert math.isclose(v['age_ms'],1000/60*fraction)
 assert math.isclose(v['translation_mm'],12*v['age_ms']/1000)
 assert math.isclose(v['rotation_bound_mm'],150*.30*v['age_ms']/1000)
 assert math.isclose(v['error_bound_mm'],.1+v['translation_mm']+v['rotation_bound_mm'])
 assert v['expired']==(i==6)
 if i==4:assert math.isclose(v['error_bound_mm'],v['tolerance_mm'])
 if i>=5:assert v['error_bound_mm']>v['tolerance_mm']
