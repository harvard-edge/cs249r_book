def verify(i,v):
 assert v['active_chunk']=='A' and not v['admitted_B']
 assert v['refinement_stage']==min(2,max(0,i-1))
 assert v['filling_chunk']==('B'if i==5 else'empty')
 assert v['in_transit']==(i==4)
 assert v['transfer_fraction']==[0,0,0,0,.5,1][i]
