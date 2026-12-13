
from phase11_lib import *
ensure()
for v in ['A','B']:
    d=load(v); d.to_csv(OUT/f'prepared_variant_{v}.csv',index=False,encoding='utf-8-sig')
status_update(data_preparation_complete=True)
print('01_prepare_data complete')
