
from phase11_lib import *
ensure()
pred=pd.read_csv(OUT/'loeo_predictions.csv')
gpr=pred[pred.model_block.str.contains('gpr',case=False,na=False)].copy()
gpr.to_csv(OUT/'gpr_uncertainty_results.csv',index=False,encoding='utf-8-sig')
status_update(gpr_uncertainty_complete=True)
print('06_gpr_uncertainty complete', len(gpr))
