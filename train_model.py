from ml_engine import *
import json
if __name__=='__main__':
    df=generate_data(); df.to_csv('transactions.csv',index=False)
    b=train(df); MODEL_PATH.parent.mkdir(exist_ok=True); joblib.dump(b,MODEL_PATH)
    print(json.dumps({k:b[k] for k in ['fraud_rate','threshold','validation_targets_met','validation','test']},indent=2))
