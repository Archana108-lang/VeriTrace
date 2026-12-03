from typing import Literal
from pydantic import BaseModel,Field
class Transaction(BaseModel):
    amount:float=Field(gt=0,le=1e9)
    hour:int=Field(ge=0,le=23)
    distance:float=Field(ge=0,le=50000)
    tx_velocity:int=Field(ge=1,le=10000)
    device_risk:float=Field(ge=0,le=1)
    ip_risk:float=Field(ge=0,le=1)
    transaction_type:Literal['card','transfer','atm','online']
    merchant_category:Literal['retail','food','travel','electronics','other']
    country:Literal['IN','US','GB','AE','other']
