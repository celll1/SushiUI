"""Request-local Iris raw-output forecasting with independent solver phases."""
import math
from api.param_defaults import GENERATION_DEFAULTS


def resolve(params=None):
    values={key:value for key,value in GENERATION_DEFAULTS.items() if key.startswith("spectrum_")}
    if params:values.update({key:value for key,value in params.items() if key in values})
    if type(values["spectrum_enable"]) is not bool:raise ValueError("Iris spectrum_enable requires a boolean")
    if not values["spectrum_enable"]:return values
    for key in ("spectrum_m","spectrum_warmup_steps","spectrum_window_size","spectrum_max_cache","spectrum_cache_branch"):
        value=values[key]
        if type(value) is not int or value<0 or (key in ("spectrum_m","spectrum_window_size") and value==0):
            raise ValueError(f"Iris {key} requires a valid nonnegative integer")
    for key in ("spectrum_w","spectrum_w_decay","spectrum_delta_cap","spectrum_lam","spectrum_flex_window","spectrum_tail"):
        value=values[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(f"Iris {key} must be finite")
        if key!="spectrum_w" and value<0:raise ValueError(f"Iris {key} must be nonnegative")
    if values["spectrum_flex_window"]>1 or values["spectrum_tail"]>1:
        raise ValueError("Iris Spectrum flex window and tail must be in [0,1]")
    if values["spectrum_feature_mode"] not in ("output","block"):
        raise ValueError("Iris Spectrum feature mode requires output or block")
    return values


class OutputForecast:
    def __init__(self,params,total,*,warn,guard_reason=None):
        self.params=resolve(params)
        self.total=total;self.warn=warn;self.banks={};self.identity=None
        self.enabled=self.params["spectrum_enable"]
        if not self.enabled:return
        if guard_reason:
            self.enabled=False
            warn(f"Iris Spectrum is disabled with {guard_reason}; sampling uses actual model passes.","spectrum_guard")
        elif total<self.params["spectrum_warmup_steps"]+3:
            self.enabled=False
            warn("Iris Spectrum is disabled for this short effective sampling trajectory.","spectrum_short_trajectory")
        elif self.params["spectrum_feature_mode"]=="block":
            self.params["spectrum_feature_mode"]="output"
            warn("Iris Spectrum uses raw-output forecasting; block mode was resolved to output mode.","spectrum_output_mode")

    def begin_step(self,index,identity):
        if identity!=self.identity:
            self.banks.clear();self.identity=identity
        self.index=index

    def predict(self,key,actual):
        if not self.enabled:return actual()
        if key not in self.banks:
            from core.inference.spectrum_forecaster import build_output_forecaster
            self.banks[key]=(self.index,build_output_forecaster(self.params,self.total-self.index,"Iris-3B"))
        start,forecaster=self.banks[key]
        if forecaster is None:return actual()
        local=self.index-start
        if not forecaster.is_anchor(local):return forecaster.forecast(local)
        output=actual();forecaster.record(local,output)
        return output
