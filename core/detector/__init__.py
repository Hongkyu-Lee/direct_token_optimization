from core.detector.detection import detect_target_tokens as reference
from core.detector.detectordata import DetectorData
from core.detector.delta import detect_target_tokens as delta
from core.detector.aggregate import multi_select, select_both_target_n_nontarget, select_individual, select_both_target_n_nontarget_save
from functools import partial

def get_detector(args):
    if args.type == "single":
        if (args.detect.type == "delta"):
            return partial(delta, args=args.detect)
        else:
            raise ValueError("Unsupported detector.detect")
    elif (args.type == "multiple"):
        # return partial(multi_select, args=args)
        return partial(select_both_target_n_nontarget, args=args)
    elif (args.type == "save"):
        return partial(select_both_target_n_nontarget_save, args=args)
    elif (args.type == "compare"):
        return partial(select_individual, args=args)

    else:
        raise ValueError("Unsupported detector type")
    
__all__ = [DetectorData, get_detector]
