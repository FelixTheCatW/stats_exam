from src.core.analytics import df_describe
from src.core.data_loader import load_mfp


def test_init():
    # load_mfp()
    pass
    
def test_describe():
    report = df_describe(load_mfp())
    